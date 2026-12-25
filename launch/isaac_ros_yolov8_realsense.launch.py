# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""
RealSense -> YOLOv8 -> ROI depth pipeline launch file.

Runtime topics have NO /camera/ prefix (e.g. /color/image_raw,
/cv/panel_detections). Full topic layout/inference chain/usage are in
README.md — see there before renaming topics or adding a namespace. Only
engine_file_path is required; pass other args as plain name:=value.
"""

import json
import os
import shutil

from ament_index_python.packages import get_package_share_directory
import launch
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.actions import Shutdown
from launch.conditions import evaluate_condition_expression, IfCondition
from launch.conditions import InvalidConditionExpressionError
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.actions import Node as LaunchNode
from launch_ros.descriptions import ComposableNode


# ── Topic roots ───────────────────────────────────────────────────────────────
# realsense-ros 4.56 publishes node-private topics (~/color/image_raw ->
# /camera/color/image_raw for name='camera', namespace=''). The camera node
# remaps the ones used here back to root, the names sim and 4.51.1 use.
REALSENSE_COLOR_TOPIC = '/color/image_raw'
REALSENSE_INFO_TOPIC = '/color/camera_info'
REALSENSE_DEPTH_NS = '/depth'
REALSENSE_COLOR_NS = '/color'
REALSENSE_EXTRINSICS_TOPIC = '/extrinsics/depth_to_color'

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_INPUT_W = '960'
DEFAULT_INPUT_H = '540'
DEFAULT_NETWORK_W = '640'
DEFAULT_NETWORK_H = '640'

# ── Snapshot defaults ─────────────────────────────────────────────────────────
# ISAAC_ROS_WS is set in the Isaac ROS Docker environment. Falls back to the
# standard path so the default works both inside and outside the container.
ISAAC_ROS_WS = os.environ.get('ISAAC_ROS_WS', '/workspaces/isaac_ros-dev')
DEFAULT_SNAPSHOT_DIR = os.path.join(ISAAC_ROS_WS, 'data', 'realsense-captures')

BOOLEAN_ARGS = ('verbose', 'force_engine_update', 'enable_serial_bridge', 'enable_visualizer',
                'debug_log', 'camera_initial_reset', 'enable_snapshot')


def parse_boolean(context, name):
    """Read a flag as IfCondition does: true/false/1/0, any case."""
    try:
        return evaluate_condition_expression(context, [LaunchConfiguration(name)])
    except InvalidConditionExpressionError:
        value = LaunchConfiguration(name).perform(context)
        raise RuntimeError(f"{name} must be true, false, 1 or 0, got '{value}'") from None


def check_yolov8_network_size(width, height):
    """Reject sizes whose output isaac_ros_yolov8 would misread: it assumes 8400 anchors."""
    anchors = sum((width // stride) * (height // stride) for stride in (8, 16, 32))
    if width % 32 or height % 32 or anchors != 8400:
        raise RuntimeError(
            f'decoder:=yolov8 supports only a 640x640 network input (8400 anchors), got '
            f'{width}x{height}: it would read box coordinates as class scores. Set '
            'network_image_width and network_image_height to 640 with a model exported at '
            'that size, or use a YOLO26 model with decoder:=yolo26.')


def generate_launch_description():

    launch_args = [
        DeclareLaunchArgument('input_image_width',  default_value=DEFAULT_INPUT_W),
        DeclareLaunchArgument('input_image_height', default_value=DEFAULT_INPUT_H),
        DeclareLaunchArgument('network_image_width',  default_value=DEFAULT_NETWORK_W),
        DeclareLaunchArgument('network_image_height', default_value=DEFAULT_NETWORK_H),
        DeclareLaunchArgument('image_mean',    default_value='[0.0, 0.0, 0.0]'),
        DeclareLaunchArgument('image_stddev',  default_value='[1.0, 1.0, 1.0]'),
        DeclareLaunchArgument('input_encoding', default_value='rgb8'),
        DeclareLaunchArgument('model_file_path',     default_value=''),
        DeclareLaunchArgument('engine_file_path',    default_value=''),
        DeclareLaunchArgument('input_tensor_names',  default_value='["input_tensor"]'),
        DeclareLaunchArgument('input_binding_names', default_value='["images"]'),
        DeclareLaunchArgument('output_tensor_names', default_value='["output_tensor"]'),
        DeclareLaunchArgument('output_binding_names', default_value='["output0"]'),
        DeclareLaunchArgument('verbose',             default_value='False'),
        DeclareLaunchArgument('force_engine_update', default_value='False'),
        DeclareLaunchArgument('confidence_threshold', default_value='0.25'),
        DeclareLaunchArgument('nms_threshold',        default_value='0.45'),
        DeclareLaunchArgument('decoder', default_value='yolov8',
                              description="'yolov8' (isaac_ros_yolov8, /detections_output) or "
                              "'yolo26' (Yolo26DecoderNode, /cv/armor_keypoints)"),
        DeclareLaunchArgument('num_keypoints', default_value='4',
                              description='decoder:=yolo26 only: 4 for a pose model '
                              '([1, N, 18]), 0 for detect-only ([1, N, 6])'),
        DeclareLaunchArgument('num_classes', default_value='8',
                              description='Number of object classes your model was trained on. '
                              'MUST match your model — the decoder default of 80 (COCO) '
                              'will cause a silent out-of-bounds crash if your model has '
                              'a different class count. (ours has 8)'),
        DeclareLaunchArgument('center_sample_fraction', default_value='0.25',
                              description='Fraction of bbox center to sample for depth '
                              '(0.05–1.0)'),
        DeclareLaunchArgument('depth_max_age_s', default_value='0.05',
                              description='roi_depth_node: max |detection_stamp - depth_stamp| '
                              'before a detection is dropped instead of paired with '
                              'stale/future depth'),
        DeclareLaunchArgument('max_detections', default_value='16',
                              description='roi_depth_node: cap on detections processed per '
                              '/detections_output callback'),
        DeclareLaunchArgument('min_detection_score', default_value='0.0',
                              description='detection_picker_visualizer only (bench overlay) '
                              '-- target_selector.py has its own min_score param, '
                              'set separately via auto.launch.py'),
        DeclareLaunchArgument('ref_sys_topic', default_value='/dji_serial_bridge/ref_sys',
                              description='RefSysStatus topic thornbots_pkg/target_selector.py '
                              'reads to learn the referee team colour for allied-detection '
                              "filtering. Must match dji_serial_bridge_node's ~/ref_sys "
                              'output (node name "dji_serial_bridge", so '
                              '/dji_serial_bridge/ref_sys).'),
        DeclareLaunchArgument('center_weight', default_value='1.0',
                              description='Weight of centrality (1 at boresight, 0 at '
                              "centrality_max_angle_rad) in target_selector.py's panel "
                              'score — favours what the '
                              'robot is already aimed at'),
        DeclareLaunchArgument('priority_class_bonus', default_value='0.5',
                              description='Score bonus added to a detection whose class is in '
                              'priority_class_ids'),
        DeclareLaunchArgument('priority_class_ids', default_value='[2, 6]',
                              description='Class IDs treated as high-value targets (the 3rd '
                              'target in each 0-3 / 4-7 team group)'),
        # ── DJI serial bridge ────────────────────────────────────────────────
        DeclareLaunchArgument('enable_serial_bridge', default_value='True',
                              description='Also launch dji_serial_bridge_node (the '
                              'point_to_cv_target adapter comes from '
                              'thornbots_pkg auto.launch.py)'),
        DeclareLaunchArgument('enable_visualizer', default_value='False',
                              description='Launch detection_picker_visualizer: overlays the '
                              "picker's scoring factors (conf/centrality/priority/"
                              'team-exclusion/score) on the network-space resize image '
                              'and tags the detection the picker would pick. Publishes '
                              '/yolov8_processed_image. For bench debugging.'),
        DeclareLaunchArgument('debug_log', default_value='True',
                              description='Enable for lots more logs'),
        DeclareLaunchArgument('camera_initial_reset', default_value='True',
                              description='USB-reset the RealSense before streaming '
                              '(~5 s). The boot service skips it on the first start '
                              'after power-on'),
        DeclareLaunchArgument('serial_device', default_value='/dev/ttyTHS1',
                              description='MCB serial device path'),
        DeclareLaunchArgument('serial_baudrate', default_value='115200',
                              description='MCB serial baud rate'),
        # ── Image snapshot ───────────────────────────────────────────────────
        DeclareLaunchArgument('enable_snapshot', default_value='False',
                              description='Capture training images from /color/image_raw to disk'),
        DeclareLaunchArgument('snapshot_output_dir', default_value=DEFAULT_SNAPSHOT_DIR,
                              description='Directory to write captured frames'),
        DeclareLaunchArgument('snapshot_interval_ms', default_value='500',
                              description='Milliseconds between captures (500 = 2 Hz)'),
        DeclareLaunchArgument('snapshot_format', default_value='jpg',
                              description='Image format written to disk: jpg or png'),
        DeclareLaunchArgument('snapshot_disk_limit_pct', default_value='75.0',
                              description='Refuse to launch (and stop capturing) above this '
                              'disk usage %'),
    ]

    def create_nodes(context):

        def perform(name):
            return LaunchConfiguration(name).perform(context)

        # Reject a bad flag before any side effect or node start.
        flags = {name: parse_boolean(context, name) for name in BOOLEAN_ARGS}

        # ── Pre-launch disk check ─────────────────────────────────────────────
        # This block is the ONLY thing that is conditional on enable_snapshot.
        # It runs in Python before any ROS nodes start, so a full disk produces
        # a clean error message instead of a C++ exception buried in the log.
        if flags['enable_snapshot']:
            snap_dir = LaunchConfiguration('snapshot_output_dir').perform(context)
            limit_pct = float(LaunchConfiguration('snapshot_disk_limit_pct').perform(context))
            os.makedirs(snap_dir, exist_ok=True)
            usage = shutil.disk_usage(snap_dir)
            used_pct = usage.used / usage.total * 100.0
            if used_pct > limit_pct:
                raise RuntimeError(
                    f"\n\n[ImageSnapshotNode] Disk at '{snap_dir}' is "
                    f'{used_pct:.1f}% full (limit: {limit_pct:.0f}%).\n'
                    f'  Used:      {usage.used / 1e9:.1f} GB\n'
                    f'  Available: {usage.free / 1e9:.1f} GB\n'
                    f'  Total:     {usage.total / 1e9:.1f} GB\n'
                    'Free up space or set snapshot_output_dir:=<path> '
                    'or snapshot_disk_limit_pct:=<higher_value>.\n'
                )

        # ── Resolve launch arguments ──────────────────────────────────────────
        # Everything below runs unconditionally — snapshot or not.
        input_w = LaunchConfiguration('input_image_width').perform(context)
        input_h = LaunchConfiguration('input_image_height').perform(context)
        network_w = LaunchConfiguration('network_image_width').perform(context)
        network_h = LaunchConfiguration('network_image_height').perform(context)
        image_mean = LaunchConfiguration('image_mean').perform(context)
        image_stddev = LaunchConfiguration('image_stddev').perform(context)
        encoding = LaunchConfiguration('input_encoding').perform(context)

        model_file_path = LaunchConfiguration('model_file_path').perform(context)
        engine_file_path = LaunchConfiguration('engine_file_path').perform(context)
        input_tensor_names = json.loads(perform('input_tensor_names'))
        input_binding_names = json.loads(perform('input_binding_names'))
        output_tensor_names = json.loads(perform('output_tensor_names'))
        output_binding_names = json.loads(perform('output_binding_names'))
        confidence_threshold = float(LaunchConfiguration('confidence_threshold').perform(context))
        nms_threshold = float(LaunchConfiguration('nms_threshold').perform(context))
        decoder = perform('decoder')
        if decoder not in ('yolov8', 'yolo26'):
            raise RuntimeError(f"decoder must be 'yolov8' or 'yolo26', got '{decoder}'")
        if decoder == 'yolov8':
            check_yolov8_network_size(int(network_w), int(network_h))
        if decoder == 'yolo26' and flags['enable_visualizer']:
            launch.logging.get_logger('isaac_ros_yolov8_realsense').warning(
                'enable_visualizer has no overlay for decoder:=yolo26: the visualizer reads '
                'Detection2DArray on /detections_output, but YOLO26 publishes '
                '/cv/armor_keypoints. /yolov8_processed_image stays silent unless something '
                'else publishes /detections_output; use decoder:=yolov8 for the overlay. '
                'Detection keeps running.')
        num_keypoints = int(perform('num_keypoints'))
        num_classes = int(LaunchConfiguration('num_classes').perform(context))
        center_sample_frac = float(LaunchConfiguration('center_sample_fraction').perform(context))
        depth_max_age_s = float(LaunchConfiguration('depth_max_age_s').perform(context))
        max_detections = int(LaunchConfiguration('max_detections').perform(context))
        min_det_score = float(LaunchConfiguration('min_detection_score').perform(context))
        ref_sys_topic = LaunchConfiguration('ref_sys_topic').perform(context)
        center_weight = float(LaunchConfiguration('center_weight').perform(context))
        priority_class_bonus = float(LaunchConfiguration('priority_class_bonus').perform(context))
        priority_class_ids = [int(c) for c in json.loads(perform('priority_class_ids'))]

        pkg_share = get_package_share_directory('realsense_yolov8_nitros_bridge')

        print(f'[isaac_ros_yolov8_realsense] Color: {input_w}x{input_h} '
              f'→ network: {network_w}x{network_h}')
        print(f'[isaac_ros_yolov8_realsense] Depth center_sample_fraction: {center_sample_frac}')
        print(f'[isaac_ros_yolov8_realsense] Extrinsics topic: {REALSENSE_EXTRINSICS_TOPIC}')
        print(f'[isaac_ros_yolov8_realsense] Team-filter RefSysStatus topic: {ref_sys_topic}')

        # ── RealSense composable node ─────────────────────────────────────────
        # Stream profiles are set via YAML so they are available in the parameter
        # server before the node's constructor runs, preventing the Stop/Start
        # cycle that causes the "re-enable stream" warnings and UVC watchdog
        # failures at high FPS.
        realsense_node = ComposableNode(
            package='realsense2_camera',
            plugin='realsense2_camera::RealSenseNodeFactory',
            name='camera',
            namespace='',
            parameters=[
                os.path.join(pkg_share, 'config', 'realsense_960x540x60.yaml'),
                {'initial_reset': flags['camera_initial_reset']},
            ],
            remappings=[
                ('/camera/color/image_raw', REALSENSE_COLOR_TOPIC),
                ('/camera/color/camera_info', REALSENSE_INFO_TOPIC),
                ('/camera/depth/image_rect_raw', REALSENSE_DEPTH_NS + '/image_rect_raw'),
                ('/camera/depth/camera_info', REALSENSE_DEPTH_NS + '/camera_info'),
                ('/camera/extrinsics/depth_to_color', REALSENSE_EXTRINSICS_TOPIC),
            ],
            extra_arguments=[{'use_intra_process_comms': True}],
        )

        # ── TensorRT inference node ───────────────────────────────────────────
        tensor_rt_node = ComposableNode(
            name='tensor_rt',
            package='isaac_ros_tensor_rt',
            plugin='nvidia::isaac_ros::dnn_inference::TensorRTNode',
            parameters=[{
                'model_file_path':      model_file_path,
                'engine_file_path':     engine_file_path,
                'output_binding_names': output_binding_names,
                'output_tensor_names':  output_tensor_names,
                'input_tensor_names':   input_tensor_names,
                'input_binding_names':  input_binding_names,
                'verbose':              flags['verbose'],
                'force_engine_update':  flags['force_engine_update'],
            }],
        )

        # ── YOLOv8 decoder node ───────────────────────────────────────────────
        # Publishes /detections_output (Detection2DArray) in 640×640 network space
        yolov8_decoder_node = ComposableNode(
            name='yolov8_decoder_node',
            package='isaac_ros_yolov8',
            plugin='nvidia::isaac_ros::yolov8::YoloV8DecoderNode',
            parameters=[{
                'confidence_threshold': confidence_threshold,
                'nms_threshold':        nms_threshold,
                # CRITICAL: must match the number of classes in your model.
                # The C++ decoder defaults to 80 (COCO) and hardcodes 8400
                # output anchors. With a smaller model the decoder walks off
                # the end of the output tensor → silent segfault, no error log.
                'num_classes':          num_classes,
            }],
        )

        # ── YOLO26 decoder node ───────────────────────────────────────────────
        # End-to-end (NMS-free) output -> /cv/armor_keypoints, capture stamp kept.
        yolo26_decoder_node = ComposableNode(
            name='yolo26_decoder',
            package='realsense_yolov8_nitros_bridge',
            plugin='realsense_nitros_bridge::Yolo26DecoderNode',
            parameters=[{
                'confidence_threshold': confidence_threshold,
                'num_keypoints':        num_keypoints,
                'num_classes':          num_classes,
                'output_tensor_name':   output_tensor_names[0],
            }],
        )

        # ── ROI depth node ────────────────────────────────────────────────────
        # depth_ns / color_ns must match the actual published topic roots.
        # With name='camera', namespace='': topics are at /depth/... and /color/...
        # Driven directly by /detections_output (network space) -- it scales
        # each bbox to color space and deprojects internally, emitting ALL
        # detections on /cv/panel_detections. Team filtering/picking moved
        # downstream to thornbots_pkg's target_selector.py (post-depth, 3D).
        roi_depth_node = ComposableNode(
            package='roi_depth_query',
            plugin='roi_depth_query::RoiDepthNode',
            name='roi_depth_node',
            # input_mode 'armor_keypoints' reads /cv/armor_keypoints and solves
            # plate pose with armor_geometry.yaml (the geometry's one home).
            parameters=[os.path.join(get_package_share_directory('roi_depth_query'),
                                     'config', 'armor_geometry.yaml'), {
                **({'input_mode': 'armor_keypoints'} if decoder == 'yolo26' else {}),
                'depth_ns':               REALSENSE_DEPTH_NS,         # '/depth'
                'color_ns':               REALSENSE_COLOR_NS,         # '/color'
                'depth_scale':            0.001,   # D435i Z16: raw uint16 → metres
                'min_depth_m':            0.1,
                'max_depth_m':            10.0,
                'center_sample_fraction': center_sample_frac,
                'depth_max_age_s':        depth_max_age_s,
                'max_detections':         max_detections,
                'detections_topic':       '/detections_output',
                'network_width':          int(network_w),
                'network_height':         int(network_h),
                'color_width':            int(input_w),
                'color_height':           int(input_h),
            }],
            extra_arguments=[{'use_intra_process_comms': True}],
        )

        # ── Image snapshot node ───────────────────────────────────────────────
        # Defined unconditionally; only appended to the container when
        # enable_snapshot:=True. Remaps its generic 'image' sub to the actual
        # realsense color topic so the same node works with any camera source.
        snapshot_node = ComposableNode(
            package='realsense_yolov8_nitros_bridge',
            plugin='realsense_nitros_bridge::ImageSnapshotNode',
            name='image_snapshot',
            remappings=[('image', REALSENSE_COLOR_TOPIC)],
            parameters=[{
                'output_dir':          LaunchConfiguration('snapshot_output_dir').perform(context),
                'interval_ms':         int(perform('snapshot_interval_ms')),
                'format':              LaunchConfiguration('snapshot_format').perform(context),
                'disk_limit_pct':      float(perform('snapshot_disk_limit_pct')),
                'disk_check_interval': 20,
            }],
            extra_arguments=[{'use_intra_process_comms': True}],
        )

        # ── Build container node list ─────────────────────────────────────────
        # Start with the nodes that always run, then conditionally append
        # the snapshot node. The container is created from this list below.
        node_descriptions = [
            realsense_node,
            tensor_rt_node,
            yolo26_decoder_node if decoder == 'yolo26' else yolov8_decoder_node,
            roi_depth_node,
        ]
        if flags['enable_snapshot']:
            node_descriptions.append(snapshot_node)
            print(f'[isaac_ros_yolov8_realsense] Snapshot enabled → '
                  f'{LaunchConfiguration("snapshot_output_dir").perform(context)} '
                  f'every {LaunchConfiguration("snapshot_interval_ms").perform(context)} ms')

        # ── Shared component container ────────────────────────────────────────
        container = ComposableNodeContainer(
            name='yolov8_realsense_container',
            namespace='',
            package='rclcpp_components',
            executable='component_container_mt',
            composable_node_descriptions=node_descriptions,
            output='screen',
            arguments=['--ros-args', '--log-level', 'INFO'],
            # Without it the other processes (extrinsics_relay waiting for a dead
            # camera) keep the launch up, and systemd never restarts the robot.
            on_exit=Shutdown(reason='the perception container exited'),
        )

        # ── DNN Image Encoder ─────────────────────────────────────────────────
        encoder_dir = get_package_share_directory('isaac_ros_dnn_image_encoder')
        yolov8_encoder_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(encoder_dir, 'launch', 'dnn_image_encoder.launch.py')
            ),
            launch_arguments={
                'image_input_topic':       REALSENSE_COLOR_TOPIC,  # '/color/image_raw'
                'camera_info_input_topic': REALSENSE_INFO_TOPIC,   # '/color/camera_info'
                'tensor_output_topic':     '/tensor_pub',
                'input_image_width':       input_w,
                'input_image_height':      input_h,
                'network_image_width':     network_w,
                'network_image_height':    network_h,
                'image_mean':              image_mean,
                'image_stddev':            image_stddev,
                'input_encoding':          encoding,
                # 4.x names the output tensor 'output_tensor' by default;
                # TensorRTNode looks it up by input_tensor_names.
                'tensor_name':             input_tensor_names[0],
                'attach_to_shared_component_container': 'True',
                'component_container_name':             'yolov8_realsense_container',
                'dnn_image_encoder_namespace':          'yolov8_encoder',
            }.items(),
        )

        # ── Extrinsics relay ──────────────────────────────────────────────────
        # Standalone node (not composable) — subscribes to the extrinsics topic
        # with TRANSIENT_LOCAL QoS (realsense-ros 4.56 latches it) and pushes the
        # result into roi_depth_node's parameter server, then exits.
        extrinsics_relay = LaunchNode(
            package='roi_depth_query',
            executable='extrinsics_relay_node',
            name='extrinsics_relay',
            parameters=[{
                'extrinsics_topic': REALSENSE_EXTRINSICS_TOPIC,  # '/extrinsics/depth_to_color'
                'target_node':      '/roi_depth_node',
            }],
            output='screen',
        )

        # ── DJI serial bridge ──────────────────────────────────────────────────
        # Brings up dji_serial_bridge_node (talks to the MCB over UART) --
        # point_to_cv_target_node (converts target_selector.py's picked
        # /cv/panel_detection, itself grouped from roi_depth_node's
        # /cv/panel_detections, into the CVTarget message the bridge expects)
        # is launched separately by thornbots_pkg's auto.launch.py (not by this
        # file).
        serial_bridge = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(
                    get_package_share_directory('dji_serial_bridge'),
                    'launch', 'dji_bridge.launch.py')
            ),
            launch_arguments={
                'device':                  LaunchConfiguration('serial_device'),
                'baudrate':                LaunchConfiguration('serial_baudrate'),
                'debug_log':               str(flags['debug_log']),
            }.items(),
            condition=IfCondition(LaunchConfiguration('enable_serial_bridge')),
        )
        # ── Detection picker visualizer ───────────────────────────────────────
        # Regular rclpy node (not composable). Params mirror target_selector.py's
        # 2D-era scoring so the overlay reflects roughly the same picking logic
        # (pre-depth, for bench debugging). Letterboxes the colour image into
        # network space itself: the 4.x encoder publishes no resize image.
        visualizer = LaunchNode(
            package='roi_depth_query',
            executable='detection_picker_visualizer',
            name='detection_picker_visualizer',
            parameters=[{
                'detections_topic':     '/detections_output',
                'image_topic':          REALSENSE_COLOR_TOPIC,
                'ref_sys_topic':        ref_sys_topic,
                'network_width':        int(network_w),
                'network_height':       int(network_h),
                'min_score':            min_det_score,
                'center_weight':        center_weight,
                'priority_class_bonus': priority_class_bonus,
                'priority_class_ids':   priority_class_ids,
            }],
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_visualizer')),
        )

        return [container, yolov8_encoder_launch, extrinsics_relay,
                visualizer, serial_bridge]

    return launch.LaunchDescription(launch_args + [OpaqueFunction(function=create_nodes)])
