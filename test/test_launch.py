# Copyright 2026 Thornbots
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

sys.dont_write_bytecode = True
LAUNCH_FILE = Path(__file__).parent.parent / 'launch/isaac_ros_yolov8_realsense.launch.py'
spec = importlib.util.spec_from_file_location('pipeline_launch', LAUNCH_FILE)
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def evaluate(**arguments):
    context = LaunchContext()
    opaque = None
    for entity in pipeline.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        elif isinstance(entity, OpaqueFunction):
            opaque = entity
    context.launch_configurations.update(arguments)
    with mock.patch.object(pipeline, 'get_package_share_directory', lambda name: f'/{name}'):
        return context, opaque.execute(context)


def components(context, actions):
    container = actions[0]
    result = {}
    for node in container._ComposableNodeContainer__composable_node_descriptions:
        parameters = {}
        for entry in evaluate_parameters(context, node.parameters or []):
            if isinstance(entry, dict):
                parameters.update(entry)
        plugin = ''.join(part.perform(context) for part in node.node_plugin)
        result[plugin.rsplit('::', 1)[-1]] = parameters
    return result


class BooleanArgumentTest(unittest.TestCase):

    def graph(self, value):
        with tempfile.TemporaryDirectory() as directory:
            return components(*evaluate(
                verbose=value, force_engine_update=value, camera_initial_reset=value,
                enable_snapshot=value, snapshot_output_dir=directory,
                snapshot_disk_limit_pct='100.0'))

    def test_true_spellings(self):
        for value in ('True', 'true', 'TRUE', '1'):
            with self.subTest(value=value):
                graph = self.graph(value)
                self.assertIn('ImageSnapshotNode', graph)
                self.assertTrue(graph['RealSenseNodeFactory']['initial_reset'])
                self.assertTrue(graph['TensorRTNode']['verbose'])
                self.assertTrue(graph['TensorRTNode']['force_engine_update'])

    def test_false_spellings(self):
        for value in ('False', 'false', 'FALSE', '0'):
            with self.subTest(value=value):
                graph = self.graph(value)
                self.assertNotIn('ImageSnapshotNode', graph)
                self.assertFalse(graph['RealSenseNodeFactory']['initial_reset'])
                self.assertFalse(graph['TensorRTNode']['verbose'])
                self.assertFalse(graph['TensorRTNode']['force_engine_update'])

    def test_invalid_value_names_the_argument(self):
        for name in pipeline.BOOLEAN_ARGS:
            for value in ('yes', ''):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(RuntimeError, f'^{name} must be'):
                        evaluate(**{name: value})


class ContainerExitTest(unittest.TestCase):
    def start(self, container):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for package in ('rclcpp_components', 'roi_depth_query', 'isaac_ros_dnn_image_encoder',
                        'dji_serial_bridge', 'realsense_yolov8_nitros_bridge'):
            (root / 'share' / package / 'launch').mkdir(parents=True)
            (root / 'share' / package / 'config').mkdir()
            marker = root / 'share/ament_index/resource_index/packages' / package
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        for path in ('realsense_yolov8_nitros_bridge/config/realsense_960x540x60.yaml',
                     'roi_depth_query/config/armor_geometry.yaml'):
            (root / 'share' / path).write_text('/**:\n  ros__parameters:\n    unused: 0\n')
        for path in ('isaac_ros_dnn_image_encoder/launch/dnn_image_encoder.launch.py',
                     'dji_serial_bridge/launch/dji_bridge.launch.py'):
            (root / 'share' / path).write_text(
                'from launch import LaunchDescription\n\n\n'
                'def generate_launch_description():\n    return LaunchDescription([])\n')
        for path, body in (
                ('rclcpp_components/component_container_mt', container),
                # The relay waits for extrinsics from a camera that is gone.
                ('roi_depth_query/extrinsics_relay_node', f'touch {root}/relay; exec sleep 60')):
            executable = root / 'lib' / path
            executable.parent.mkdir(parents=True)
            executable.write_text(f'#!/bin/bash\n{body}\n')
            executable.chmod(0o755)
        process = subprocess.Popen(
            ['ros2', 'launch', str(LAUNCH_FILE), 'decoder:=yolo26'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
            env={**os.environ, 'ROS_LOG_DIR': f'{root}/log', 'PYTHONDONTWRITEBYTECODE': '1',
                 'AMENT_PREFIX_PATH': f"{root}:{os.environ['AMENT_PREFIX_PATH']}"})
        self.addCleanup(self.kill, process)
        return root, process

    @staticmethod
    def kill(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.stdout.close()

    def test_container_crash_ends_the_launch(self):
        _, process = self.start('sleep 2; kill -ABRT $$')
        output = process.communicate(timeout=30)[0]
        self.assertIn('process has died', output)
        self.assertIn('was required: shutting down', output)

    def test_running_container_keeps_the_launch_up_until_interrupted(self):
        root, process = self.start('exec sleep 60')
        deadline = time.monotonic() + 30
        while not (root / 'relay').exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(1)
        self.assertIsNone(process.poll())
        process.send_signal(signal.SIGINT)
        output = process.communicate(timeout=30)[0]
        self.assertNotIn('SIGTERM', output)


class VisualizerDecoderTest(unittest.TestCase):

    def warnings(self, decoder, enable_visualizer):
        with mock.patch.object(pipeline.launch.logging, 'get_logger') as get_logger:
            context, actions = evaluate(decoder=decoder, enable_visualizer=enable_visualizer)
        plugin = {'yolov8': 'YoloV8DecoderNode', 'yolo26': 'Yolo26DecoderNode'}[decoder]
        self.assertIn(plugin, components(context, actions))
        visualizers = [a for a in actions if isinstance(a, Node)
                       and a.node_executable == 'detection_picker_visualizer']
        self.assertEqual(visualizers[0].condition.evaluate(context), enable_visualizer == 'true')
        return get_logger.return_value.warning.call_args_list

    def test_yolo26_overlay_warns(self):
        calls = self.warnings('yolo26', 'true')
        self.assertEqual(len(calls), 1)
        self.assertIn('/cv/armor_keypoints', calls[0].args[0])

    def test_supported_combinations_are_quiet(self):
        for decoder, visualizer in (('yolov8', 'true'), ('yolov8', 'false'), ('yolo26', 'false')):
            with self.subTest(decoder=decoder, visualizer=visualizer):
                self.assertEqual(self.warnings(decoder, visualizer), [])


class DuplicateThresholdTest(unittest.TestCase):

    def test_reaches_only_the_yolo26_decoder(self):
        for arguments, expected in (({}, 0.6), ({'duplicate_iou_threshold': '0'}, 0.0),
                                    ({'duplicate_iou_threshold': '1'}, 1.0)):
            with self.subTest(arguments=arguments):
                graph = components(*evaluate(decoder='yolo26', **arguments))
                self.assertEqual(
                    graph['Yolo26DecoderNode']['duplicate_iou_threshold'], expected)
                self.assertNotIn('nms_threshold', graph['Yolo26DecoderNode'])
        graph = components(*evaluate(decoder='yolov8', duplicate_iou_threshold='0.7'))
        self.assertEqual(graph['YoloV8DecoderNode']['nms_threshold'], 0.45)
        self.assertNotIn('duplicate_iou_threshold', graph['YoloV8DecoderNode'])

    def test_out_of_range_names_the_argument(self):
        for value in ('-0.1', '1.1', 'nan'):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, '^duplicate_iou_threshold must be'):
                    evaluate(decoder='yolo26', duplicate_iou_threshold=value)


class NetworkSizeTest(unittest.TestCase):

    def evaluate(self, decoder, width, height):
        return components(*evaluate(
            decoder=decoder, network_image_width=width, network_image_height=height))

    def test_supported_sizes(self):
        for decoder, width, height, plugin in (
                ('yolov8', '640', '640', 'YoloV8DecoderNode'),
                ('yolo26', '640', '640', 'Yolo26DecoderNode'),
                ('yolo26', '960', '960', 'Yolo26DecoderNode'),
                ('yolo26', '960', '544', 'Yolo26DecoderNode')):
            with self.subTest(decoder=decoder, width=width, height=height):
                graph = self.evaluate(decoder, width, height)
                self.assertIn(plugin, graph)
                depth = graph['RoiDepthNode']
                self.assertEqual((depth['network_width'], depth['network_height']),
                                 (int(width), int(height)))

    def test_yolov8_rejects_other_anchor_counts(self):
        for width, height in (('960', '960'), ('640', '480'), ('650', '640')):
            with self.subTest(width=width, height=height):
                with self.assertRaisesRegex(RuntimeError, f'640x640.*got {width}x{height}'):
                    self.evaluate('yolov8', width, height)


if __name__ == '__main__':
    unittest.main()
