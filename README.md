# realsense-yolov8-nitros-bridge

Camera → YOLO detection for the sentry. One launch file runs the RealSense
driver, the Isaac ROS DNN encoder, TensorRT, a YOLO decoder and the ROI depth
node in one component container, and publishes `/cv/panel_detections`. The ROS
package is `realsense_yolov8_nitros_bridge`. Depth and plate pose belong to
[roi_depth_query](../Realsense_ROI_Depth_Rectifier/README.md); selection and
tracking to [thornbots_pkg](../thornbots_pkg/README.md#nodes).

## Full robot pipeline

For a manual run, stop the boot service on the robot host first:
`sudo systemctl stop thornbots`. Use two terminals in the robot container.
If using a locally built overlay, source
`/workspaces/isaac_ros-dev/install/setup.bash` in each terminal first.

Terminal 1 — robot and aiming:

```bash
ros2 launch thornbots_pkg auto.launch.py
```

Terminal 2 — perception, with [`launch.env`](../isaac-ros-startup/launch.env)'s
default model. If the robot's `/etc/thornbots/launch.env` differs, use its
values. `OPEN_V6_NAME` and `OPEN_V6_CONFIDENCE` are open until v6's final check.
The engine must already exist (the service builds it on first start):

```bash
ros2 launch realsense_yolov8_nitros_bridge isaac_ros_yolov8_realsense.launch.py \
    engine_file_path:=/workspaces/isaac_ros-dev/isaac_ros_assets/models/yolo26/OPEN_V6_NAME_fp16.plan \
    decoder:=yolo26 num_keypoints:=4 num_classes:=8 \
    network_image_width:=960 network_image_height:=544 \
    confidence_threshold:=OPEN_V6_CONFIDENCE duplicate_iou_threshold:=0.6 \
    enable_serial_bridge:=False
```

`enable_serial_bridge:=False` leaves `auto.launch.py` as the sole owner of
`/dev/ttyTHS1`. Selection settings belong on `auto.launch.py`. Stop both
launches with Ctrl+C. For perception alone, run only terminal 2. Stop any
standalone ROI camera launch before starting it.

The engine is a per-Orin TensorRT plan built from the ONNX that `launch.env`
names. To rebuild it, for example after a TensorRT upgrade, stop the service,
move the plan and its `.sha256` aside, and start the service
([engine plan](../isaac-ros-startup/README.md#design-notes)).

## Build and test

In the container workspace:

```bash
colcon build --symlink-install --packages-up-to realsense_yolov8_nitros_bridge
source install/setup.bash
colcon test --packages-select realsense_yolov8_nitros_bridge
```

On a host without Isaac ROS, `--cmake-args -DISAAC_COMPONENTS=OFF` builds only
the YOLO26 decoding core, its C library and their tests.

## Pipeline

`ros2 launch realsense_yolov8_nitros_bridge isaac_ros_yolov8_realsense.launch.py --show-args`
lists every argument and default. Only `engine_file_path` is required. List values
are JSON strings. Flags take `true`, `false`, `1` or `0` in any case; anything else
stops the launch.

- `decoder:=yolo26` is what the robots run: `yolo26_decoder` publishes
  `/cv/armor_keypoints` and `roi_depth_node` reads it. The engine must be a static,
  end-to-end (NMS-free) export whose `output0` is `[1, N, 6+3K]`. Such a model can
  still box one panel twice, so of two boxes of any class at or above
  `duplicate_iou_threshold` IoU (0.6; 0 = off) the decoder keeps the more confident.
- `decoder:=yolov8`, the launch default at 640×640, is for older YOLOv8/YOLO11 box
  models. It publishes `/detections_output` in network space.
- `extrinsics_relay` runs outside the container: it copies
  `/extrinsics/depth_to_color` into `roi_depth_node`'s parameters and exits.
- `enable_visualizer:=True` adds the bench overlay, `/yolov8_processed_image`. It
  reads `/detections_output`, so it shows no boxes with `decoder:=yolo26`. Its
  scoring arguments do not affect the real selector.
- If the container exits, the whole launch exits, so the
  [boot service](../isaac-ros-startup/README.md) restarts the stack. A component
  that fails to load only logs an error.

## Copy boundary

- **Camera → encoder:** no copy, because intra-process comms pass a pointer.
- **Encoder input, CPU → GPU:** one upload per frame remains. librealsense frames
  live in driver memory with no pluggable allocator, so publishing `NitrosImage`
  from the driver would not remove it.

## Components

- `ImageSnapshotNode` (`enable_snapshot:=True`) saves training images as
  `<sec>_<nanosec>.<fmt>`. It refuses to start above `snapshot_disk_limit_pct`,
  and stops capturing if the disk later crosses the limit or cannot be read.
- `Yolo26DecoderNode` publishes every frame, empty ones included, with the capture
  stamp. A tensor shape that disagrees with `num_keypoints` is logged and nothing is
  published. `yolo26_c.h` exposes the four-keypoint decoder to Python `ctypes`,
  with the default `duplicate_iou_threshold`.
- `NitrosRealsenseBridgeNode` is an unused prototype. It adds a CPU memcpy and keeps
  the GPU upload, so it does not replace the encoder's input path.

## Camera profile

`config/realsense_960x540x60.yaml` holds the stream profiles and exposure.

- Colour auto-exposure is off: indoors it lengthens the exposure and smears the
  light bars. The fixed 3 ms exposure and gain 64 are untuned starting values. Tune
  them under field lighting, check for LED or mains flicker, and train on frames
  captured with the same settings.
- The D435 colour sensor drops to 30 fps above 960×540.
- On "Depth stream start failure" or UVC watchdog errors from a bandwidth-limited
  USB controller, set `depth_module.depth_profile` to `640x480x30`. `roi_depth_node`
  does not need depth at the colour rate.
- The network input size must match the model's export and engine.

## Constraints

- `isaac_ros_yolov8_realsense.launch.py`, container: keep every node on the image
  path in `yolov8_realsense_container` and keep the camera's
  `use_intra_process_comms`. Anything else silently adds a frame copy.
- `num_classes` must match the model. `isaac_ros_yolov8` defaults to 80 classes, and
  a mismatch reads past the output tensor and segfaults with no error.
- `decoder:=yolov8` works only at 640×640, because the decoder assumes 8400 anchors.
  The launch refuses other sizes; do not relax that check.
- `tensor_name` for the encoder must equal `input_tensor_names[0]`, or `TensorRTNode`
  never finds its input.
- Camera topics are remapped from `/camera/...` to root, where sim also publishes
  them. Adding a camera namespace means updating those remappings and the topic
  constants together.
- realsense-ros reads `rgb_camera.color_profile` and `depth_module.depth_profile`, and
  ignores a bare `profile` key.
