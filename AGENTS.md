# realsense-yolov8-nitros-bridge

Follow [workspace rules](../AGENTS.md). ROS package: `realsense_yolov8_nitros_bridge`.

- Read [Constraints](README.md#constraints) before changing the launch file or
  camera config: a wrong composition silently adds a frame copy, and a wrong model
  size or class count segfaults.
- This package owns camera → YOLO only. Depth and plate pose belong to
  `Realsense_ROI_Depth_Rectifier`, selection and tracking to `thornbots_pkg`.
