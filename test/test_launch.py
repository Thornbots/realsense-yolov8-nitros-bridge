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
"""Evaluate the launch graph without starting any node or needing Isaac ROS."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

sys.dont_write_bytecode = True  # keep __pycache__ out of the source tree
LAUNCH_FILE = Path(__file__).parent.parent / 'launch/isaac_ros_yolov8_realsense.launch.py'
spec = importlib.util.spec_from_file_location('pipeline_launch', LAUNCH_FILE)
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def evaluate(**arguments):
    """Return the launch context and the actions the pipeline would start."""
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
    """Map each container component's plugin class to its parameters."""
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


class NetworkSizeTest(unittest.TestCase):

    def evaluate(self, decoder, width, height):
        return components(*evaluate(
            decoder=decoder, network_image_width=width, network_image_height=height))

    def test_supported_sizes(self):
        for decoder, size, plugin in (('yolov8', '640', 'YoloV8DecoderNode'),
                                      ('yolo26', '640', 'Yolo26DecoderNode'),
                                      ('yolo26', '960', 'Yolo26DecoderNode')):
            with self.subTest(decoder=decoder, size=size):
                graph = self.evaluate(decoder, size, size)
                self.assertIn(plugin, graph)
                self.assertEqual(graph['RoiDepthNode']['network_width'], int(size))

    def test_yolov8_rejects_other_anchor_counts(self):
        for width, height in (('960', '960'), ('640', '480'), ('650', '640')):
            with self.subTest(width=width, height=height):
                with self.assertRaisesRegex(RuntimeError, f'640x640.*got {width}x{height}'):
                    self.evaluate('yolov8', width, height)


if __name__ == '__main__':
    unittest.main()
