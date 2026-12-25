// Copyright 2026 Thornbots
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Loads ImageSnapshotNode from the built library, as a component container
// does, beside a sibling subscriber on the same executor.
#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>

#include "class_loader/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/node_factory.hpp"
#include "sensor_msgs/msg/image.hpp"

using namespace std::chrono_literals;
using sensor_msgs::msg::Image;
namespace fs = std::filesystem;

class ImageSnapshot : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    dir_ = fs::temp_directory_path() / ("snapshot_test_" + std::to_string(::getpid()));
    fs::remove_all(dir_);
    sibling_ = std::make_shared<rclcpp::Node>("sibling");
    pub_ = sibling_->create_publisher<Image>("image", rclcpp::QoS(1).best_effort());
    sub_ = sibling_->create_subscription<Image>(
      "image", rclcpp::QoS(1).best_effort(),
      [this](Image::ConstSharedPtr) {++sibling_frames_;});
    executor_.add_node(sibling_);
  }

  void TearDown() override {fs::remove_all(dir_);}

  void load(const std::string & format)
  {
    auto factory = loader_.createInstance<rclcpp_components::NodeFactory>(
      "rclcpp_components::NodeFactoryTemplate<realsense_nitros_bridge::ImageSnapshotNode>");
    rclcpp::NodeOptions options;
    options.parameter_overrides(
      {{"output_dir", dir_.string()}, {"format", format}, {"interval_ms", 10},
        {"disk_limit_pct", 100.0}, {"disk_check_interval", 3}});
    snapshot_ = std::make_unique<rclcpp_components::NodeInstanceWrapper>(
      factory->create_node_instance(options));
    executor_.add_node(snapshot_->get_node_base_interface());
  }

  // Publish frames for a while; any exception from a callback escapes here.
  void stream(uint32_t size = 16)
  {
    Image frame;
    frame.width = frame.height = size;
    frame.encoding = "bgr8";
    frame.step = 3 * size;
    frame.data.resize(frame.step * size);
    for (int i = 0; i < 40; ++i) {
      frame.header.stamp = sibling_->now();
      pub_->publish(frame);
      executor_.spin_all(5ms);
      rclcpp::sleep_for(10ms);
      executor_.spin_all(5ms);
    }
  }

  std::size_t files() const
  {
    std::size_t n = 0;
    for ([[maybe_unused]] const auto & entry : fs::directory_iterator(dir_)) {
      ++n;
    }
    return n;
  }

  class_loader::ClassLoader loader_{SNAPSHOT_LIBRARY};
  rclcpp::executors::SingleThreadedExecutor executor_;
  std::unique_ptr<rclcpp_components::NodeInstanceWrapper> snapshot_;
  rclcpp::Node::SharedPtr sibling_;
  rclcpp::Publisher<Image>::SharedPtr pub_;
  rclcpp::Subscription<Image>::SharedPtr sub_;
  fs::path dir_;
  int sibling_frames_ = 0;
};

TEST_F(ImageSnapshot, UnsupportedFormatRefusesToLoad)
{
  EXPECT_THROW(load("no_such_codec"), std::runtime_error);
}

TEST_F(ImageSnapshot, EncoderExceptionSkipsOnlyThatFrame)
{
  load("jpg");
  EXPECT_NO_THROW(stream(0));  // imwrite throws cv::Exception on an empty image
  EXPECT_EQ(files(), 0U);
  EXPECT_NO_THROW(stream());
  EXPECT_GT(files(), 0U);
}

TEST_F(ImageSnapshot, MissingDirectoryStopsCaptureAndSiblingContinues)
{
  load("jpg");
  stream();
  ASSERT_GT(files(), 0U);
  fs::remove_all(dir_);
  EXPECT_NO_THROW(stream());
  fs::create_directories(dir_);
  const int before = sibling_frames_;
  EXPECT_NO_THROW(stream());
  EXPECT_GT(sibling_frames_, before);
  EXPECT_EQ(files(), 0U) << "capture should stay stopped";
}
