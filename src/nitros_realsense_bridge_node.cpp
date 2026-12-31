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

// Unused prototype, not launched: it adds a copy instead of removing one.

#include <cuda_runtime.h>

#include <cstring>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"

#include "isaac_ros_nitros_image_type/nitros_image.hpp"
#include "isaac_ros_nitros_image_type/nitros_image_builder.hpp"

#include "sensor_msgs/image_encodings.hpp"

namespace realsense_nitros_bridge
{

class NitrosRealsenseBridgeNode : public rclcpp::Node
{
public:
  explicit NitrosRealsenseBridgeNode(const rclcpp::NodeOptions & opts = rclcpp::NodeOptions())
  : Node("nitros_realsense_bridge", opts),
    pinned_buf_(nullptr),
    pinned_size_(0)
  {
    sub_ = create_subscription<sensor_msgs::msg::Image>(
      "image", 10,
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {onImage(msg);});

    rclcpp::PublisherOptions pub_options;
    pub_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;
    nitros_pub_ = create_publisher<nvidia::isaac_ros::nitros::NitrosImage>(
      "nitros_image", rclcpp::QoS(1), pub_options);

    RCLCPP_INFO(
      get_logger(),
      "NitrosRealsenseBridgeNode ready — "
      "publishing NitrosImage on 'nitros_image'");
  }

  ~NitrosRealsenseBridgeNode()
  {
    if (pinned_buf_) {
      cudaFreeHost(pinned_buf_);
    }
  }

private:
  void onImage(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
  {
    const size_t frame_bytes = msg->step * msg->height;

    if (frame_bytes > pinned_size_) {
      if (pinned_buf_) {cudaFreeHost(pinned_buf_);}
      cudaError_t err = cudaMallocHost(&pinned_buf_, frame_bytes);
      if (err != cudaSuccess) {
        RCLCPP_ERROR(
          get_logger(), "cudaMallocHost failed: %s",
          cudaGetErrorString(err));
        return;
      }
      pinned_size_ = frame_bytes;
      RCLCPP_INFO(
        get_logger(),
        "Allocated %.1f MB pinned staging buffer",
        frame_bytes / 1e6);
    }

    std::memcpy(pinned_buf_, msg->data.data(), frame_bytes);

    void * gpu_buf = nullptr;
    cudaError_t err = cudaMalloc(&gpu_buf, frame_bytes);
    if (err != cudaSuccess) {
      RCLCPP_ERROR(
        get_logger(), "cudaMalloc failed: %s",
        cudaGetErrorString(err));
      return;
    }

    err = cudaMemcpy(gpu_buf, pinned_buf_, frame_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      RCLCPP_ERROR(
        get_logger(), "cudaMemcpy H2D failed: %s",
        cudaGetErrorString(err));
      cudaFree(gpu_buf);
      return;
    }

    // Build() takes ownership of gpu_buf.
    // without any further copy.
    namespace ni = nvidia::isaac_ros::nitros;
    namespace se = sensor_msgs::image_encodings;

    const std::string & enc = msg->encoding;
    const std::string nitros_enc =
      (enc == "bgr8") ? se::BGR8 :
      (enc == "rgba8") ? se::RGBA8 :
      se::RGB8;

    ni::NitrosImage nitros_image =
      ni::NitrosImageBuilder()
      .WithHeader(msg->header)
      .WithEncoding(nitros_enc)
      .WithDimensions(msg->height, msg->width)
      .WithGpuData(gpu_buf)
      .Build();

    nitros_pub_->publish(nitros_image);
  }

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;

  rclcpp::Publisher<nvidia::isaac_ros::nitros::NitrosImage>::SharedPtr nitros_pub_;

  void * pinned_buf_;
  size_t pinned_size_;
};

}  // namespace realsense_nitros_bridge


#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(realsense_nitros_bridge::NitrosRealsenseBridgeNode)
