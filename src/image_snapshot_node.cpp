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

// image_snapshot_node.cpp
//
// Timer-driven training image capture with disk-space guardrail.
// Files named <sec>_<nanosec>.<fmt> — unique, sort chronologically, never
// overwritten.
// Constructor throws if OpenCV cannot write `format` or the filesystem is over
// disk_limit_pct; the container then loads its other components without this
// one. At runtime nothing escapes the timer: a bad frame or write is logged
// and skipped; a full or unreadable disk (checked every disk_check_interval
// saves) cancels capture.
// The subscription callback keeps the latest frame (a shared_ptr, so no
// copy under intra-process comms); the timer saves it, at most once.

#include <chrono>
#include <exception>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "cv_bridge/cv_bridge.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"
#include <opencv2/imgcodecs.hpp>

namespace realsense_nitros_bridge
{

class ImageSnapshotNode : public rclcpp::Node
{
public:
  explicit ImageSnapshotNode(const rclcpp::NodeOptions & options)
  : Node("image_snapshot", options), save_count_(0)
  {
    declare_parameter(
      "output_dir",
      std::string("/workspaces/isaac_ros-dev/data/realsense-captures"));
    declare_parameter("interval_ms", 500);
    declare_parameter("format", std::string("jpg"));
    declare_parameter("disk_limit_pct", 75.0);
    declare_parameter("disk_check_interval", 20);    // check every N saves

    output_dir_ = get_parameter("output_dir").as_string();
    format_ = get_parameter("format").as_string();
    interval_ms_ = get_parameter("interval_ms").as_int();
    disk_limit_pct_ = get_parameter("disk_limit_pct").as_double();
    disk_check_interval_ = get_parameter("disk_check_interval").as_int();

    check_writer_or_throw();

    // Create the output directory before the disk check so space() has
    // a valid path to stat — it needs the directory to actually exist
    // on the target filesystem (important for bind-mounted paths in Docker).
    std::filesystem::create_directories(output_dir_);

    // ── Pre-flight disk check ────────────────────────────────────────────
    // Throws here so the ComponentManager refuses to load this component.
    // launch_ros logs that and carries on with the camera and inference.
    check_disk_or_throw();

    // ── Subscription ─────────────────────────────────────────────────────
    // Best-effort, depth 1: matches any publisher and never queues stale
    // frames. The callback only swaps a pointer.
    auto qos = rclcpp::QoS(1).best_effort().durability_volatile();
    sub_ = create_subscription<sensor_msgs::msg::Image>(
      "image", qos,
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(latest_mutex_);
        latest_ = std::move(msg);
      });

    // ── Timer ────────────────────────────────────────────────────────────
    timer_ = create_wall_timer(
      std::chrono::milliseconds(interval_ms_),
      [this]() {
        sensor_msgs::msg::Image::ConstSharedPtr msg;
        {
          std::lock_guard<std::mutex> lock(latest_mutex_);
          msg.swap(latest_);
        }
        if (msg) {
          save(msg);
        }
      });

    RCLCPP_INFO(
      get_logger(),
      "ImageSnapshotNode ready — writing %s to '%s' every %d ms (disk limit %.0f%%)",
      format_.c_str(), output_dir_.c_str(), interval_ms_, disk_limit_pct_);
  }

private:
  // ── Disk space helpers ────────────────────────────────────────────────────

  double used_pct() const
  {
    auto sp = std::filesystem::space(output_dir_);
    // space().capacity can be 0 on some virtual filesystems; guard against /0.
    if (sp.capacity == 0) {return 0.0;}
    return 100.0 * (1.0 - static_cast<double>(sp.available) /
           static_cast<double>(sp.capacity));
  }

  void check_disk_or_throw() const
  {
    double pct = used_pct();
    if (pct > disk_limit_pct_) {
      throw std::runtime_error(
              "ImageSnapshotNode: disk at '" + output_dir_ + "' is " +
              std::to_string(static_cast<int>(pct)) + "% full " +
              "(limit: " + std::to_string(static_cast<int>(disk_limit_pct_)) + "%). "
              "Free space or set a different output_dir / disk_limit_pct.");
    }
  }

  // An encode probe: a registered extension alone does not prove it can write.
  void check_writer_or_throw() const
  {
    std::string reason = "encoder returned false";
    try {
      std::vector<unsigned char> encoded;
      if (cv::imencode("." + format_, cv::Mat::zeros(8, 8, CV_8UC3), encoded)) {
        return;
      }
    } catch (const cv::Exception & e) {
      reason = e.what();
    }
    throw std::runtime_error(
            "ImageSnapshotNode: cannot write format '" + format_ + "' (use jpg or png): " +
            reason);
  }

  // ── Save ─────────────────────────────────────────────────────────────────

  void save(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
  {
    // Periodic disk check while running — cancel cleanly rather than
    // filling the disk and corrupting the last file.
    if (++save_count_ % disk_check_interval_ == 0) {
      double pct = 0.0;
      try {
        pct = used_pct();
      } catch (const std::filesystem::filesystem_error & e) {
        // Without a reading the disk limit cannot be enforced.
        RCLCPP_ERROR(
          get_logger(), "Disk check of '%s' failed — stopping capture: %s",
          output_dir_.c_str(), e.what());
        timer_->cancel();
        return;
      }
      if (pct > disk_limit_pct_) {
        RCLCPP_ERROR(
          get_logger(),
          "Disk %.1f%% full (limit %.0f%%) — stopping capture. "
          "Free space and restart the node to resume.",
          pct, disk_limit_pct_);
        timer_->cancel();
        return;
      }
      RCLCPP_DEBUG(
        get_logger(), "Disk %.1f%% used after %zu saves",
        pct, save_count_);
    }

    const std::string path =
      output_dir_ + "/" +
      std::to_string(msg->header.stamp.sec) + "_" +
      std::to_string(msg->header.stamp.nanosec) + "." + format_;

    try {
      // toCvShare aliases the message buffer — no pixel copy.
      // Safe here because imwrite() completes before shared_ptr drops.
      // If you ever move the write to a thread pool, switch to toCvCopy.
      auto cv_img = cv_bridge::toCvShare(msg, "bgr8");

      if (!cv::imwrite(path, cv_img->image)) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000, "imwrite could not write %s", path.c_str());
      }
    } catch (const std::exception & e) {  // cv::Exception, cv_bridge::Exception
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 5000, "Could not save %s: %s", path.c_str(), e.what());
    }
  }

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::mutex latest_mutex_;
  sensor_msgs::msg::Image::ConstSharedPtr latest_;

  std::string output_dir_;
  std::string format_;
  int interval_ms_;
  double disk_limit_pct_;
  int disk_check_interval_;
  std::size_t save_count_;
};

}  // namespace realsense_nitros_bridge

RCLCPP_COMPONENTS_REGISTER_NODE(realsense_nitros_bridge::ImageSnapshotNode)
