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
#include "realsense_yolov8_nitros_bridge/yolo26_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <utility>

namespace realsense_nitros_bridge
{

namespace
{

DecodeResult fail(const std::string & why)
{
  DecodeResult r;
  r.error = why;
  return r;
}

float iou(const ArmorDetection & a, const ArmorDetection & b)
{
  const auto overlap = [](double center_a, double size_a, double center_b, double size_b) {
      return std::min(center_a + 0.5 * size_a, center_b + 0.5 * size_b) -
             std::max(center_a - 0.5 * size_a, center_b - 0.5 * size_b);
    };
  const double width = overlap(a.center_x, a.size_x, b.center_x, b.size_x);
  const double height = overlap(a.center_y, a.size_y, b.center_y, b.size_y);
  if (!(width > 0.0 && height > 0.0)) {
    return 0.0F;
  }
  const double intersection = width * height;
  const double area_a = static_cast<double>(a.size_x) * a.size_y;
  const double area_b = static_cast<double>(b.size_x) * b.size_y;
  return static_cast<float>(intersection / (area_a + area_b - intersection));
}

// Greedy, highest confidence first; ties go to the earlier row. Keeps the input order.
void drop_duplicates(std::vector<ArmorDetection> & detections, float threshold)
{
  std::vector<std::size_t> order(detections.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(
    order.begin(), order.end(), [&detections](std::size_t a, std::size_t b) {
      return detections[a].confidence > detections[b].confidence;
    });
  std::vector<std::size_t> kept;
  for (const std::size_t candidate : order) {
    if (std::none_of(
        kept.begin(), kept.end(), [&](std::size_t k) {
          return iou(detections[k], detections[candidate]) >= threshold;
        }))
    {
      kept.push_back(candidate);
    }
  }
  std::sort(kept.begin(), kept.end());
  std::vector<ArmorDetection> survivors;
  survivors.reserve(kept.size());
  for (const std::size_t k : kept) {
    survivors.push_back(detections[k]);
  }
  detections = std::move(survivors);
}

}  // namespace

DecodeResult decode_yolo26(
  const float * data, std::size_t element_count,
  const std::vector<std::int64_t> & dims, const Yolo26Config & config)
{
  if (config.num_keypoints != 0 && config.num_keypoints != kArmorKeypointCount) {
    return fail("num_keypoints must be 0 or 4, got " + std::to_string(config.num_keypoints));
  }
  if (config.num_classes <= 0) {
    return fail("num_classes must be positive, got " + std::to_string(config.num_classes));
  }
  // Negated compare also rejects NaN.
  if (!(config.duplicate_iou_threshold >= 0.0F && config.duplicate_iou_threshold <= 1.0F)) {
    return fail(
      "duplicate_iou_threshold must be between 0 and 1, got " +
      std::to_string(config.duplicate_iou_threshold));
  }
  const std::int64_t cols = 6 + 3 * static_cast<std::int64_t>(config.num_keypoints);
  if (dims.size() != 3 || dims[0] != 1 || dims[1] < 0 || dims[2] != cols) {
    std::ostringstream s;
    s << "output shape [";
    for (std::size_t i = 0; i < dims.size(); ++i) {
      s << (i ? ", " : "") << dims[i];
    }
    s << "] does not match [1, N, " << cols << "] for num_keypoints="
      << config.num_keypoints;
    return fail(s.str());
  }
  const auto rows = static_cast<std::size_t>(dims[1]);
  if (element_count != rows * static_cast<std::size_t>(cols) ||
    (data == nullptr && element_count != 0))
  {
    return fail(
      "tensor holds " + std::to_string(element_count) + " floats, shape needs " +
      std::to_string(rows * static_cast<std::size_t>(cols)));
  }

  DecodeResult out;
  out.ok = true;
  for (std::size_t i = 0; i < rows; ++i) {
    const float * row = data + i * static_cast<std::size_t>(cols);
    // Negated compare also drops NaN scores.
    if (!(row[4] >= config.confidence_threshold)) {
      continue;
    }
    if (!(std::isfinite(row[0]) && std::isfinite(row[1]) && std::isfinite(row[2]) &&
      std::isfinite(row[3])))
    {
      continue;
    }
    ArmorDetection d;
    d.center_x = 0.5F * (row[0] + row[2]);
    d.center_y = 0.5F * (row[1] + row[3]);
    d.size_x = row[2] - row[0];
    d.size_y = row[3] - row[1];
    // Also drops finite corners whose difference overflows.
    if (!(d.size_x > 0.0F && d.size_y > 0.0F &&
      std::isfinite(d.size_x) && std::isfinite(d.size_y)))
    {
      continue;
    }
    // Range-check before converting: NaN fails both compares.
    const float class_id = std::round(row[5]);
    if (!(class_id >= 0.0F && class_id < static_cast<float>(config.num_classes))) {
      continue;
    }
    d.confidence = row[4];
    d.class_id = static_cast<std::int32_t>(class_id);
    d.has_keypoints = config.num_keypoints == kArmorKeypointCount;
    for (int k = 0; d.has_keypoints && k < kArmorKeypointCount; ++k) {
      d.keypoints[k] = {row[6 + 3 * k], row[7 + 3 * k], row[8 + 3 * k]};
    }
    out.detections.push_back(d);
  }
  if (config.duplicate_iou_threshold > 0.0F) {
    drop_duplicates(out.detections, config.duplicate_iou_threshold);
  }
  if (config.max_detections > 0 && out.detections.size() > config.max_detections) {
    std::stable_sort(
      out.detections.begin(), out.detections.end(),
      [](const ArmorDetection & a, const ArmorDetection & b) {return a.confidence > b.confidence;});
    out.detections.resize(config.max_detections);
  }
  return out;
}

}  // namespace realsense_nitros_bridge
