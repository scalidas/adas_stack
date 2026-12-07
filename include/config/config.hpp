#pragma once

#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace adas::config {

struct PerceptionConfig {
  std::string image_path{"assets/calibration/PXL_20260921_201642411.jpg"};
  std::string intrinsics_path{"assets/calibration/intrinsic/emeet/emeet_intrinsics.xml"};
  std::string extrinsics_path{"assets/calibration/extrinsic/emeet/emeet_calibration_4.xml"};

  int ransac_iterations{50};
  float ransac_inlier_threshold{10.0f};
  int min_inlier_count{2000};
  int white_pixel_threshold{180};
  double ransac_downscale{1.0};
  double ransac_max_curvature{0.0025};
  double default_lane_width_m{0.20};
  int max_lost_lane_frames{5};
  
  std::string object_label{"vehicle"};
  float object_bbox_x{750.0f};
  float object_bbox_y{420.0f};
  float object_bbox_width{350.0f};
  float object_bbox_height{240.0f};
  double object_real_height{1.5};

  // Deep Learning / YOLO fields (optional unless running DL demo)
  std::string model_path{"models/yolov8n.onnx"};
  std::string engine_type{"opencv"};
  float confidence_threshold{0.25f};
  int webcam_id{0};
  std::vector<int> target_class_ids{0, 2, 3, 5, 7};
  std::map<int, double> class_real_heights;

  // Webserver / Streaming fields
  bool enable_webserver{false};
  bool enable_streaming{false};
  uint16_t webserver_port{9002};
  uint16_t streaming_port{9002};
  std::string webserver_host{"0.0.0.0"};
  std::string streaming_host{"0.0.0.0"};
  bool webserver_logging{false};
  bool streaming_logging{false};
  size_t webserver_max_queue_size{100};
  std::string webserver_endpoint_path{"/world_model"};

  // Trajectory planning fields
  int num_poses{20};
  double path_step_size{0.5};
  double cruise_velocity{1.0};
  double lookahead_distance{0.0};

  // Lane change & dashed boundary detection fields
  double lane_change_duration_s{2.6};
  double lane_change_distance_m{0.8};
  double lane_change_dive_fraction{0.72};
  double lane_change_counter_steer_gain{0.65};
  int dashed_min_gap_px{12};
  double dashed_max_duty_cycle{0.85};

  // Controller fields
  double stanley_k{1.0};
  double max_steering_angle{0.5235987755982988};
  double softening_constant{0.1};
  double wheelbase{0.0};

  //MCU Link fields
  bool mcu_link_enabled{false};
  std::string mcu_link_device{"/dev/spidev0.0"};

   // Stop sign handling fields
  bool enable_stop_signs{false};
  double stop_sign_distance{2.0};
  double stop_sign_buffer{0.3};
  double stop_sign_hold_time_s{1.0};
  double stop_sign_min_velocity{15.0};
  double stop_sign_cooldown_s{5.0};

  //Debug Print flags
  bool enable_main_frequency_prints{false};

};

inline void to_json(nlohmann::json &j, const PerceptionConfig &c) {
  j = nlohmann::json{{"image_path", c.image_path},
                     {"intrinsics_path", c.intrinsics_path},
                     {"extrinsics_path", c.extrinsics_path},
                     {"ransac_iterations", c.ransac_iterations},
                     {"ransac_inlier_threshold", c.ransac_inlier_threshold},
                     {"min_inlier_count", c.min_inlier_count},
                     {"white_pixel_threshold", c.white_pixel_threshold},
                     {"ransac_downscale", c.ransac_downscale},
                     {"ransac_max_curvature", c.ransac_max_curvature},
                     {"default_lane_width_m", c.default_lane_width_m},
                     {"max_lost_lane_frames", c.max_lost_lane_frames},
                     {"object_label", c.object_label},
                     {"object_bbox_x", c.object_bbox_x},
                     {"object_bbox_y", c.object_bbox_y},
                     {"object_bbox_width", c.object_bbox_width},
                     {"object_bbox_height", c.object_bbox_height},
                     {"object_real_height", c.object_real_height},
                     {"model_path", c.model_path},
                     {"engine_type", c.engine_type},
                     {"confidence_threshold", c.confidence_threshold},
                     {"webcam_id", c.webcam_id},
                     {"target_class_ids", c.target_class_ids},
                     {"enable_webserver", c.enable_webserver},
                     {"webserver_port", c.webserver_port},
                     {"webserver_host", c.webserver_host},
                     {"webserver_logging", c.webserver_logging},
                     {"webserver_max_queue_size", c.webserver_max_queue_size},
                     {"webserver_endpoint_path", c.webserver_endpoint_path},
                     {"num_poses", c.num_poses},
                     {"path_step_size", c.path_step_size},
                     {"cruise_velocity", c.cruise_velocity},
                     {"lookahead_distance", c.lookahead_distance},
                     {"lane_change_duration_s", c.lane_change_duration_s},
                     {"lane_change_distance_m", c.lane_change_distance_m},
                     {"lane_change_dive_fraction", c.lane_change_dive_fraction},
                     {"lane_change_counter_steer_gain", c.lane_change_counter_steer_gain},
                     {"dashed_min_gap_px", c.dashed_min_gap_px},
                     {"dashed_max_duty_cycle", c.dashed_max_duty_cycle},
                     {"stanley_k", c.stanley_k},
                     {"stanley_constant", c.stanley_k},
                     {"max_steering_angle", c.max_steering_angle},
                     {"softening_constant", c.softening_constant},
                     {"wheelbase", c.wheelbase},
                     {"mcu_link_enabled", c.mcu_link_enabled},
                     {"mcu_link_device", c.mcu_link_device},
                     {"enable_stop_signs", c.enable_stop_signs},
                     {"stop_sign_distance", c.stop_sign_distance},
                     {"stop_sign_buffer", c.stop_sign_buffer},
                     {"stop_sign_hold_time_s", c.stop_sign_hold_time_s},
                     {"stop_sign_min_velocity", c.stop_sign_min_velocity},
                     {"stop_sign_cooldown_s", c.stop_sign_cooldown_s},
                     {"enable_main_frequency_prints", c.enable_main_frequency_prints}};

  if (!c.class_real_heights.empty()) {
    nlohmann::json crh = nlohmann::json::object();
    for (const auto &[k, v] : c.class_real_heights) {
      crh[std::to_string(k)] = v;
    }
    j["class_real_heights"] = crh;
  }
}

inline void from_json(const nlohmann::json &j, PerceptionConfig &c) {
  c.image_path = j.value("image_path", c.image_path);
  c.intrinsics_path = j.value("intrinsics_path", c.intrinsics_path);
  c.extrinsics_path = j.value("extrinsics_path", c.extrinsics_path);
  c.ransac_iterations = j.value("ransac_iterations", c.ransac_iterations);
  c.ransac_inlier_threshold =
      j.value("ransac_inlier_threshold", c.ransac_inlier_threshold);
  c.min_inlier_count = j.value("min_inlier_count", c.min_inlier_count);
  c.white_pixel_threshold =
      j.value("white_pixel_threshold", c.white_pixel_threshold);
  if (j.contains("ransac_downscale") && j["ransac_downscale"].is_number()) {
    c.ransac_downscale = j["ransac_downscale"].get<double>();
  }
  if (j.contains("ransac_max_curvature") && j["ransac_max_curvature"].is_number()) {
    c.ransac_max_curvature = j["ransac_max_curvature"].get<double>();
  }
  if (j.contains("default_lane_width_m") && j["default_lane_width_m"].is_number()) {
    c.default_lane_width_m = j["default_lane_width_m"].get<double>();
  } else if (j.contains("lane_width") && j["lane_width"].is_number()) {
    c.default_lane_width_m = j["lane_width"].get<double>();
  }
  if (j.contains("max_lost_lane_frames") && j["max_lost_lane_frames"].is_number_integer()) {
    c.max_lost_lane_frames = j["max_lost_lane_frames"].get<int>();
  }
  c.object_label = j.value("object_label", c.object_label);
  c.object_bbox_x = j.value("object_bbox_x", c.object_bbox_x);
  c.object_bbox_y = j.value("object_bbox_y", c.object_bbox_y);
  c.object_bbox_width = j.value("object_bbox_width", c.object_bbox_width);
  c.object_bbox_height = j.value("object_bbox_height", c.object_bbox_height);
  c.object_real_height = j.value("object_real_height", c.object_real_height);
  c.model_path = j.value("model_path", c.model_path);
  c.engine_type = j.value("engine_type", c.engine_type);
  if (j.contains("confidence_threshold") && j["confidence_threshold"].is_number()) {
    c.confidence_threshold = j["confidence_threshold"].get<float>();
  } else if (j.contains("conf_threshold") && j["conf_threshold"].is_number()) {
    c.confidence_threshold = j["conf_threshold"].get<float>();
  }
  c.webcam_id = j.value("webcam_id", c.webcam_id);
  c.num_poses = j.value("num_poses", c.num_poses);
  c.path_step_size = j.value("path_step_size", c.path_step_size);
  c.cruise_velocity = j.value("cruise_velocity", c.cruise_velocity);
  if (j.contains("lookahead_distance") && j["lookahead_distance"].is_number()) {
    c.lookahead_distance = j["lookahead_distance"].get<double>();
  }
  if (j.contains("lane_change_duration_s") && j["lane_change_duration_s"].is_number()) {
    c.lane_change_duration_s = j["lane_change_duration_s"].get<double>();
  }
  if (j.contains("lane_change_distance_m") && j["lane_change_distance_m"].is_number()) {
    c.lane_change_distance_m = j["lane_change_distance_m"].get<double>();
  }
  if (j.contains("lane_change_dive_fraction") && j["lane_change_dive_fraction"].is_number()) {
    c.lane_change_dive_fraction = j["lane_change_dive_fraction"].get<double>();
  }
  if (j.contains("lane_change_counter_steer_gain") && j["lane_change_counter_steer_gain"].is_number()) {
    c.lane_change_counter_steer_gain = j["lane_change_counter_steer_gain"].get<double>();
  }
  if (j.contains("dashed_min_gap_px") && j["dashed_min_gap_px"].is_number_integer()) {
    c.dashed_min_gap_px = j["dashed_min_gap_px"].get<int>();
  }
  if (j.contains("dashed_max_duty_cycle") && j["dashed_max_duty_cycle"].is_number()) {
    c.dashed_max_duty_cycle = j["dashed_max_duty_cycle"].get<double>();
  }

  if (j.contains("stanley_k") && j["stanley_k"].is_number()) {
    c.stanley_k = j["stanley_k"].get<double>();
  } else if (j.contains("stanley_constant") && j["stanley_constant"].is_number()) {
    c.stanley_k = j["stanley_constant"].get<double>();
  }

  c.max_steering_angle = j.value("max_steering_angle", c.max_steering_angle);
  c.softening_constant = j.value("softening_constant", c.softening_constant);
  c.wheelbase = j.value("wheelbase", c.wheelbase);

  if (j.contains("enable_webserver")) {
    c.enable_webserver = j["enable_webserver"].get<bool>();
    c.enable_streaming = c.enable_webserver;
  } else if (j.contains("enable_streaming")) {
    c.enable_streaming = j["enable_streaming"].get<bool>();
    c.enable_webserver = c.enable_streaming;
  } else if (j.contains("streaming_enabled")) {
    c.enable_streaming = j["streaming_enabled"].get<bool>();
    c.enable_webserver = c.enable_streaming;
  }

  if (j.contains("webserver_port")) {
    c.webserver_port = j["webserver_port"].get<uint16_t>();
    c.streaming_port = c.webserver_port;
  } else if (j.contains("streaming_port")) {
    c.streaming_port = j["streaming_port"].get<uint16_t>();
    c.webserver_port = c.streaming_port;
  } else if (j.contains("port")) {
    c.webserver_port = j["port"].get<uint16_t>();
    c.streaming_port = c.webserver_port;
  }

  if (j.contains("webserver_host")) {
    c.webserver_host = j["webserver_host"].get<std::string>();
    c.streaming_host = c.webserver_host;
  } else if (j.contains("streaming_host")) {
    c.streaming_host = j["streaming_host"].get<std::string>();
    c.webserver_host = c.streaming_host;
  } else if (j.contains("host")) {
    c.webserver_host = j["host"].get<std::string>();
    c.streaming_host = c.webserver_host;
  }

  if (j.contains("webserver_logging")) {
    c.webserver_logging = j["webserver_logging"].get<bool>();
    c.streaming_logging = c.webserver_logging;
  } else if (j.contains("streaming_logging")) {
    c.streaming_logging = j["streaming_logging"].get<bool>();
    c.webserver_logging = c.streaming_logging;
  }

  if (j.contains("webserver_max_queue_size")) {
    c.webserver_max_queue_size = j["webserver_max_queue_size"].get<size_t>();
  } else if (j.contains("max_queue_size")) {
    c.webserver_max_queue_size = j["max_queue_size"].get<size_t>();
  }

  if (j.contains("webserver_endpoint_path")) {
    c.webserver_endpoint_path = j["webserver_endpoint_path"].get<std::string>();
  } else if (j.contains("endpoint_path")) {
    c.webserver_endpoint_path = j["endpoint_path"].get<std::string>();
  }

  if (j.contains("mcu_link_enabled")) {
    c.mcu_link_enabled = j["mcu_link_enabled"].get<bool>();
  }

  if (j.contains("mcu_link_device")) {
    c.mcu_link_device = j["mcu_link_device"].get<std::string>();
  }

  if (j.contains("enable_stop_signs")) {
    c.enable_stop_signs = j["enable_stop_signs"].get<bool>();
  }
  if (j.contains("stop_sign_distance")) {
    c.stop_sign_distance = j["stop_sign_distance"].get<double>();
  }
  if (j.contains("stop_sign_buffer")) {
    c.stop_sign_buffer = j["stop_sign_buffer"].get<double>();
  }
  if (j.contains("stop_sign_hold_time_s")) {
    c.stop_sign_hold_time_s = j["stop_sign_hold_time_s"].get<double>();
  }
  if (j.contains("stop_sign_min_velocity") && j["stop_sign_min_velocity"].is_number()) {
    c.stop_sign_min_velocity = j["stop_sign_min_velocity"].get<double>();
  }
  if (j.contains("stop_sign_cooldown_s") && j["stop_sign_cooldown_s"].is_number()) {
    c.stop_sign_cooldown_s = j["stop_sign_cooldown_s"].get<double>();
  }

  c.enable_main_frequency_prints = j.value(
      "enable_main_frequency_prints",
      j.value("enable_main_frequency_print", c.enable_main_frequency_prints));

  if (j.contains("target_class_ids")) {
    c.target_class_ids = j["target_class_ids"].get<std::vector<int>>();
  } else if (j.contains("target_coco_ids")) {
    c.target_class_ids = j["target_coco_ids"].get<std::vector<int>>();
  }

  if (j.contains("class_real_heights") && j["class_real_heights"].is_object()) {
    c.class_real_heights.clear();
    for (auto &[key, val] : j["class_real_heights"].items()) {
      try {
        int cid = std::stoi(key);
        c.class_real_heights[cid] = val.get<double>();
      } catch (...) {}
    }
  }
}

// Load configuration from JSON file. If file does not exist, creates it with
// defaults.
PerceptionConfig load_config(const std::string &config_path);

// Save configuration to JSON file.
bool save_config(const std::string &config_path,
                 const PerceptionConfig &config);

} // namespace adas::config
