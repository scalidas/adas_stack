#include <cstdio>
#include <chrono>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <thread>

#include "calibration/extrinsic_calibration.hpp"
#include "config/config.hpp"
#include "controller/stanley_controller.hpp"
#include "core/core_types.hpp"
#include "perception/lane_detection.hpp"
#include "perception/perceptionengine.hpp"
#include "planning/planner.hpp"
#include "streaming/websocket_streamer.hpp"
#include "yolo/inference_engine.hpp"
#include "yolo/opencv_dnn_engine.hpp"

#ifdef ADAS_WITH_TENSORRT
#include "yolo/tensorrt_engine.hpp"
#endif  // ADAS_WITH_TENSORRT

static bool is_left(const adas::core::PolynomialLaneBoundary& a,
                    const adas::core::PolynomialLaneBoundary& b) {
    // In BEV pixel coords, evaluate at row 300; smaller x (column) is the left boundary
    return a.evaluate(300.0) < b.evaluate(300.0);
}

static adas::core::PolynomialLaneBoundary computeCenterline(
    const adas::core::PolynomialLaneBoundary& left,
    const adas::core::PolynomialLaneBoundary& right) {
    return adas::core::PolynomialLaneBoundary{.c0 = 0.5 * (left.c0 + right.c0),
                                              .c1 = 0.5 * (left.c1 + right.c1),
                                              .c2 = 0.5 * (left.c2 + right.c2)};
}

namespace adas::perception {

PerceptionEngine::PerceptionEngine() {
    frame_counter = 0;
    lost_lane_frame_count = 0;
    constexpr double METERS_PER_BEV_PIXEL = 0.00084;
    last_known_lane_width_px = config.default_lane_width_m > 0.0
                                   ? (config.default_lane_width_m / METERS_PER_BEV_PIXEL)
                                   : 200.0;
    const std::vector<cv::Point2f> src_pts = {{223.0f, 240.0f},
                                              {391.0f, 241.0f},
                                              {170.0f, 393.0f},
                                              {444.0f, 394.0f}};
    const std::vector<cv::Point2f> dst_pts = {{220.0f, 143.0f},
                                              {420.0f, 143.0f},
                                              {220.0f, 400.0f},
                                              {420.0f, 400.0f}};
    ipm = cv::getPerspectiveTransform(src_pts, dst_pts);
}

PerceptionEngine::~PerceptionEngine() {
}

PerceptionEngine::PerceptionEngine(const adas::config::PerceptionConfig& cfg) {
    config = cfg;

    // Select inference backend based on config.engine_type
    // Supported values: "opencv" (default), "tensorrt" / "trt" (requires
    // the ADAS_WITH_TENSORRT build flag).
#ifdef ADAS_WITH_TENSORRT
    if (config.engine_type == "tensorrt") {
        auto* trt_engine = new adas::yolo::TensorRTEngine(
            config.model_path, config.confidence_threshold, 0.45f);
        inference_engine.reset(trt_engine);

        if (!config.intrinsics_path.empty()) {
            trt_engine->loadCameraIntrinsics(config.intrinsics_path);
        }
        if (!config.extrinsics_path.empty()) {
            trt_engine->loadExtrinsicCalibration(config.extrinsics_path);
        }
        trt_engine->setObjectRealHeight(config.object_real_height);
        if (!config.class_real_heights.empty()) {
            trt_engine->setClassRealHeights(config.class_real_heights);
        }
        std::cout << "[PerceptionEngine] Using TensorRT inference backend.\n";
    } else
#endif  // ADAS_WITH_TENSORRT
    {
        if (config.engine_type != "opencv" && !config.engine_type.empty()) {
            std::cerr << "[PerceptionEngine] Unknown engine_type \""
                      << config.engine_type
                      << "\". Falling back to OpenCV DNN.\n";
        }
        inference_engine = std::make_unique<adas::yolo::OpenCVDNNEngine>(
            config.model_path, config.confidence_threshold, 0.45f);

        if (auto* dnn_engine = dynamic_cast<adas::yolo::OpenCVDNNEngine*>(
                inference_engine.get())) {
            if (!config.intrinsics_path.empty()) {
                dnn_engine->loadCameraIntrinsics(config.intrinsics_path);
            }
            if (!config.extrinsics_path.empty()) {
                dnn_engine->loadExtrinsicCalibration(config.extrinsics_path);
            }
            dnn_engine->setObjectRealHeight(config.object_real_height);
            if (!config.class_real_heights.empty()) {
                dnn_engine->setClassRealHeights(config.class_real_heights);
            }
        }
        std::cout << "[PerceptionEngine] Using OpenCV DNN inference backend.\n";
    }

    #ifdef ADAS_ENABLE_MCU_LINK
    mcu_link = mcu_link::McuLink(cfg);
    #endif

    if (!config.target_class_ids.empty()) {
        inference_engine->setClasses(config.target_class_ids);
        for (int cid : config.target_class_ids) {
            if (cid >= 0 &&
                cid < static_cast<int>(adas::yolo::coco_classes.size())) {
                target_labels.insert(adas::yolo::coco_classes[cid]);
            }
        }
    }

    if (config.extrinsics_path.empty() ||
        !adas::calibration::load_extrinsic_calibration(config.extrinsics_path,
                                                       ipm) ||
        ipm.empty()) {
        const std::vector<cv::Point2f> src_pts = {{223.0f, 240.0f},
                                                  {391.0f, 241.0f},
                                                  {170.0f, 393.0f},
                                                  {444.0f, 394.0f}};
        const std::vector<cv::Point2f> dst_pts = {{220.0f, 143.0f},
                                                  {420.0f, 143.0f},
                                                  {220.0f, 400.0f},
                                                  {420.0f, 400.0f}};
        ipm = cv::getPerspectiveTransform(src_pts, dst_pts);
    }

    frame_counter = 0;
    lost_lane_frame_count = 0;
    constexpr double METERS_PER_BEV_PIXEL = 0.00084;
    last_known_lane_width_px = config.default_lane_width_m > 0.0
                                   ? (config.default_lane_width_m / METERS_PER_BEV_PIXEL)
                                   : 200.0;
    last_valid_lane.reset();
}

std::optional<adas::core::Lane> PerceptionEngine::process_lanes(
    const cv::Mat& frame) {
    // Project to BEV
    cv::Mat bev;
    cv::warpPerspective(frame, bev, ipm, cv::Size(640, 480));

    // Get the polynomial lane boundaries
    std::vector<adas::core::PolynomialLaneBoundary> lane_boundaries =
        detect_lanes(bev, config);

    constexpr double METERS_PER_BEV_PIXEL = 0.00084;

    if (lane_boundaries.empty()) {
        lost_lane_frame_count++;
        if (lost_lane_frame_count <= config.max_lost_lane_frames &&
            last_valid_lane.has_value()) {
            return last_valid_lane;
        }
        last_valid_lane.reset();
        return std::nullopt;
    }

    adas::core::PolynomialLaneBoundary left;
    adas::core::PolynomialLaneBoundary right;
    adas::core::PolynomialLaneBoundary centerline;
    double measured_width = 0.0;

    const double default_width_px =
        config.default_lane_width_m > 0.0
            ? (config.default_lane_width_m / METERS_PER_BEV_PIXEL)
            : 200.0;

    bool use_two_boundaries = false;
    if (lane_boundaries.size() >= 2) {
        size_t best_i = 0, best_j = 1;
        double min_diff = std::numeric_limits<double>::max();
        for (size_t i = 0; i < lane_boundaries.size(); ++i) {
            for (size_t j = i + 1; j < lane_boundaries.size(); ++j) {
                const auto& l_cand =
                    is_left(lane_boundaries[i], lane_boundaries[j])
                        ? lane_boundaries[i]
                        : lane_boundaries[j];
                const auto& r_cand =
                    is_left(lane_boundaries[i], lane_boundaries[j])
                        ? lane_boundaries[j]
                        : lane_boundaries[i];

                double slope_l = l_cand.c1 + 2.0 * l_cand.c2 * 300.0;
                double slope_r = r_cand.c1 + 2.0 * r_cand.c2 * 300.0;
                double avg_slope = 0.5 * (slope_l + slope_r);
                double nscale =
                    std::min(2.5, std::sqrt(1.0 + avg_slope * avg_slope));
                double horiz_sep =
                    r_cand.evaluate(300.0) - l_cand.evaluate(300.0);
                double perp_sep = (horiz_sep > 0.0) ? (horiz_sep / nscale) : 0.0;

                double diff = std::abs(perp_sep - last_known_lane_width_px);
                if (diff < min_diff) {
                    min_diff = diff;
                    best_i = i;
                    best_j = j;
                }
            }
        }

        const auto& cand_left =
            is_left(lane_boundaries[best_i], lane_boundaries[best_j])
                ? lane_boundaries[best_i]
                : lane_boundaries[best_j];
        const auto& cand_right =
            is_left(lane_boundaries[best_i], lane_boundaries[best_j])
                ? lane_boundaries[best_j]
                : lane_boundaries[best_i];

        double slope_l = cand_left.c1 + 2.0 * cand_left.c2 * 300.0;
        double slope_r = cand_right.c1 + 2.0 * cand_right.c2 * 300.0;
        double avg_slope = 0.5 * (slope_l + slope_r);
        double normal_scale =
            std::min(2.5, std::sqrt(1.0 + avg_slope * avg_slope));

        double horiz_width =
            cand_right.evaluate(300.0) - cand_left.evaluate(300.0);
        if (horiz_width <= 0.0) {
            horiz_width = cand_right.c0 - cand_left.c0;
        }
        double perp_width =
            (horiz_width > 0.0) ? (horiz_width / normal_scale) : 0.0;

        // Only accept 2-boundary pairing if perpendicular width is physically plausible
        if (perp_width >= 0.55 * default_width_px &&
            perp_width <= 1.65 * default_width_px) {
            use_two_boundaries = true;
            left = cand_left;
            right = cand_right;
            measured_width = perp_width;
            last_known_lane_width_px =
                0.9 * last_known_lane_width_px + 0.1 * perp_width;
            centerline = computeCenterline(left, right);
        }
    }

    if (!use_two_boundaries) {
        // Single boundary tracking (common on curves when inner line exits FOV,
        // or when a second noisy/split detection fails the lane-width sanity check).
        size_t best_idx = 0;
        if (lane_boundaries.size() > 1 && last_valid_lane.has_value()) {
            double best_dist = std::numeric_limits<double>::max();
            for (size_t i = 0; i < lane_boundaries.size(); ++i) {
                double ex = lane_boundaries[i].evaluate(300.0);
                double dl = std::abs(
                    ex - last_valid_lane->left_boundary.evaluate(300.0));
                double dr = std::abs(
                    ex - last_valid_lane->right_boundary.evaluate(300.0));
                double d = std::min(dl, dr);
                if (d < best_dist) {
                    best_dist = d;
                    best_idx = i;
                }
            }
        }

        const auto& detected = lane_boundaries[best_idx];
        double eval_x = detected.evaluate(300.0);
        double slope = detected.c1 + 2.0 * detected.c2 * 300.0;
        double normal_scale = std::min(2.5, std::sqrt(1.0 + slope * slope));
        double horiz_shift = last_known_lane_width_px * normal_scale;

        bool is_left_line = false;
        if (last_valid_lane.has_value()) {
            double dist_to_prev_left = std::abs(
                eval_x - last_valid_lane->left_boundary.evaluate(300.0));
            double dist_to_prev_right = std::abs(
                eval_x - last_valid_lane->right_boundary.evaluate(300.0));
            is_left_line = (dist_to_prev_left < dist_to_prev_right);
        } else if (std::abs(slope) > 0.35) {
            // On sharp turns after reset/startup, the inner line exits FOV first:
            // - Left turn (slope > 0.35, top-left to bottom-right): surviving line is outer RIGHT
            // - Right turn (slope < -0.35, top-right to bottom-left): surviving line is outer LEFT
            is_left_line = (slope < 0.0);
        } else {
            // Vehicle center in BEV pixel coords is ~320.0
            is_left_line = (eval_x < 320.0);
        }

        if (is_left_line) {
            left = detected;
            right = detected;
            right.c0 += horiz_shift;
            right.is_dashed = false;
            centerline = detected;
            centerline.c0 += 0.5 * horiz_shift;
        } else {
            right = detected;
            left = detected;
            left.c0 -= horiz_shift;
            left.is_dashed = false;
            centerline = detected;
            centerline.c0 -= 0.5 * horiz_shift;
        }
        measured_width = last_known_lane_width_px;
    }

    // Temporal smoothing of the centerline coefficients across frames
    if (last_valid_lane.has_value() && lost_lane_frame_count == 0) {
        constexpr double ALPHA = 0.7;  // 70% current, 30% previous
        centerline.c0 =
            ALPHA * centerline.c0 + (1.0 - ALPHA) * last_valid_lane->centerline.c0;
        centerline.c1 =
            ALPHA * centerline.c1 + (1.0 - ALPHA) * last_valid_lane->centerline.c1;
        centerline.c2 =
            ALPHA * centerline.c2 + (1.0 - ALPHA) * last_valid_lane->centerline.c2;
    }

    adas::core::Lane lane;
    lane.lane_id = 1;
    lane.left_boundary = left;
    lane.right_boundary = right;
    lane.centerline = centerline;
    lane.lane_width = (measured_width > 0.0 ? measured_width : last_known_lane_width_px) *
                      METERS_PER_BEV_PIXEL;
    lane.can_change_left = left.is_dashed;
    lane.can_change_right = right.is_dashed;

    last_valid_lane = lane;
    lost_lane_frame_count = 0;

    return lane;
}

std::vector<adas::core::TrackedObject> PerceptionEngine::process_obstacles(
    const cv::Mat& frame) {
    std::vector<adas::core::DetectedObject> detections =
        inference_engine->infer(frame);

    std::vector<adas::core::TrackedObject> result;
    result.reserve(detections.size());

    for (auto detection : detections) {
        if (!config.target_class_ids.empty()) {
            if (std::find(config.target_class_ids.begin(),
                          config.target_class_ids.end(), detection.class_id) ==
                config.target_class_ids.end()) {
                continue;
            }
        }

        //Later on, we will need to run bytetrack to maintain the tracked objects. Now, we will
        //just instantiate new tracked objects

        adas::core::TrackedObject tracked_obj;
        tracked_obj.id = 0;
        tracked_obj.label = detection.label;
        tracked_obj.bounding_box = detection.bounding_box;
        tracked_obj.position = detection.position;

        //TODO: Set this based on label
        tracked_obj.length = 0.1;
        tracked_obj.width = 0.1;
        tracked_obj.height = 0.26;

        tracked_obj.confidence = detection.confidence;

        result.push_back(tracked_obj);
    }

    return result;
}


static double s_last_lanes_ms = 0.0;
static double s_last_yolo_ms = 0.0;

adas::core::WorldModel PerceptionEngine::process_frame(const cv::Mat& frame) {
    std::optional<adas::core::Lane> lane;
    std::vector<adas::core::TrackedObject> detected_objects;

    {
        // worker writes to its own dedicated stack variable
        std::jthread worker(
            [&lane, &frame, this] {
                auto t0 = std::chrono::steady_clock::now();
                lane = process_lanes(frame);
                auto t1 = std::chrono::steady_clock::now();
                s_last_lanes_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
            });

        // Main thread computes the other field locally
        auto ty0 = std::chrono::steady_clock::now();
        detected_objects = process_obstacles(frame);
        auto ty1 = std::chrono::steady_clock::now();
        s_last_yolo_ms =
            std::chrono::duration<double, std::milli>(ty1 - ty0).count();
    }


    adas::core::WorldModel world_model;

    world_model.timestamp_us = adas::core::get_current_timestamp_us();

    world_model.frame_seq = frame_counter++;

    world_model.current_lane = lane.value_or(adas::core::Lane());

    world_model.obstacles = detected_objects;

    return world_model;
}

}  // namespace adas::perception