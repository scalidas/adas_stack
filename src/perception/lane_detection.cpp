#include "perception/lane_detection.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>


namespace adas::perception {

namespace {

std::optional<adas::core::PolynomialLaneBoundary> fitPolynomialSVD(
    const std::vector<cv::Point2f>& points) {
    if (points.size() < 3)
        return std::nullopt;

    const int n = static_cast<int>(points.size());
    Eigen::MatrixXd A(n, 3);
    Eigen::VectorXd b(n);

    for (int i = 0; i < n; ++i) {
        // Map: x = forward distance (vertical y in BEV), y = lateral offset (horizontal x in BEV)
        double x = points[i].y;
        double y = points[i].x;
        A(i, 0) = 1.0;
        A(i, 1) = x;
        A(i, 2) = x * x;
        b(i) = y;
    }

    Eigen::Vector3d c =
        A.bdcSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
    return adas::core::PolynomialLaneBoundary{c(0), c(1), c(2)};
}

/*
Classify whether a fitted polynomial boundary in a BEV binary mask represents
a dashed line rather than a solid line. Checks row occupancy along the curve
inside its active vertical span [first_active_y, last_active_y] so out-of-FOV
rows and tiny single-row noise do not skew the result.
*/
bool classifyBoundaryDashed(const cv::Mat& binary,
                            const adas::core::PolynomialLaneBoundary& lane,
                            float inlier_threshold_px,
                            int min_gap_px,
                            double max_solid_duty_cycle) {
    if (binary.empty() || binary.rows < 30) {
        return false;
    }

    const int rows = binary.rows;
    const int cols = binary.cols;
    const int base_half_band =
        std::clamp(static_cast<int>(std::round(0.4 * inlier_threshold_px)), 8, 25);
    const int eff_min_gap = std::max(4, min_gap_px);

    std::vector<uint8_t> has_white(rows, 0);
    std::vector<uint8_t> in_bounds(rows, 0);

    for (int y = 0; y < rows; ++y) {
        const double yc = static_cast<double>(y);
        const double xc = lane.evaluate(yc);
        if (xc < 0.0 || xc >= static_cast<double>(cols)) {
            continue;
        }
        in_bounds[y] = 1;

        const double slope = std::abs(lane.c1 + 2.0 * lane.c2 * yc);
        const double nscale = std::min(2.5, std::sqrt(1.0 + slope * slope));
        const int half_band = std::clamp(
            static_cast<int>(std::ceil(base_half_band * nscale)), 8, 45);
        const int x0 = std::max(0, static_cast<int>(std::floor(xc)) - half_band);
        const int x1 =
            std::min(cols - 1, static_cast<int>(std::ceil(xc)) + half_band);

        const uint8_t* row_ptr = binary.ptr<uint8_t>(y);
        for (int x = x0; x <= x1; ++x) {
            if (row_ptr[x] > 0) {
                has_white[y] = 1;
                break;
            }
        }
    }

    // Bridge tiny <= 3 row thresholding gaps inside a continuous segment
    constexpr int MAX_SPECK_BRIDGE = 3;
    int y_idx = 0;
    while (y_idx < rows) {
        if (has_white[y_idx] == 0 && in_bounds[y_idx]) {
            int start = y_idx;
            while (y_idx < rows && has_white[y_idx] == 0 && in_bounds[y_idx]) {
                ++y_idx;
            }
            const int run_len = y_idx - start;
            if (start > 0 && y_idx < rows && has_white[start - 1] &&
                has_white[y_idx] && run_len <= MAX_SPECK_BRIDGE) {
                for (int k = start; k < y_idx; ++k) {
                    has_white[k] = 1;
                }
            }
        } else {
            ++y_idx;
        }
    }

    // Determine active vertical span bounded by solid dash runs (>= 5 rows)
    constexpr int MIN_SEGMENT_ROWS = 5;
    int first_active_y = -1;
    int last_active_y = -1;
    int valid_segments = 0;

    for (int y = 0; y < rows;) {
        if (has_white[y]) {
            int seg_start = y;
            while (y < rows && has_white[y]) {
                ++y;
            }
            if (y - seg_start >= MIN_SEGMENT_ROWS) {
                if (first_active_y < 0) {
                    first_active_y = seg_start;
                }
                last_active_y = y - 1;
                ++valid_segments;
            }
        } else {
            ++y;
        }
    }

    if (valid_segments < 2 || first_active_y < 0 ||
        (last_active_y - first_active_y + 1) < 30) {
        return false;
    }

    int in_bound_rows = 0;
    int white_rows = 0;
    int gap_count = 0;
    int cur_gap = 0;

    for (int y = first_active_y; y <= last_active_y; ++y) {
        if (!in_bounds[y]) {
            if (cur_gap >= eff_min_gap) {
                ++gap_count;
            }
            cur_gap = 0;
            continue;
        }
        ++in_bound_rows;
        if (has_white[y]) {
            ++white_rows;
            if (cur_gap >= eff_min_gap) {
                ++gap_count;
            }
            cur_gap = 0;
        } else {
            ++cur_gap;
        }
    }
    if (cur_gap >= eff_min_gap) {
        ++gap_count;
    }

    if (in_bound_rows < 30) {
        return false;
    }

    const double duty_cycle =
        static_cast<double>(white_rows) / static_cast<double>(in_bound_rows);
    return gap_count >= 1 && duty_cycle <= max_solid_duty_cycle;
}

/*
RANSAC based polynomial fitting for lane lines
*/
std::vector<adas::core::PolynomialLaneBoundary> fitLaneRANSAC(
    std::vector<cv::Point2f> input_points, int max_iters = 150,
    float inlier_threshold_px = 10.0f, int min_inlier_count = 20,
    double max_curvature_c2 = 0.0025) {
    size_t initial_pts = input_points.size();
    int passes = 0;

    thread_local std::mt19937 rng(std::random_device{}());

    std::vector<adas::core::PolynomialLaneBoundary> lanes;
    while (input_points.size() >= static_cast<size_t>(min_inlier_count)) {
        passes++;
        std::uniform_int_distribution<size_t> dist(0, input_points.size() - 1);

        std::vector<cv::Point2f> best_inliers;
        std::vector<cv::Point2f> best_outliers;
        size_t max_inlier_count = 0;

        for (int iter = 0; iter < max_iters; iter++) {
            std::vector<cv::Point2f> sample;
            for (int k = 0; k < 3; ++k) {
                sample.push_back(input_points[dist(rng)]);
            }

            auto candidate = fitPolynomialSVD(sample);
            if (!candidate.has_value())
                continue;

            if (max_curvature_c2 > 0.0 &&
                std::abs(candidate->c2) > max_curvature_c2) {
                continue;
            }

            std::vector<cv::Point2f> current_inliers;
            std::vector<cv::Point2f> current_outliers;

            current_inliers.reserve(input_points.size());
            current_outliers.reserve(input_points.size());

            for (const auto& pt : input_points) {
                double x = pt.y;
                double y_actual = pt.x;
                double y_pred = candidate->evaluate(x);

                if (std::abs(y_actual - y_pred) < inlier_threshold_px) {
                    current_inliers.push_back(pt);
                } else {
                    current_outliers.push_back(pt);
                }
            }

            if (current_inliers.size() > max_inlier_count) {
                max_inlier_count = current_inliers.size();
                best_inliers = std::move(current_inliers);
                best_outliers = std::move(current_outliers);
            }
        }

        if (best_inliers.size() < static_cast<size_t>(min_inlier_count)) {
            break;
        }

        auto lane = fitPolynomialSVD(best_inliers);
        if (!lane.has_value()) {
            break;
        }
        if (max_curvature_c2 > 0.0 && std::abs(lane->c2) > max_curvature_c2) {
            break;
        }
        lanes.push_back(lane.value());

        input_points = std::move(best_outliers);
    }

    return lanes;
}

// Helper to check if image_path starts with "webcam" and parse index n
bool parse_webcam_index(const std::string& path, int& camera_id) {
    std::string lower_path = path;
    std::transform(lower_path.begin(), lower_path.end(), lower_path.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    if (lower_path.rfind("webcam", 0) == 0) {
        std::string remaining = lower_path.substr(6);
        std::stringstream ss(remaining);
        if (ss >> camera_id) {
            return true;
        }
        camera_id = 0;  // Default to webcam 0 if no number specified
        return true;
    }
    return false;
}

// Helper to load camera intrinsics and perform undistortion
struct CameraIntrinsics {
    cv::Mat camera_matrix;
    cv::Mat dist_coeffs;
    int calib_width{0};
    int calib_height{0};
    bool use_fisheye{false};
    bool loaded{false};

    bool load(const std::string& path) {
        if (path.empty())
            return false;
        cv::FileStorage fs(path, cv::FileStorage::READ);
        if (!fs.isOpened()) {
            std::cerr << "[Intrinsics] Failed to open intrinsics file: " << path
                      << std::endl;
            return false;
        }
        fs["camera_matrix"] >> camera_matrix;
        fs["distortion_coefficients"] >> dist_coeffs;
        fs["image_width"] >> calib_width;
        fs["image_height"] >> calib_height;
        int fisheye_val = 0;
        fs["fisheye_model"] >> fisheye_val;
        use_fisheye = (fisheye_val != 0);

        if (camera_matrix.empty() || dist_coeffs.empty()) {
            std::cerr << "[Intrinsics] Invalid intrinsics file content: "
                      << path << std::endl;
            return false;
        }
        loaded = true;
        std::cout << "[Intrinsics] Loaded intrinsics from: " << path
                  << std::endl;
        return true;
    }

    cv::Mat get_scaled_K(const cv::Size& current_size) const {
        if (!loaded || calib_width <= 0 || calib_height <= 0)
            return camera_matrix;
        if (current_size.width == calib_width &&
            current_size.height == calib_height) {
            return camera_matrix;
        }
        cv::Mat K = camera_matrix.clone();
        double sx = static_cast<double>(current_size.width) / calib_width;
        double sy = static_cast<double>(current_size.height) / calib_height;
        K.at<double>(0, 0) *= sx;
        K.at<double>(0, 2) *= sx;
        K.at<double>(1, 1) *= sy;
        K.at<double>(1, 2) *= sy;
        return K;
    }

    void undistort(const cv::Mat& src, cv::Mat& dst) const {
        if (!loaded) {
            dst = src.clone();
            return;
        }
        cv::Mat K = get_scaled_K(src.size());
        if (use_fisheye) {
            cv::Mat new_K;
            cv::fisheye::estimateNewCameraMatrixForUndistortRectify(
                K, dist_coeffs, src.size(), cv::Matx33d::eye(), new_K, 1);
            cv::fisheye::undistortImage(src, dst, K, dist_coeffs, new_K);
        } else {
            cv::undistort(src, dst, K, dist_coeffs);
        }
    }

    void init_rectify_maps(const cv::Size& size, cv::Mat& map1,
                           cv::Mat& map2) const {
        if (!loaded)
            return;
        cv::Mat K = get_scaled_K(size);
        if (use_fisheye) {
            cv::Mat new_K;
            cv::fisheye::estimateNewCameraMatrixForUndistortRectify(
                K, dist_coeffs, size, cv::Matx33d::eye(), new_K, 1);
            cv::fisheye::initUndistortRectifyMap(K, dist_coeffs,
                                                 cv::Matx33d::eye(), new_K,
                                                 size, CV_16SC2, map1, map2);
        } else {
            cv::initUndistortRectifyMap(K, dist_coeffs, cv::Mat(), K, size,
                                        CV_16SC2, map1, map2);
        }
    }
};

}  // namespace

std::vector<adas::core::PolynomialLaneBoundary> detect_lanes(
    cv::Mat& bev, const adas::config::PerceptionConfig& config) {
    if (bev.empty())
        return {};

    // Convert to grayscale & threshold using config.white_pixel_threshold
    cv::Mat gray, binary;
    if (bev.channels() == 3) {
        cv::cvtColor(bev, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = bev;
    }
    cv::threshold(gray, binary, config.white_pixel_threshold, 255,
                  cv::THRESH_BINARY);

    double downscale = config.ransac_downscale;
    if (downscale > 0.0 && downscale < 1.0) {
        downscale = 1.0 / downscale;
    }
    if (downscale < 1.0) {
        downscale = 1.0;
    }

    cv::Mat binary_for_ransac;
    double scale_x = 1.0;
    double scale_y = 1.0;

    if (downscale > 1.0) {
        int downscaled_w =
            std::max(1, static_cast<int>(std::round(binary.cols / downscale)));
        int downscaled_h =
            std::max(1, static_cast<int>(std::round(binary.rows / downscale)));
        cv::resize(binary, binary_for_ransac,
                   cv::Size(downscaled_w, downscaled_h), 0, 0, cv::INTER_AREA);
        cv::threshold(binary_for_ransac, binary_for_ransac, 0, 255,
                      cv::THRESH_BINARY);
        scale_x = static_cast<double>(binary.cols) / downscaled_w;
        scale_y = static_cast<double>(binary.rows) / downscaled_h;
    } else {
        binary_for_ransac = binary;
    }

    // Extract candidate non-zero edge pixels
    std::vector<cv::Point> non_zero_locs;
    cv::findNonZero(binary_for_ransac, non_zero_locs);

    std::vector<cv::Point2f> input_points;
    input_points.reserve(non_zero_locs.size());
    if (downscale > 1.0) {
        for (const auto& pt : non_zero_locs) {
            input_points.emplace_back(
                static_cast<float>((pt.x + 0.5) * scale_x),
                static_cast<float>((pt.y + 0.5) * scale_y));
        }
    } else {
        for (const auto& pt : non_zero_locs) {
            input_points.emplace_back(static_cast<float>(pt.x),
                                      static_cast<float>(pt.y));
        }
    }

    int effective_min_inliers = config.min_inlier_count;
    if (downscale > 1.0) {
        int scaled = static_cast<int>(
            std::round(config.min_inlier_count / (downscale * downscale)));
        effective_min_inliers = std::max(10, scaled);
        if (config.min_inlier_count < 10) {
            effective_min_inliers = config.min_inlier_count;
        }
    }

    std::vector<adas::core::PolynomialLaneBoundary> detected_boundaries;

    // Fit boundaries using RANSAC parameters from config
    auto lanes =
        fitLaneRANSAC(input_points, config.ransac_iterations,
                      config.ransac_inlier_threshold, effective_min_inliers,
                      config.ransac_max_curvature);
    for (auto& lane : lanes) {
        lane.is_dashed = classifyBoundaryDashed(
            binary, lane, config.ransac_inlier_threshold,
            config.dashed_min_gap_px, config.dashed_max_duty_cycle);
    }
    if (!lanes.empty()) {
        detected_boundaries.insert(detected_boundaries.end(), lanes.begin(),
                                   lanes.end());
    }

    return detected_boundaries;
}

int detect_lanes_demo(const adas::config::PerceptionConfig& config,
                      cv::Mat ipm) {
    int camera_id = 0;
    bool is_webcam = parse_webcam_index(config.image_path, camera_id);

    CameraIntrinsics intrinsics;
    bool has_intrinsics = intrinsics.load(config.intrinsics_path);

    if (is_webcam) {
        std::cout << "[Live Demo] Opening Webcam ID: " << camera_id
                  << std::endl;
        cv::VideoCapture cap(camera_id);
        if (!cap.isOpened()) {
            std::cerr << "Failed to open webcam ID: " << camera_id << std::endl;
            return -1;
        }

        std::cout
            << "Running live webcam lane detection. Press ESC or 'q' to quit."
            << std::endl;

        cv::Mat frame, bev, gray, binary, debug_vis;
        cv::Mat map1, map2;
        bool maps_initialized = false;

        while (true) {
            cap >> frame;
            if (frame.empty()) {
                std::cerr << "Empty frame received from webcam." << std::endl;
                break;
            }

            if (has_intrinsics) {
                if (!maps_initialized) {
                    intrinsics.init_rectify_maps(frame.size(), map1, map2);
                    maps_initialized = true;
                }
                cv::Mat frame_undistorted;
                cv::remap(frame, frame_undistorted, map1, map2,
                          cv::INTER_LINEAR);
                frame = frame_undistorted;
            }

            cv::resize(frame, frame, cv::Size(640, 480));

            cv::warpPerspective(frame, bev, ipm, cv::Size(640, 480));

            // Run lane detection
            std::vector<adas::core::PolynomialLaneBoundary> boundaries =
                adas::perception::detect_lanes(bev, config);

            // Compute binary threshold visualization
            if (bev.channels() == 3) {
                cv::cvtColor(bev, gray, cv::COLOR_BGR2GRAY);
            } else {
                gray = bev;
            }
            cv::threshold(gray, binary, config.white_pixel_threshold, 255,
                          cv::THRESH_BINARY);

            debug_vis = bev.clone();

            for (size_t i = 0; i < boundaries.size(); ++i) {
                const auto& lane = boundaries[i];
                for (int y_coord = 0; y_coord < 480; y_coord += 2) {
                    double x_coord = lane.evaluate(y_coord);
                    if (x_coord >= 0 && x_coord < 640) {
                        cv::circle(
                            debug_vis,
                            cv::Point(static_cast<int>(x_coord), y_coord), 2,
                            cv::Scalar(0, 255, 0), -1);
                    }
                }
            }

            cv::imshow("Original Frame", frame);
            cv::imshow("BEV Binary", binary);
            cv::imshow("Fitted Lane (BEV)", debug_vis);

            int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q') {
                break;
            }
        }

        cap.release();
        cv::destroyAllWindows();
        return 0;
    }

    // Static image demo mode
    cv::Mat frame = cv::imread(config.image_path);
    if (frame.empty()) {
        std::cerr << "Failed to load image: " << config.image_path << std::endl;
        return -1;
    }

    if (has_intrinsics) {
        cv::Mat frame_undistorted;
        intrinsics.undistort(frame, frame_undistorted);
        frame = frame_undistorted;
    }

    cv::resize(frame, frame, cv::Size(640, 480));

    cv::Mat bev;
    cv::warpPerspective(frame, bev, ipm, cv::Size(640, 480));

    // Run lane detection using loaded configuration parameters
    std::vector<adas::core::PolynomialLaneBoundary> boundaries =
        adas::perception::detect_lanes(bev, config);

    // Compute binary image for visualization using config threshold
    cv::Mat gray, binary;
    if (bev.channels() == 3) {
        cv::cvtColor(bev, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = bev;
    }
    cv::threshold(gray, binary, config.white_pixel_threshold, 255,
                  cv::THRESH_BINARY);

    cv::Mat debug_vis = bev.clone();

    if (boundaries.empty()) {
        std::cout << "No valid lane boundaries detected." << std::endl;
    } else {
        for (size_t i = 0; i < boundaries.size(); ++i) {
            const auto& lane = boundaries[i];

            // Draw fitted polynomial curve
            for (int y_coord = 0; y_coord < 480; y_coord += 2) {
                double x_coord = lane.evaluate(y_coord);
                if (x_coord >= 0 && x_coord < 640) {
                    cv::circle(debug_vis,
                               cv::Point(static_cast<int>(x_coord), y_coord), 2,
                               cv::Scalar(0, 255, 0), -1);
                }
            }

            std::cout << "Fitted Polynomial [" << i << "]: y = " << lane.c0
                      << " + " << lane.c1 << "*x + " << lane.c2 << "*x^2 \n";
        }
    }

    cv::imshow("Original Frame", frame);
    cv::imshow("BEV Binary", binary);
    cv::imshow("Fitted Lane (BEV)", debug_vis);
    cv::waitKey(0);
    return 0;
}

}  // namespace adas::perception
