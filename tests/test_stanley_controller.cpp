#include "controller/stanley_controller.hpp"
#include "core/orchestrator.hpp"
#include "perception/lane_detection.hpp"
#include "perception/perceptionengine.hpp"
#include "perception/road_object.hpp"
#include "planning/planner.hpp"
#include "streaming/websocket_streamer.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>

int main() {
    std::cout << "[Test] Starting Stanley Controller test suite..." << std::endl;

    // 1. Test default construction and reasonable default values
    {
        adas::controller::StanleyController controller;
        assert(std::abs(controller.get_stanley_constant() - 1.0) < 1e-6);
        assert(std::abs(controller.stanley_constant() - 1.0) < 1e-6);
        assert(std::abs(controller.get_k() - 1.0) < 1e-6);
        assert(controller.get_max_steering_angle() > 0.0);
        assert(controller.get_softening_constant() > 0.0);
        std::cout << "[Test] Default construction passed." << std::endl;
    }

    // 2. Test getter and setter for Stanley constant and parameters
    {
        adas::controller::StanleyController controller;
        controller.set_stanley_constant(2.5);
        assert(std::abs(controller.get_stanley_constant() - 2.5) < 1e-6);
        assert(std::abs(controller.stanley_constant() - 2.5) < 1e-6);

        controller.set_max_steering_angle(0.65);
        assert(std::abs(controller.get_max_steering_angle() - 0.65) < 1e-6);

        controller.set_softening_constant(0.25);
        assert(std::abs(controller.get_softening_constant() - 0.25) < 1e-6);

        controller.set_wheelbase(1.8);
        assert(std::abs(controller.get_wheelbase() - 1.8) < 1e-6);
        std::cout << "[Test] Getters and setters passed." << std::endl;
    }

    // 3. Test constructor from configuration file with stanley constant
    {
        const std::string test_cfg_path = "test_controller_config.json";
        {
            std::ofstream out(test_cfg_path);
            out << "{\n"
                << "  \"stanley_constant\": 1.75,\n"
                << "  \"max_steering_angle\": 0.45,\n"
                << "  \"softening_constant\": 0.2\n"
                << "}\n";
        }

        adas::controller::StanleyController controller(test_cfg_path);
        assert(std::abs(controller.get_stanley_constant() - 1.75) < 1e-6);
        assert(std::abs(controller.get_max_steering_angle() - 0.45) < 1e-6);
        assert(std::abs(controller.get_softening_constant() - 0.2) < 1e-6);

        std::remove(test_cfg_path.c_str());
        std::cout << "[Test] Construction from JSON config file passed." << std::endl;
    }

    // 4. Test fallback to default when config file is missing or lacks the constant
    {
        // Non-existent file
        adas::controller::StanleyController ctrl_missing("non_existent_config.json");
        assert(std::abs(ctrl_missing.get_stanley_constant() - 1.0) < 1e-6);

        // File exists but does not specify stanley constant (like live_lane_demo.json)
        adas::controller::StanleyController ctrl_fallback("config/live_lane_demo.json");
        assert(std::abs(ctrl_fallback.get_stanley_constant() - 1.0) < 1e-6);

        std::cout << "[Test] Fallback to default Stanley constant passed." << std::endl;
    }

    // 5. Test construction from PerceptionConfig struct
    {
        adas::config::PerceptionConfig cfg;
        cfg.stanley_k = 3.2;
        cfg.max_steering_angle = 0.5;
        cfg.softening_constant = 0.15;

        adas::controller::StanleyController controller(cfg);
        assert(std::abs(controller.get_stanley_constant() - 3.2) < 1e-6);
        assert(std::abs(controller.get_max_steering_angle() - 0.5) < 1e-6);
        assert(std::abs(controller.get_softening_constant() - 0.15) < 1e-6);
        std::cout << "[Test] Construction from PerceptionConfig passed." << std::endl;
    }

    // 6. Test Stanley control law: Straight path with 0 error
    {
        adas::controller::StanleyController controller(1.0);

        adas::core::Trajectory traj;
        for (int i = 0; i < 10; ++i) {
            traj.points.push_back({static_cast<double>(i) * 0.5, 0.0, 0.0, 2.0});
        }

        adas::core::VehicleControlCommand cmd = controller.compute_control_command(traj);
        assert(std::abs(cmd.target_steering_angle) < 1e-4);
        assert(std::abs(cmd.target_velocity - 2.0) < 1e-6);
        assert(!cmd.emergency_brake);
        std::cout << "[Test] Zero error straight tracking passed: steering=" << cmd.target_steering_angle << std::endl;
    }

    // 7. Test Stanley control law: Cross-track error
    {
        adas::controller::StanleyController controller(1.0);

        // Path is 1.0 meter to the right (+y)
        adas::core::Trajectory traj_right;
        for (int i = 0; i < 10; ++i) {
            traj_right.points.push_back({static_cast<double>(i) * 0.5, 1.0, 0.0, 2.0});
        }

        // Path is 1.0 meter to the left (-y)
        adas::core::Trajectory traj_left;
        for (int i = 0; i < 10; ++i) {
            traj_left.points.push_back({static_cast<double>(i) * 0.5, -1.0, 0.0, 2.0});
        }

        adas::core::VehicleControlCommand cmd_right = controller.compute_control_command(traj_right);
        adas::core::VehicleControlCommand cmd_left = controller.compute_control_command(traj_left);

        // When path is to the right, vehicle should steer right (+delta)
        assert(cmd_right.target_steering_angle > 0.0);
        // When path is to the left, vehicle should steer left (-delta)
        assert(cmd_left.target_steering_angle < 0.0);
        // Symmetric
        assert(std::abs(cmd_right.target_steering_angle + cmd_left.target_steering_angle) < 1e-6);

        std::cout << "[Test] Cross-track steering passed: right=" << cmd_right.target_steering_angle
                  << ", left=" << cmd_left.target_steering_angle << std::endl;
    }

    // 8. Test Stanley control law: Heading error
    {
        adas::controller::StanleyController controller(1.0);

        // Straight path along x
        adas::core::Trajectory straight_traj;
        for (int i = 0; i < 10; ++i) {
            straight_traj.points.push_back({static_cast<double>(i) * 0.5, 0.0, 0.0, 2.0});
        }

        // Vehicle heading angled +0.1 rad to the right
        adas::core::EgoState ego_right;
        ego_right.x = 0.0;
        ego_right.y = 0.0;
        ego_right.yaw = 0.1;
        ego_right.velocity = 2.0;

        adas::core::VehicleControlCommand cmd = controller.compute_control_command(straight_traj, ego_right);
        // Heading error = 0.0 - 0.1 = -0.1. Cross-track is 0. Steering should be negative (steer left).
        assert(cmd.target_steering_angle < 0.0);
        assert(std::abs(cmd.target_steering_angle - (-0.1)) < 1e-4);

        std::cout << "[Test] Pure heading error tracking passed: steering=" << cmd.target_steering_angle << std::endl;
    }

    // 9. Test steering angle clamping
    {
        adas::controller::StanleyController controller(1.0, 0.4); // max steer 0.4 rad

        adas::core::Trajectory traj_far;
        for (int i = 0; i < 10; ++i) {
            traj_far.points.push_back({static_cast<double>(i) * 0.5, 100.0, 0.0, 2.0});
        }

        adas::core::VehicleControlCommand cmd = controller.compute_control_command(traj_far);
        assert(std::abs(cmd.target_steering_angle - 0.4) < 1e-6);
        std::cout << "[Test] Steering angle clamping passed: angle=" << cmd.target_steering_angle << std::endl;
    }

    // 10. Test emergency stop handling
    {
        adas::controller::StanleyController controller;

        adas::core::Trajectory estop_traj;
        estop_traj.is_emergency_stop = true;
        for (int i = 0; i < 5; ++i) {
            estop_traj.points.push_back({static_cast<double>(i) * 0.5, 1.0, 0.0, 2.0});
        }

        adas::core::VehicleControlCommand cmd = controller.compute_control_command(estop_traj);
        assert(cmd.emergency_brake == true);
        assert(cmd.target_velocity == 0.0);
        assert(cmd.target_steering_angle == 0.0);

        // Empty trajectory
        adas::core::Trajectory empty_traj;
        adas::core::VehicleControlCommand cmd_empty = controller.compute_control_command(empty_traj);
        assert(cmd_empty.target_velocity == 0.0);
        std::cout << "[Test] Emergency stop handling passed." << std::endl;
    }

    // 11. Test Planner to StanleyController pipeline integration
    {
        adas::config::PerceptionConfig config;
        config.num_poses = 10;
        config.path_step_size = 0.5;
        config.cruise_velocity = 2.0;
        config.stanley_k = 1.2;

        adas::planning::Planner planner(config);
        adas::core::WorldModel wm;
        // Lane shifted 0.8m to the right
        wm.current_lane.centerline = {.c0 = 0.8, .c1 = 0.0, .c2 = 0.0};

        adas::core::Trajectory planned_traj = planner.plan_trajectory(wm);
        assert(planned_traj.points.size() == 10);

        adas::controller::StanleyController controller(config);
        adas::core::VehicleControlCommand cmd = controller.compute_control_command(planned_traj);

        assert(cmd.target_velocity == 2.0);
        assert(cmd.target_steering_angle > 0.0); // should steer right toward centerline
        assert(!cmd.emergency_brake);
        std::cout << "[Test] Planner -> Controller integration passed: steering="
                  << cmd.target_steering_angle << ", vel=" << cmd.target_velocity << std::endl;
    }

    // 12. Test VehicleControlCommand JSON serialization and deserialization
    {
        adas::core::VehicleControlCommand cmd;
        cmd.timestamp_us = 987654;
        cmd.target_steering_angle = 0.25;
        cmd.target_velocity = 3.5;
        cmd.target_acceleration = 0.5;
        cmd.emergency_brake = false;

        nlohmann::json j;
        adas::core::to_json(j, cmd);
        assert(j["timestamp_us"] == 987654);
        assert(j["target_steering_angle"] == 0.25);
        assert(j["target_velocity"] == 3.5);
        assert(j["emergency_brake"] == false);

        adas::core::VehicleControlCommand parsed;
        adas::core::from_json(j, parsed);
        assert(parsed.timestamp_us == 987654);
        assert(parsed.target_steering_angle == 0.25);
        assert(parsed.target_velocity == 3.5);
        assert(parsed.emergency_brake == false);

        std::cout << "[Test] VehicleControlCommand serialization passed." << std::endl;
    }

    // 13. Test Stop Sign Planning and Velocity Scaling
    {
        adas::config::PerceptionConfig config;
        config.num_poses = 10;
        config.path_step_size = 0.2;
        config.cruise_velocity = 2.0;
        config.enable_stop_signs = true;
        config.stop_sign_distance = 2.0;
        config.stop_sign_buffer = 0.4;
        config.stop_sign_hold_time_s = 1.0;

        adas::planning::Planner planner(config);
        adas::core::WorldModel wm;

        // A. Without stop signs in obstacles -> cruise velocity
        adas::core::Trajectory traj_no_sign = planner.plan_trajectory(wm);
        assert(traj_no_sign.points[0].target_velocity == 2.0);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);

        // B. With stop sign outside stop_sign_distance (e.g. 3.0m) -> cruise velocity
        adas::core::TrackedObject sign_far;
        sign_far.label = "stop sign";
        sign_far.position.x = 3.0;
        wm.obstacles.push_back(sign_far);

        adas::core::Trajectory traj_far = planner.plan_trajectory(wm);
        assert(traj_far.points[0].target_velocity == 2.0);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);

        // C. With stop sign within deceleration zone (e.g. 1.2m) -> decelerates
        wm.obstacles[0].position.x = 1.2;
        adas::core::Trajectory traj_decel = planner.plan_trajectory(wm);
        // Distance to stop line = 1.2 - 0.4 = 0.8m. Total decel distance = 2.0 - 0.4 = 1.6m.
        // Ratio at pose 0 = 0.8 / 1.6 = 0.5 -> vel = 1.0m/s.
        assert(std::abs(traj_decel.points[0].target_velocity - 1.0) < 1e-4);
        // Waypoint at x=0.8m is at stop line -> velocity = 0.0
        assert(traj_decel.points[4].target_velocity == 0.0);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);

        // D. Reached stop buffer (e.g. 0.42m -> dist to stop = 0.02m <= 0.05m) -> STOPPED
        wm.obstacles[0].position.x = 0.42;
        adas::core::Trajectory traj_stopped = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::STOPPED);
        for (const auto& pt : traj_stopped.points) {
            assert(pt.target_velocity == 0.0);
        }

        // Still stopped before 1.0 second expires
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        traj_stopped = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::STOPPED);
        assert(traj_stopped.points[0].target_velocity == 0.0);

        // E. After 1.0 second has elapsed -> PROCEEDING
        std::this_thread::sleep_for(std::chrono::milliseconds(850));
        adas::core::Trajectory traj_proceeding = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::PROCEEDING);
        assert(traj_proceeding.points[0].target_velocity == 2.0);

        // F. Stop sign leaves the frame -> back to CRUISING
        wm.obstacles.clear();
        adas::core::Trajectory traj_cleared = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);
        assert(traj_cleared.points[0].target_velocity == 2.0);

        std::cout << "[Test] Stop sign planning, deceleration, 1s pause, and proceed passed." << std::endl;
    }

    // 9. Test ransac_downscale config serialization and lane detection with downscaling
    {
        // A. Config serialization and deserialization
        adas::config::PerceptionConfig default_cfg;
        assert(std::abs(default_cfg.ransac_downscale - 1.0) < 1e-6);

        nlohmann::json j_float = {{"ransac_downscale", 4.0}};
        adas::config::PerceptionConfig cfg_float;
        adas::config::from_json(j_float, cfg_float);
        assert(std::abs(cfg_float.ransac_downscale - 4.0) < 1e-6);

        nlohmann::json j_int = {{"ransac_downscale", 2}};
        adas::config::PerceptionConfig cfg_int;
        adas::config::from_json(j_int, cfg_int);
        assert(std::abs(cfg_int.ransac_downscale - 2.0) < 1e-6);

        nlohmann::json serialized = cfg_float;
        assert(serialized.contains("ransac_downscale"));
        assert(std::abs(serialized["ransac_downscale"].get<double>() - 4.0) < 1e-6);

        // B. Test detect_lanes with synthetic 640x480 BEV image
        cv::Mat bev = cv::Mat::zeros(480, 640, CV_8UC3);
        // Draw two vertical white lane lines at x = 220 and x = 420
        cv::line(bev, cv::Point(220, 100), cv::Point(220, 450), cv::Scalar(255, 255, 255), 6);
        cv::line(bev, cv::Point(420, 100), cv::Point(420, 450), cv::Scalar(255, 255, 255), 6);

        adas::config::PerceptionConfig test_cfg;
        test_cfg.white_pixel_threshold = 200;
        test_cfg.ransac_iterations = 50;
        test_cfg.ransac_inlier_threshold = 15.0f;
        test_cfg.min_inlier_count = 500;

        // Test at full resolution (ransac_downscale = 1.0)
        test_cfg.ransac_downscale = 1.0;
        auto lanes_full = adas::perception::detect_lanes(bev, test_cfg);
        assert(lanes_full.size() == 2);
        double full_x1 = lanes_full[0].evaluate(300.0);
        double full_x2 = lanes_full[1].evaluate(300.0);
        if (full_x1 > full_x2) std::swap(full_x1, full_x2);
        assert(std::abs(full_x1 - 220.0) < 5.0);
        assert(std::abs(full_x2 - 420.0) < 5.0);

        // Test at reduced resolution (ransac_downscale = 4.0)
        test_cfg.ransac_downscale = 4.0;
        auto lanes_downscaled = adas::perception::detect_lanes(bev, test_cfg);
        assert(lanes_downscaled.size() == 2);
        double down_x1 = lanes_downscaled[0].evaluate(300.0);
        double down_x2 = lanes_downscaled[1].evaluate(300.0);
        if (down_x1 > down_x2) std::swap(down_x1, down_x2);
        assert(std::abs(down_x1 - 220.0) < 6.0);
        assert(std::abs(down_x2 - 420.0) < 6.0);

        std::cout << "[Test] ransac_downscale config and reduced-resolution lane detection passed." << std::endl;
    }

    // 10. Test lookahead_distance config serialization and Planner getter/setter
    {
        adas::config::PerceptionConfig default_cfg;
        assert(std::abs(default_cfg.lookahead_distance - 0.0) < 1e-6);

        nlohmann::json j = {{"lookahead_distance", 0.35}};
        adas::config::PerceptionConfig cfg;
        adas::config::from_json(j, cfg);
        assert(std::abs(cfg.lookahead_distance - 0.35) < 1e-6);

        nlohmann::json serialized = cfg;
        assert(serialized.contains("lookahead_distance"));
        assert(std::abs(serialized["lookahead_distance"].get<double>() - 0.35) < 1e-6);

        adas::planning::Planner planner(cfg);
        assert(std::abs(planner.get_lookahead_distance() - 0.35) < 1e-6);
        planner.set_lookahead_distance(0.5);
        assert(std::abs(planner.get_lookahead_distance() - 0.5) < 1e-6);
        std::cout << "[Test] lookahead_distance config serialization and Planner getter/setter passed." << std::endl;
    }

    // 11. Test path planning with lookahead_distance extrapolation and pose yaw calculation
    {
        adas::config::PerceptionConfig cfg;
        cfg.num_poses = 5;
        cfg.path_step_size = 0.2;
        cfg.cruise_velocity = 1.5;
        cfg.lookahead_distance = 0.4;  // 40 cm blind spot ahead of front of car

        adas::planning::Planner planner(cfg);

        // A. Test yaw calculation on a straight metric path (c0=0.5, c1=0.0, c2=0.0)
        adas::core::WorldModel wm_straight;
        wm_straight.current_lane.centerline = {.c0 = 0.5, .c1 = 0.0, .c2 = 0.0};
        auto traj_straight = planner.plan_trajectory(wm_straight);
        assert(traj_straight.points.size() == 5);
        for (size_t i = 0; i < traj_straight.points.size(); ++i) {
            assert(std::abs(traj_straight.points[i].yaw) < 1e-6); // straight ahead -> yaw=0
            assert(std::abs(traj_straight.points[i].y - 0.5) < 1e-6);
        }

        // B. Test yaw calculation on an angled path (turning right: c0=0.0, c1=0.2, c2=0.0)
        // In metric mode: y(x) = c1 * (x - lookahead_distance)
        adas::core::WorldModel wm_angled;
        wm_angled.current_lane.centerline = {.c0 = 0.0, .c1 = 0.2, .c2 = 0.0};
        auto traj_angled = planner.plan_trajectory(wm_angled);
        assert(traj_angled.points.size() == 5);
        // Expected slope dy/dx = 0.2 -> expected yaw = atan2(0.2 * dx, dx) = atan2(0.04, 0.2) = atan(0.2)
        double expected_yaw = std::atan2(0.2 * 0.2, 0.2);
        for (size_t i = 0; i < traj_angled.points.size(); ++i) {
            assert(std::abs(traj_angled.points[i].yaw - expected_yaw) < 1e-4);
            assert(traj_angled.points[i].yaw > 0.0); // pointing right in direction of travel
        }

        // C. Test BEV pixel model smooth blind-zone connection with lookahead_distance
        // Centerline in BEV pixels: c0 = 350.0 (shifted 30 pixels right of vehicle center 320.0),
        // c1 = -0.05 (tilts to the right as forward distance increases / as y_bev decreases)
        adas::core::WorldModel wm_bev;
        wm_bev.current_lane.centerline = {.c0 = 350.0, .c1 = -0.05, .c2 = 0.0};
        auto traj_bev = planner.plan_trajectory(wm_bev);
        assert(traj_bev.points.size() == 5);

        // Pose 0 connects smoothly from vehicle origin (0, 0) toward visible BEV anchor (y_bev = 260)
        assert(std::abs(traj_bev.points[0].y) < 1e-6);
        // Pose 3 (x = 0.6 >= x_anchor = 0.5848) evaluates directly on the BEV polynomial
        double yb_3 = 480.0 - (0.6 - 0.4) / 0.00084;
        double expected_y3 = ((350.0 - 0.05 * yb_3) - 320.0) * 0.00084;
        assert(std::abs(traj_bev.points[3].y - expected_y3) < 1e-4);

        // All poses have yaw pointing in direction of travel
        for (size_t i = 0; i < traj_bev.points.size(); ++i) {
            assert(traj_bev.points[i].yaw > 0.0); // positive yaw pointing in direction of travel
        }

        std::cout << "[Test] lookahead_distance smooth blind-zone connection and pose yaw calculation passed." << std::endl;
    }

    // 12. Test default_lane_width_m and max_lost_lane_frames config serialization
    {
        adas::config::PerceptionConfig cfg;
        cfg.default_lane_width_m = 0.22;
        cfg.max_lost_lane_frames = 7;

        nlohmann::json j = cfg;
        assert(j.contains("default_lane_width_m"));
        assert(std::abs(j["default_lane_width_m"].get<double>() - 0.22) < 1e-6);
        assert(j.contains("max_lost_lane_frames"));
        assert(j["max_lost_lane_frames"].get<int>() == 7);

        adas::config::PerceptionConfig cfg_loaded;
        adas::config::from_json(j, cfg_loaded);
        assert(std::abs(cfg_loaded.default_lane_width_m - 0.22) < 1e-6);
        assert(cfg_loaded.max_lost_lane_frames == 7);

        std::cout << "[Test] default_lane_width_m and max_lost_lane_frames config passed." << std::endl;
    }

    // 13. Test PerceptionEngine single-line synthesis and temporal persistence on curves
    {
        adas::config::PerceptionConfig cfg;
        cfg.min_inlier_count = 50;
        cfg.white_pixel_threshold = 200;
        cfg.ransac_iterations = 50;
        cfg.default_lane_width_m = 0.168; // 0.168m / 0.00084 = 200 px width
        cfg.max_lost_lane_frames = 3;

        adas::perception::PerceptionEngine engine(cfg);
        // Use identity IPM so our drawn synthetic frame corresponds directly to BEV
        engine.set_ipm(cv::Mat::eye(3, 3, CV_32F));

        // A. Single RIGHT boundary detection (common on left curves when inner left line exits FOV)
        cv::Mat frame_right = cv::Mat::zeros(480, 640, CV_8UC3);
        // Draw vertical right lane at x = 420
        for (int y = 50; y < 450; ++y) {
            for (int dx = -2; dx <= 2; ++dx) {
                frame_right.at<cv::Vec3b>(y, 420 + dx) = cv::Vec3b(255, 255, 255);
            }
        }

        auto lane_opt1 = engine.process_lanes(frame_right);
        assert(lane_opt1.has_value());
        assert(engine.get_lost_lane_frame_count() == 0);
        // The detected line at 420 should be classified as right boundary
        assert(std::abs(lane_opt1->right_boundary.evaluate(300.0) - 420.0) < 5.0);
        // Left boundary synthesized at 420 - 200 = 220
        assert(std::abs(lane_opt1->left_boundary.evaluate(300.0) - 220.0) < 10.0);
        // Centerline synthesized at 420 - 100 = 320
        assert(std::abs(lane_opt1->centerline.evaluate(300.0) - 320.0) < 10.0);
        assert(std::abs(lane_opt1->lane_width - 0.168) < 0.02);

        // B. Temporal persistence across dropouts (0 lines detected)
        cv::Mat blank_frame = cv::Mat::zeros(480, 640, CV_8UC3);

        // Frame drop 1
        auto drop1 = engine.process_lanes(blank_frame);
        assert(drop1.has_value()); // Persisted from previous frame!
        assert(engine.get_lost_lane_frame_count() == 1);
        assert(std::abs(drop1->centerline.evaluate(300.0) - 320.0) < 10.0);

        // Frame drop 2
        auto drop2 = engine.process_lanes(blank_frame);
        assert(drop2.has_value());
        assert(engine.get_lost_lane_frame_count() == 2);

        // Frame drop 3 (up to max_lost_lane_frames=3)
        auto drop3 = engine.process_lanes(blank_frame);
        assert(drop3.has_value());
        assert(engine.get_lost_lane_frame_count() == 3);

        // Frame drop 4 (> max_lost_lane_frames -> should drop lane)
        auto drop4 = engine.process_lanes(blank_frame);
        assert(!drop4.has_value());
        assert(engine.get_lost_lane_frame_count() == 4);

        // C. Single LEFT boundary detection with curvature (common on right curves)
        // Reset lane tracker for clean test
        engine.reset_lane_tracker();
        cv::Mat frame_left_curve = cv::Mat::zeros(480, 640, CV_8UC3);
        // Draw curved line: x(y) = 220 + 0.05 * y
        for (int y = 50; y < 450; ++y) {
            int cx = static_cast<int>(std::round(220.0 + 0.05 * y));
            for (int dx = -2; dx <= 2; ++dx) {
                frame_left_curve.at<cv::Vec3b>(y, cx + dx) = cv::Vec3b(255, 255, 255);
            }
        }

        auto lane_opt2 = engine.process_lanes(frame_left_curve);
        assert(lane_opt2.has_value());
        assert(engine.get_lost_lane_frame_count() == 0);
        // Classified as left boundary (eval at 300 is 220 + 15 = 235 < 320)
        assert(std::abs(lane_opt2->left_boundary.evaluate(300.0) - 235.0) < 5.0);
        // Right boundary synthesized at 235 + 200 = 435
        assert(std::abs(lane_opt2->right_boundary.evaluate(300.0) - 435.0) < 10.0);
        // Centerline synthesized at 235 + 100 = 335
        assert(std::abs(lane_opt2->centerline.evaluate(300.0) - 335.0) < 10.0);
        // Slope c1 preserved on synthesized boundary and centerline
        assert(std::abs(lane_opt2->centerline.c1 - lane_opt2->left_boundary.c1) < 1e-4);
        assert(std::abs(lane_opt2->right_boundary.c1 - lane_opt2->left_boundary.c1) < 1e-4);

        std::cout << "[Test] Single-line synthesis and temporal persistence passed." << std::endl;
    }

    // 14. Test stanley_k JSON parsing and turn-approach steering direction (adas_demo scenario)
    {
        nlohmann::json j = {
            {"stanley_k", 2.0},
            {"max_steering_angle", 0.52},
            {"lookahead_distance", 0.3},
            {"cruise_velocity", 20.0},
            {"num_poses", 10},
            {"path_step_size", 0.1}
        };
        adas::config::PerceptionConfig cfg;
        adas::config::from_json(j, cfg);
        assert(std::abs(cfg.stanley_k - 2.0) < 1e-6);
        assert(std::abs(cfg.max_steering_angle - 0.52) < 1e-6);

        adas::planning::Planner planner(cfg);
        adas::controller::StanleyController controller(cfg);

        // A. Approaching a RIGHT turn: straight near bottom (y_bev=340..420), curving right ahead (y_bev=140..260)
        // Polynomial fit: x_bev(y_bev) = 598.125 - 1.61905 * y_bev + 0.00230655 * y_bev^2
        // Previously, extrapolating backwards to y_bev=837 produced -62 deg LEFT steering!
        adas::core::WorldModel wm_right_turn;
        wm_right_turn.current_lane.lane_id = 1;
        wm_right_turn.current_lane.centerline = {
            .c0 = 598.125,
            .c1 = -1.61904762,
            .c2 = 0.00230654762
        };
        auto traj_right_turn = planner.plan_trajectory(wm_right_turn);
        auto cmd_right_turn = controller.compute_control_command(traj_right_turn);
        assert(traj_right_turn.points[0].yaw > 0.0);
        assert(cmd_right_turn.target_steering_angle > 0.0); // MUST steer right (+)

        // B. Approaching a LEFT turn (mirrored across x_bev = 320.0)
        // x_bev_left(y) = 640.0 - x_bev_right(y)
        adas::core::WorldModel wm_left_turn;
        wm_left_turn.current_lane.lane_id = 1;
        wm_left_turn.current_lane.centerline = {
            .c0 = 640.0 - 598.125,
            .c1 = 1.61904762,
            .c2 = -0.00230654762
        };
        auto traj_left_turn = planner.plan_trajectory(wm_left_turn);
        auto cmd_left_turn = controller.compute_control_command(traj_left_turn);
        assert(traj_left_turn.points[0].yaw < 0.0);
        assert(cmd_left_turn.target_steering_angle < 0.0); // MUST steer left (-)
        assert(std::abs(cmd_right_turn.target_steering_angle + cmd_left_turn.target_steering_angle) < 1e-6);

        // C. Left turn where top-edge intercept c0 happens to be near 0.0 (e.g. c0 = 5.0) with lane_id = 1
        adas::core::WorldModel wm_left_zero_c0;
        wm_left_zero_c0.current_lane.lane_id = 1;
        wm_left_zero_c0.current_lane.centerline = {
            .c0 = 5.0,
            .c1 = 1.61904762,
            .c2 = -0.00230654762
        };
        auto traj_zero_c0 = planner.plan_trajectory(wm_left_zero_c0);
        auto cmd_zero_c0 = controller.compute_control_command(traj_zero_c0);
        assert(cmd_zero_c0.target_steering_angle < 0.0); // Still detected as BEV pixels and steers left

        std::cout << "[Test] stanley_k JSON parsing and turn-approach steering direction passed." << std::endl;
    }

    // 15. Test ransac_max_curvature config and bogus high-curvature U-loop rejection
    {
        adas::config::PerceptionConfig cfg;
        assert(std::abs(cfg.ransac_max_curvature - 0.0025) < 1e-6);

        nlohmann::json j = {{"ransac_max_curvature", 0.0025}};
        adas::config::PerceptionConfig cfg_loaded;
        adas::config::from_json(j, cfg_loaded);
        assert(std::abs(cfg_loaded.ransac_max_curvature - 0.0025) < 1e-6);

        nlohmann::json j_out = cfg_loaded;
        assert(j_out.contains("ransac_max_curvature"));
        assert(std::abs(j_out["ransac_max_curvature"].get<double>() - 0.0025) < 1e-6);

        // Synthetic BEV image with 1 normal right lane line + 1 overly curved bogus U-shape (c2 = 0.004 > 0.0025)
        cv::Mat bev = cv::Mat::zeros(480, 640, CV_8UC3);
        // Valid right lane: gentle curve c2 = -0.001
        for (int y = 20; y < 440; ++y) {
            double dy = y - 240.0;
            int cx = static_cast<int>(std::round(440.0 - 0.001 * dy * dy));
            for (int dx = -4; dx <= 4; ++dx) {
                if (cx + dx >= 0 && cx + dx < 640) {
                    bev.at<cv::Vec3b>(y, cx + dx) = cv::Vec3b(255, 255, 255);
                }
            }
        }
        // Extreme U-loop on left: c2 = +0.005 (exceeds ransac_max_curvature = 0.0025)
        for (int y = 40; y < 440; ++y) {
            double dy = y - 240.0;
            int cx = static_cast<int>(std::round(60.0 + 0.005 * dy * dy));
            for (int dx = -3; dx <= 3; ++dx) {
                if (cx + dx >= 0 && cx + dx < 640) {
                    bev.at<cv::Vec3b>(y, cx + dx) = cv::Vec3b(255, 255, 255);
                }
            }
        }

        cfg.white_pixel_threshold = 200;
        cfg.ransac_iterations = 80;
        cfg.ransac_inlier_threshold = 15.0f;
        cfg.min_inlier_count = 300;
        cfg.ransac_max_curvature = 0.0025;

        auto lanes = adas::perception::detect_lanes(bev, cfg);
        assert(lanes.size() == 1); // Only the valid lane accepted; extreme U-loop rejected
        assert(std::abs(lanes[0].c2) <= cfg.ransac_max_curvature);

        std::cout << "[Test] ransac_max_curvature config and U-loop rejection passed." << std::endl;
    }

    // 16. Test steep curve single-line side classification, perpendicular offset, and split-tape guard
    {
        adas::config::PerceptionConfig cfg;
        cfg.min_inlier_count = 50;
        cfg.white_pixel_threshold = 200;
        cfg.ransac_iterations = 80;
        cfg.ransac_inlier_threshold = 15.0f;
        cfg.default_lane_width_m = 0.27; // 0.27 / 0.00084 = ~321.4 px

        adas::perception::PerceptionEngine engine(cfg);
        engine.set_ipm(cv::Mat::eye(3, 3, CV_32F));

        // A. Steep left-turn outer right line that has swept left of BEV center (eval_x < 320 at y=300)
        // Line: x(y) = -100 + 1.0 * y -> at y=300, eval_x = 200 (< 320), slope = +1.0 (> 0.35)
        // Must be classified as RIGHT (outer) boundary and shifted left perpendicularly by 0.5 * W * sqrt(2)
        cv::Mat bev_steep_left = cv::Mat::zeros(480, 640, CV_8UC3);
        for (int y = 120; y < 440; ++y) {
            int cx = y - 100;
            for (int dx = -3; dx <= 3; ++dx) {
                if (cx + dx >= 0 && cx + dx < 640) {
                    bev_steep_left.at<cv::Vec3b>(y, cx + dx) = cv::Vec3b(255, 255, 255);
                }
            }
        }

        auto lane_steep = engine.process_lanes(bev_steep_left);
        assert(lane_steep.has_value());
        // Detected line at x(300) ~ 200 must be right_boundary, NOT left_boundary
        assert(std::abs(lane_steep->right_boundary.evaluate(300.0) - 200.0) < 10.0);
        // Expected perpendicular horizontal shift = 0.5 * (0.27/0.00084) * sqrt(1 + 1^2) ~ 227.3 px
        double expected_center_x = 200.0 - 0.5 * (0.27 / 0.00084) * std::sqrt(2.0);
        assert(std::abs(lane_steep->centerline.evaluate(300.0) - expected_center_x) < 15.0);
        assert(std::abs(lane_steep->lane_width - 0.27) < 0.01);

        // B. Two lines placed implausibly close (60 px apart < 0.55 * 321.4 px) should NOT corrupt lane width
        engine.reset_lane_tracker();
        cv::Mat bev_narrow = cv::Mat::zeros(480, 640, CV_8UC3);
        for (int y = 80; y < 440; ++y) {
            for (int dx = -2; dx <= 2; ++dx) {
                bev_narrow.at<cv::Vec3b>(y, 400 + dx) = cv::Vec3b(255, 255, 255);
                bev_narrow.at<cv::Vec3b>(y, 460 + dx) = cv::Vec3b(255, 255, 255);
            }
        }
        auto lane_narrow = engine.process_lanes(bev_narrow);
        assert(lane_narrow.has_value());
        // Rejected bogus 60px width, fell back to default 0.27m width
        assert(std::abs(lane_narrow->lane_width - 0.27) < 0.01);

        std::cout << "[Test] Steep curve classification, perpendicular offset, and split-tape guard passed." << std::endl;
    }

    // 17. Test stop_sign_min_velocity ramp floor (ramping down to 15 before stopping)
    {
        adas::config::PerceptionConfig cfg;
        assert(std::abs(cfg.stop_sign_min_velocity - 15.0) < 1e-6);

        nlohmann::json j = {{"stop_sign_min_velocity", 15.0}};
        adas::config::PerceptionConfig cfg_loaded;
        adas::config::from_json(j, cfg_loaded);
        assert(std::abs(cfg_loaded.stop_sign_min_velocity - 15.0) < 1e-6);

        cfg.num_poses = 5;
        cfg.path_step_size = 0.2;
        cfg.cruise_velocity = 20.0;
        cfg.enable_stop_signs = true;
        cfg.stop_sign_distance = 2.0;
        cfg.stop_sign_buffer = 0.4;
        cfg.stop_sign_hold_time_s = 1.0;

        adas::planning::Planner planner(cfg);
        adas::core::WorldModel wm;
        adas::core::TrackedObject sign;
        sign.label = "stop sign";

        // Midpoint of deceleration zone (1.2m -> d_rem=0.8m, ratio=0.5 -> 15 + 5*0.5 = 17.5)
        sign.position.x = 1.2;
        wm.obstacles.push_back(sign);
        auto traj_mid = planner.plan_trajectory(wm);
        assert(std::abs(traj_mid.points[0].target_velocity - 17.5) < 1e-4);

        // Very close to stop buffer (0.5m -> d_rem=0.1m, ratio=0.0625 -> stays above 15.0)
        wm.obstacles[0].position.x = 0.5;
        auto traj_near = planner.plan_trajectory(wm);
        assert(traj_near.points[0].target_velocity >= 15.0);
        assert(std::abs(traj_near.points[0].target_velocity - 15.3125) < 1e-4);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);

        // Reaches stopping threshold (0.42m -> STOPPED -> target_velocity = 0.0)
        wm.obstacles[0].position.x = 0.42;
        auto traj_stop = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::STOPPED);
        assert(traj_stop.points[0].target_velocity == 0.0);

        std::cout << "[Test] stop_sign_min_velocity ramp floor and stop passed." << std::endl;
    }

    // 18. Test Orchestrator STOP state and stop_vehicle command generation
    {
        adas::config::PerceptionConfig cfg;
        cfg.enable_webserver = false;
        cfg.mcu_link_enabled = false;

        adas::core::Orchestrator orch(cfg);
        assert(!orch.is_stopped());
        assert(orch.get_state() == adas::core::Orchestrator::CRUISE);

        orch.set_state(adas::core::Orchestrator::STOPPED);
        assert(orch.is_stopped());
        assert(orch.get_state() == adas::core::Orchestrator::STOPPED);

        auto stop_cmd = orch.stop_vehicle();
        assert(stop_cmd.target_velocity == 0.0);
        assert(stop_cmd.target_steering_angle == 0.0);
        assert(stop_cmd.emergency_brake == true);

        orch.set_state(adas::core::Orchestrator::CRUISE);
        assert(!orch.is_stopped());

        std::cout << "[Test] Orchestrator STOP state and stop_vehicle command passed." << std::endl;
    }

    // 19. Test confidence_threshold config, RoadObject stop-sign edge cropping, and Planner exit trigger
    {
        // A. confidence_threshold JSON serialization and OpenCVDNNEngine propagation
        adas::config::PerceptionConfig cfg_default;
        assert(std::abs(cfg_default.confidence_threshold - 0.25f) < 1e-6f);

        nlohmann::json j = {{"confidence_threshold", 0.42f}};
        adas::config::PerceptionConfig cfg;
        adas::config::from_json(j, cfg);
        assert(std::abs(cfg.confidence_threshold - 0.42f) < 1e-5f);

        nlohmann::json j_out = cfg;
        assert(j_out.contains("confidence_threshold"));
        assert(std::abs(j_out["confidence_threshold"].get<float>() - 0.42f) < 1e-5f);

        adas::yolo::OpenCVDNNEngine engine_test("models/yolov8n.onnx", cfg.confidence_threshold, 0.45f);
        assert(std::abs(engine_test.getConfidenceThreshold() - 0.42f) < 1e-5f);

        // B. RoadObject stop sign with top-edge cropping (h_pixels clipped to 40, w_pixels intact at 80)
        adas::core::DetectedObject cropped_sign;
        cropped_sign.label = "stop sign";
        cropped_sign.bounding_box = cv::Rect2f(280.0f, 0.0f, 80.0f, 40.0f);
        cropped_sign.confidence = 0.85f;
        // With fx=400, fy=400, real_height=0.07:
        // From clipped height alone: 400*0.07/40 = 0.70m; from unclipped width: 400*0.07/80 = 0.35m.
        adas::perception::RoadObject ro(cropped_sign, 0.07, 400.0, 400.0, 320.0, 240.0);
        auto tracked = ro.process();
        assert(std::abs(tracked.position.x - 0.35) < 1e-4);

        // C. Planner stop sign exits frame while approaching (< stop_sign_buffer + 0.8) -> triggers STOPPED
        adas::config::PerceptionConfig stop_cfg;
        stop_cfg.num_poses = 5;
        stop_cfg.path_step_size = 0.1;
        stop_cfg.cruise_velocity = 20.0;
        stop_cfg.enable_stop_signs = true;
        stop_cfg.stop_sign_distance = 2.0;
        stop_cfg.stop_sign_buffer = 0.3;
        stop_cfg.stop_sign_hold_time_s = 0.2;
        stop_cfg.stop_sign_min_velocity = 15.0;

        adas::planning::Planner planner(stop_cfg);
        adas::core::WorldModel wm;
        adas::core::TrackedObject sign;
        sign.label = "stop sign";
        sign.position.x = 0.65; // Approaching, not yet <= 0.35m
        wm.obstacles.push_back(sign);

        auto t_approach = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);
        assert(t_approach.points[0].target_velocity >= 15.0);
        assert(t_approach.points[0].target_velocity < 20.0);

        // Sign leaves top/side edge of frame before position.x reached 0.35m
        wm.obstacles.clear();
        // Frames 1-2: holds deceleration instead of spiking back to 20.0
        auto t_miss1 = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);
        assert(t_miss1.points[0].target_velocity < 20.0);
        auto t_miss2 = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);
        // Frame 3: confirms sign exited FOV -> transitions to STOPPED (0.0 velocity)
        auto t_miss3 = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::STOPPED);
        assert(t_miss3.points[0].target_velocity == 0.0);

        // Hold time elapses -> returns to CRUISING (since sign is already out of frame)
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        auto t_resume = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);
        assert(t_resume.points[0].target_velocity == 20.0);

        std::cout << "[Test] confidence_threshold, stop-sign edge cropping, and exit trigger passed." << std::endl;
    }

    // 20. Test stop_sign_cooldown_s preventing double-stopping at the same stop sign
    {
        adas::config::PerceptionConfig cfg_default;
        assert(std::abs(cfg_default.stop_sign_cooldown_s - 5.0) < 1e-6);

        nlohmann::json j = {{"stop_sign_cooldown_s", 0.25}};
        adas::config::PerceptionConfig cfg;
        adas::config::from_json(j, cfg);
        assert(std::abs(cfg.stop_sign_cooldown_s - 0.25) < 1e-6);

        nlohmann::json j_out = cfg;
        assert(j_out.contains("stop_sign_cooldown_s"));
        assert(std::abs(j_out["stop_sign_cooldown_s"].get<double>() - 0.25) < 1e-6);

        cfg.num_poses = 5;
        cfg.path_step_size = 0.1;
        cfg.cruise_velocity = 20.0;
        cfg.enable_stop_signs = true;
        cfg.stop_sign_distance = 2.0;
        cfg.stop_sign_buffer = 0.3;
        cfg.stop_sign_hold_time_s = 0.1;
        cfg.stop_sign_min_velocity = 15.0;

        adas::planning::Planner planner(cfg);
        adas::core::WorldModel wm;
        adas::core::TrackedObject sign;
        sign.label = "stop sign";
        sign.position.x = 0.32;
        wm.obstacles.push_back(sign);

        // Triggers STOPPED
        auto t_stop = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::STOPPED);
        assert(t_stop.points[0].target_velocity == 0.0);

        // Hold expires -> PROCEEDING
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        auto t_proceed = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::PROCEEDING);
        assert(t_proceed.points[0].target_velocity == 20.0);

        // Simulate 1-frame YOLO flicker dropping the sign -> transitions to CRUISING
        wm.obstacles.clear();
        planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);

        // Re-detect the same stop sign during cooldown -> MUST NOT stop or slow down again
        wm.obstacles.push_back(sign);
        auto t_cooldown = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::CRUISING);
        assert(t_cooldown.points[0].target_velocity == 20.0);

        // Wait past cooldown -> new stop sign triggers STOPPED again
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        auto t_after = planner.plan_trajectory(wm);
        assert(planner.get_stop_sign_state() == adas::planning::StopSignState::STOPPED);
        assert(t_after.points[0].target_velocity == 0.0);

        std::cout << "[Test] stop_sign_cooldown_s double-stop prevention passed." << std::endl;
    }

    // 21. Test Orchestrator::apply_manual_key keyboard manual controls
    {
        double vel = 0.0;
        double steer = 0.0;
        bool brake = false;
        const double max_steer = 0.5235987755982988;

        // Speed increase ('w') & decrease ('s') clamped to [0, 100]
        assert(adas::core::Orchestrator::apply_manual_key('w', vel, steer, brake, max_steer));
        assert(std::abs(vel - 5.0) < 1e-6 && !brake);
        assert(adas::core::Orchestrator::apply_manual_key('W', vel, steer, brake, max_steer));
        assert(std::abs(vel - 10.0) < 1e-6);
        assert(adas::core::Orchestrator::apply_manual_key('s', vel, steer, brake, max_steer));
        assert(std::abs(vel - 5.0) < 1e-6);
        assert(adas::core::Orchestrator::apply_manual_key('s', vel, steer, brake, max_steer));
        assert(adas::core::Orchestrator::apply_manual_key('s', vel, steer, brake, max_steer));
        assert(std::abs(vel - 0.0) < 1e-6);

        // Steering left ('a'), right ('d'), clamping, and center ('c')
        assert(adas::core::Orchestrator::apply_manual_key('a', vel, steer, brake, max_steer));
        assert(steer < 0.0);
        assert(adas::core::Orchestrator::apply_manual_key('d', vel, steer, brake, max_steer));
        assert(std::abs(steer) < 1e-6);
        for (int i = 0; i < 10; ++i) {
            adas::core::Orchestrator::apply_manual_key('d', vel, steer, brake, max_steer);
        }
        assert(std::abs(steer - max_steer) < 1e-6);
        assert(adas::core::Orchestrator::apply_manual_key('c', vel, steer, brake, max_steer));
        assert(std::abs(steer) < 1e-6);

        // Emergency stop (' ' / 'x')
        adas::core::Orchestrator::apply_manual_key('w', vel, steer, brake, max_steer);
        assert(vel > 0.0);
        assert(adas::core::Orchestrator::apply_manual_key(' ', vel, steer, brake, max_steer));
        assert(vel == 0.0 && brake == true);
        assert(adas::core::Orchestrator::apply_manual_key('w', vel, steer, brake, max_steer));
        assert(vel == 5.0 && brake == false);

        std::cout << "[Test] Orchestrator::apply_manual_key manual controls passed." << std::endl;
    }

    // =========================================================================
    // Test 22: Remote Force Stop WebSocket protocol + Orchestrator enforcement
    // =========================================================================
    {
        std::cout << "\n--- Test 22: Remote Force Stop WebSocket & Orchestrator ---" << std::endl;

        adas::streaming::WebSocketStreamer ws;
        int callback_count = 0;
        bool last_cb_state = false;
        ws.set_force_stop_callback([&](bool engaged) {
            ++callback_count;
            last_cb_state = engaged;
        });

        assert(!ws.is_force_stop());

        // Malformed / unrelated JSON must be ignored and leave state unchanged
        ws.handle_incoming_payload("not valid json");
        ws.handle_incoming_payload(R"({"type":"ping","value":true})");
        ws.handle_incoming_payload(R"({"type":"force_stop","force_stop":"yes"})");
        assert(!ws.is_force_stop());
        assert(callback_count == 0);

        // Engage Force Stop JSON
        ws.handle_incoming_payload(
            R"({"type":"force_stop","force_stop":true,"timestamp_us":1733110767123456})");
        assert(ws.is_force_stop());
        assert(callback_count == 1);
        assert(last_cb_state == true);

        // Release Force Stop JSON
        ws.handle_incoming_payload(
            R"({"type":"force_stop","force_stop":false,"timestamp_us":1733110768123456})");
        assert(!ws.is_force_stop());
        assert(callback_count == 2);
        assert(last_cb_state == false);

        // Verify Orchestrator wiring via its WebSocketStreamer
        adas::config::PerceptionConfig orch_cfg;
        orch_cfg.enable_webserver = false;
        adas::core::Orchestrator orch(orch_cfg);
        assert(!orch.is_force_stop_active());
        assert(orch.get_streamer() != nullptr);

        adas::core::WorldModel wm;
        wm.trajectory.is_emergency_stop = false;
        adas::core::VehicleControlCommand cmd;
        cmd.target_velocity = 42.0;
        cmd.target_steering_angle = 0.25;
        cmd.target_acceleration = 1.5;
        cmd.emergency_brake = false;

        // When inactive, enforce_force_stop preserves computed control command
        orch.enforce_force_stop(wm, cmd);
        assert(std::abs(cmd.target_velocity - 42.0) < 1e-6);
        assert(std::abs(cmd.target_steering_angle - 0.25) < 1e-6);
        assert(!cmd.emergency_brake);
        assert(!wm.trajectory.is_emergency_stop);

        // Engage through incoming WebSocket payload -> immediately active on Orchestrator
        orch.get_streamer()->handle_incoming_payload(
            R"({"type":"force_stop","force_stop":true,"timestamp_us":1733110769000000})");
        assert(orch.is_force_stop_active());

        wm.control_command = cmd;
        orch.enforce_force_stop(wm, cmd);
        assert(std::abs(cmd.target_velocity) < 1e-9);
        assert(std::abs(cmd.target_steering_angle) < 1e-9);
        assert(std::abs(cmd.target_acceleration) < 1e-9);
        assert(cmd.emergency_brake == true);
        assert(wm.trajectory.is_emergency_stop == true);
        assert(wm.control_command.has_value());
        assert(wm.control_command->emergency_brake == true);
        assert(std::abs(wm.control_command->target_velocity) < 1e-9);

        // Release through incoming WebSocket payload -> restores normal operation
        orch.get_streamer()->handle_incoming_payload(
            R"({"type":"force_stop","force_stop":false,"timestamp_us":1733110770000000})");
        assert(!orch.is_force_stop_active());

        adas::core::WorldModel wm2;
        adas::core::VehicleControlCommand cmd2;
        cmd2.target_velocity = 30.0;
        cmd2.target_steering_angle = -0.1;
        cmd2.emergency_brake = false;
        orch.enforce_force_stop(wm2, cmd2);
        assert(std::abs(cmd2.target_velocity - 30.0) < 1e-6);
        assert(!cmd2.emergency_brake);
        assert(!wm2.trajectory.is_emergency_stop);

        std::cout << "[Test] Remote Force Stop WebSocket & Orchestrator passed." << std::endl;
    }

    // =========================================================================
    // Test 23: Dashed vs Solid boundary detection & PerceptionEngine population
    // =========================================================================
    {
        std::cout << "\n--- Test 23: Dashed vs Solid Lane Boundary Detection ---" << std::endl;

        adas::config::PerceptionConfig cfg;
        cfg.white_pixel_threshold = 200;
        cfg.ransac_iterations = 80;
        cfg.ransac_inlier_threshold = 15.0f;
        cfg.min_inlier_count = 150;
        cfg.ransac_downscale = 1.0;
        cfg.default_lane_width_m = 0.20;
        cfg.dashed_min_gap_px = 12;
        cfg.dashed_max_duty_cycle = 0.85;

        // Left boundary (x = 200): DASHED (35 px dash, 30 px gap)
        // Right boundary (x = 440): SOLID (continuous y = 80..440)
        cv::Mat bev = cv::Mat::zeros(480, 640, CV_8UC3);
        for (int y = 80; y < 440; y += 65) {
            int y_end = std::min(y + 35, 440);
            cv::line(bev, cv::Point(200, y), cv::Point(200, y_end),
                     cv::Scalar(255, 255, 255), 6);
        }
        cv::line(bev, cv::Point(440, 80), cv::Point(440, 440),
                 cv::Scalar(255, 255, 255), 6);

        auto boundaries = adas::perception::detect_lanes(bev, cfg);
        assert(boundaries.size() == 2);
        const auto& left_b = (boundaries[0].evaluate(300.0) < boundaries[1].evaluate(300.0))
                                 ? boundaries[0]
                                 : boundaries[1];
        const auto& right_b = (boundaries[0].evaluate(300.0) < boundaries[1].evaluate(300.0))
                                  ? boundaries[1]
                                  : boundaries[0];
        assert(left_b.is_dashed == true);
        assert(right_b.is_dashed == false);

        nlohmann::json b_json;
        adas::core::to_json(b_json, left_b);
        assert(b_json.contains("is_dashed") && b_json["is_dashed"] == true);

        adas::perception::PerceptionEngine engine(cfg);
        engine.set_ipm(cv::Mat::eye(3, 3, CV_32F));
        auto lane_opt = engine.process_lanes(bev);
        assert(lane_opt.has_value());
        assert(lane_opt->can_change_left == true);
        assert(lane_opt->can_change_right == false);

        // Single-boundary view where ONLY the dashed left line is visible
        cv::Mat bev_single_dashed = cv::Mat::zeros(480, 640, CV_8UC3);
        for (int y = 80; y < 440; y += 65) {
            int y_end = std::min(y + 35, 440);
            cv::line(bev_single_dashed, cv::Point(200, y), cv::Point(200, y_end),
                     cv::Scalar(255, 255, 255), 6);
        }
        engine.reset_lane_tracker();
        auto single_lane = engine.process_lanes(bev_single_dashed);
        assert(single_lane.has_value());
        assert(single_lane->can_change_left == true);
        assert(single_lane->can_change_right == false);

        std::cout << "[Test] Dashed vs Solid lane boundary detection passed." << std::endl;
    }

    // =========================================================================
    // Test 24: WebSocket lane_change protocol, Orchestrator gating & reset
    // =========================================================================
    {
        std::cout << "\n--- Test 24: WebSocket Lane Change & Orchestrator Gating ---" << std::endl;

        adas::streaming::WebSocketStreamer ws;
        int lc_count = 0;
        adas::core::LaneChangeDirection last_dir =
            adas::core::LaneChangeDirection::NONE;
        ws.set_lane_change_callback([&](adas::core::LaneChangeDirection dir) {
            ++lc_count;
            last_dir = dir;
        });

        ws.handle_incoming_payload(R"({"type":"lane_change","direction":"forward"})");
        ws.handle_incoming_payload(R"({"type":"lane_change","direction":123})");
        assert(lc_count == 0);

        ws.handle_incoming_payload(
            R"({"type":"lane_change","direction":"left","timestamp_us":1733527698123456})");
        assert(lc_count == 1);
        assert(last_dir == adas::core::LaneChangeDirection::LEFT);

        ws.handle_incoming_payload(
            R"({"type":"lane_change","direction":"right","timestamp_us":1733527698123456})");
        assert(lc_count == 2);
        assert(last_dir == adas::core::LaneChangeDirection::RIGHT);

        // Orchestrator gating + post-switch lane tracker reset
        adas::config::PerceptionConfig orch_cfg;
        orch_cfg.enable_webserver = false;
        orch_cfg.model_path = "";
        orch_cfg.white_pixel_threshold = 200;
        orch_cfg.ransac_iterations = 80;
        orch_cfg.ransac_inlier_threshold = 15.0f;
        orch_cfg.min_inlier_count = 150;
        orch_cfg.default_lane_width_m = 0.27;
        orch_cfg.num_poses = 10;
        orch_cfg.path_step_size = 0.1;
        orch_cfg.cruise_velocity = 20.0;
        orch_cfg.lane_change_duration_s = 0.20;
        orch_cfg.lane_change_distance_m = 0.80;

        adas::core::Orchestrator orch(orch_cfg);
        orch.get_perception_engine().set_ipm(cv::Mat::eye(3, 3, CV_32F));

        cv::Mat bev = cv::Mat::zeros(480, 640, CV_8UC3);
        for (int y = 80; y < 440; y += 65) {
            cv::line(bev, cv::Point(180, y),
                     cv::Point(180, std::min(y + 35, 440)),
                     cv::Scalar(255, 255, 255), 6);
        }
        cv::line(bev, cv::Point(500, 80), cv::Point(500, 440),
                 cv::Scalar(255, 255, 255), 6);

        adas::core::WorldModel wm = orch.get_perception_engine().process_frame(bev);
        assert(wm.current_lane.lane_id > 0);
        assert(wm.current_lane.can_change_left == true);
        assert(wm.current_lane.can_change_right == false);
        assert(orch.get_perception_engine().get_last_valid_lane().has_value());

        // Right switch is SOLID -> must be ignored
        orch.get_streamer()->handle_incoming_payload(
            R"({"type":"lane_change","direction":"right","timestamp_us":1733527698123456})");
        orch.plan_with_lane_change(wm);
        assert(!orch.get_planner().is_lane_changing());

        // Left switch is DASHED -> accepted and executes left shift
        orch.get_streamer()->handle_incoming_payload(
            R"({"type":"lane_change","direction":"left","timestamp_us":1733527698123456})");
        auto lc_traj = orch.plan_with_lane_change(wm);
        assert(orch.get_planner().is_lane_changing());
        assert(orch.get_planner().get_lane_change_state() ==
               adas::planning::LaneChangeState::CHANGING_LEFT);
        assert(lc_traj.points.size() == 10);
        assert(lc_traj.points.back().y < -0.20); // Shifted left by lane width

        // Wait until switch completes -> planner returns IDLE and resets lane tracker
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        orch.plan_with_lane_change(wm);
        assert(!orch.get_planner().is_lane_changing());
        assert(!orch.get_perception_engine().get_last_valid_lane().has_value());

        std::cout << "[Test] WebSocket Lane Change & Orchestrator Gating passed." << std::endl;
    }

    // =========================================================================
    // Test 25: Planner right lane change S-curve kinematics & counter-steer
    // =========================================================================
    {
        std::cout << "\n--- Test 25: Planner Right Lane Change S-Curve Kinematics ---" << std::endl;

        adas::config::PerceptionConfig cfg;
        cfg.num_poses = 10;
        cfg.path_step_size = 0.1;
        cfg.cruise_velocity = 20.0;
        cfg.stanley_k = 2.0;
        cfg.lane_change_duration_s = 0.60;
        cfg.lane_change_distance_m = 0.80;

        adas::planning::Planner planner(cfg);
        adas::controller::StanleyController controller(cfg);

        adas::core::WorldModel wm;
        wm.current_lane.lane_id = 1;
        wm.current_lane.lane_width = 0.30;
        wm.current_lane.can_change_right = true;
        wm.current_lane.centerline = {.c0 = 320.0, .c1 = 0.0, .c2 = 0.0};

        assert(planner.request_lane_change(adas::core::LaneChangeDirection::RIGHT, 0.30));
        // Second request while already switching must be rejected
        assert(!planner.request_lane_change(adas::core::LaneChangeDirection::LEFT, 0.30));

        // Phase 1 (start): steers aggressively RIGHT (+delta) near max_steering_angle
        auto t1 = planner.plan_trajectory(wm);
        assert(std::abs(t1.points.front().x) < 1e-6);
        assert(std::abs(t1.points.front().y) < 1e-6);
        assert(t1.points.back().y >= 0.25);
        auto cmd1 = controller.compute_control_command(t1, wm.ego_state);
        assert(cmd1.target_steering_angle > 0.45);

        // Sustained dive (~50% elapsed still diving right)
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        auto t_mid = planner.plan_trajectory(wm);
        assert(planner.is_lane_changing());
        auto cmd_mid = controller.compute_control_command(t_mid, wm.ego_state);
        assert(cmd_mid.target_steering_angle > 0.20);

        // Phase 2 (~85% elapsed): counter-steers LEFT (-delta) to straighten late into target lane
        std::this_thread::sleep_for(std::chrono::milliseconds(210));
        auto t2 = planner.plan_trajectory(wm);
        assert(planner.is_lane_changing());
        auto cmd2 = controller.compute_control_command(t2, wm.ego_state);
        assert(cmd2.target_steering_angle < -0.25);

        // Completion (> 0.60s)
        std::this_thread::sleep_for(std::chrono::milliseconds(140));
        auto t3 = planner.plan_trajectory(wm);
        assert(!planner.is_lane_changing());
        assert(planner.get_lane_change_state() == adas::planning::LaneChangeState::IDLE);
        assert(std::abs(t3.points.back().y) < 1e-6); // Back on centerline

        std::cout << "[Test] Planner Right Lane Change S-Curve Kinematics passed." << std::endl;
    }

    std::cout << "[Test] ALL STANLEY CONTROLLER TESTS PASSED SUCCESSFULLY!" << std::endl;
    return 0;
}
