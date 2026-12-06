#include "core/orchestrator.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include "config/config.hpp"
#include "streaming/websocket_streamer.hpp"

bool adas::core::Orchestrator::start_webserver() {
    if (streamer && streamer->is_running()) {
        return true;
    }
    if (!streamer) {
        return false;
    }
    if (!streamer->start()) {
        std::cerr << "[adas::core::Orchestrator] Warning: Failed to start "
                     "webserver on "
                  << config.webserver_host << ":" << config.webserver_port
                  << std::endl;
        return false;
    }
    std::cout
        << "[adas::core::Orchestrator] Webserver streaming running on ws://"
        << config.webserver_host << ":" << config.webserver_port << std::endl;
    return true;
}

void adas::core::Orchestrator::stop_webserver() {
    if (streamer && streamer->is_running()) {
        streamer->stop();
    }
}

bool adas::core::Orchestrator::is_webserver_running() const {
    return streamer && streamer->is_running();
}

void adas::core::Orchestrator::broadcast_world_model(
    const adas::core::WorldModel& world_model) {
    if (streamer && streamer->is_running()) {
        streamer->publish(world_model);
    }
}

adas::core::VehicleControlCommand adas::core::Orchestrator::make_stop_command() {
    adas::core::VehicleControlCommand stop_cmd;
    stop_cmd.timestamp_us = adas::core::get_current_timestamp_us();
    stop_cmd.target_steering_angle = 0.0;
    stop_cmd.target_velocity = 0.0;
    stop_cmd.target_acceleration = 0.0;
    stop_cmd.emergency_brake = true;
    return stop_cmd;
}

bool adas::core::Orchestrator::send_control_command(
    const adas::core::VehicleControlCommand& cmd) {
    std::lock_guard<std::mutex> lock(mcu_mutex_);
#ifdef ADAS_ENABLE_MCU_LINK
    return mcu_link.send(cmd);
#else
    return true;
#endif
}

adas::core::VehicleControlCommand adas::core::Orchestrator::stop_vehicle() {
    adas::core::VehicleControlCommand stop_cmd = make_stop_command();
    bool result = send_control_command(stop_cmd);
    return stop_cmd;
}

bool adas::core::Orchestrator::is_force_stop_active() const {
    return remote_force_stop_.load();
}

void adas::core::Orchestrator::on_force_stop(bool engaged) {
    remote_force_stop_.store(engaged);
    if (engaged) {
        pending_lane_change_.store(adas::core::LaneChangeDirection::NONE);
        std::cout << "[Orchestrator] Remote Force Stop ENGAGED - commanding MCU stop immediately." << std::endl;
        stop_vehicle();
    } else {
        std::cout << "[Orchestrator] Remote Force Stop RELEASED." << std::endl;
    }
}

void adas::core::Orchestrator::enforce_force_stop(
    adas::core::WorldModel& world_model,
    adas::core::VehicleControlCommand& control_cmd) const {
    if (!is_force_stop_active()) {
        return;
    }
    control_cmd = make_stop_command();
    world_model.trajectory.is_emergency_stop = true;
    world_model.control_command = control_cmd;
}

void adas::core::Orchestrator::on_lane_change_request(
    adas::core::LaneChangeDirection dir) {
    if (dir == adas::core::LaneChangeDirection::NONE) {
        return;
    }
    pending_lane_change_.store(dir);
}

bool adas::core::Orchestrator::process_pending_lane_change(
    const adas::core::WorldModel& world_model) {
    const auto dir =
        pending_lane_change_.exchange(adas::core::LaneChangeDirection::NONE);
    if (dir == adas::core::LaneChangeDirection::NONE) {
        return false;
    }
    const char* dir_str =
        (dir == adas::core::LaneChangeDirection::LEFT) ? "left" : "right";

    if (is_force_stop_active() || state == STOPPED) {
        std::cout << "[Orchestrator] Ignoring lane change (" << dir_str
                  << "): vehicle is stopped." << std::endl;
        return false;
    }
    if (world_model.current_lane.lane_id <= 0) {
        std::cout << "[Orchestrator] Ignoring lane change (" << dir_str
                  << "): no valid lane detected." << std::endl;
        return false;
    }
    const bool can_switch =
        (dir == adas::core::LaneChangeDirection::LEFT)
            ? world_model.current_lane.can_change_left
            : world_model.current_lane.can_change_right;
    if (!can_switch) {
        std::cout << "[Orchestrator] Ignoring lane change (" << dir_str
                  << "): boundary is solid / not dashed." << std::endl;
        return false;
    }
    if (!planner.request_lane_change(dir, world_model.current_lane.lane_width)) {
        std::cout << "[Orchestrator] Ignoring lane change (" << dir_str
                  << "): maneuver already in progress or vehicle paused at stop sign."
                  << std::endl;
        return false;
    }

    std::cout << "[Orchestrator] Initiating lane change (" << dir_str
              << "), width=" << world_model.current_lane.lane_width << "m"
              << std::endl;
    return true;
}

adas::core::Trajectory adas::core::Orchestrator::plan_with_lane_change(
    const adas::core::WorldModel& world_model) {
    if (is_force_stop_active()) {
        pending_lane_change_.store(adas::core::LaneChangeDirection::NONE);
        planner.cancel_lane_change();
    } else {
        process_pending_lane_change(world_model);
    }

    const bool was_changing = planner.is_lane_changing();
    adas::core::Trajectory traj = planner.plan_trajectory(world_model);
    if (was_changing && !planner.is_lane_changing()) {
        perception_engine.reset_lane_tracker();
        std::cout
            << "[Orchestrator] Lane change completed - reset lane tracker to re-stabilize lane detection."
            << std::endl;
    }
    return traj;
}

bool adas::core::Orchestrator::apply_manual_key(int key, double& velocity,
                                                double& steering_angle,
                                                bool& emergency_brake,
                                                double max_steering_angle) {
    if (key < 0) {
        return false;
    }
    const int ch = key & 0xFF;
    constexpr double SPEED_STEP = 5.0;
    constexpr double STEER_STEP_RAD = 5.0 * 3.14159265358979323846 / 180.0;
    const double max_steer =
        (max_steering_angle > 0.0) ? max_steering_angle : 0.5235987755982988;

    switch (ch) {
        case 'w':
        case 'W':
            velocity = std::clamp(velocity + SPEED_STEP, 0.0, 100.0);
            emergency_brake = false;
            return true;
        case 's':
        case 'S':
            velocity = std::clamp(velocity - SPEED_STEP, 0.0, 100.0);
            emergency_brake = false;
            return true;
        case 'a':
        case 'A':
            steering_angle =
                std::clamp(steering_angle - STEER_STEP_RAD, -max_steer, max_steer);
            return true;
        case 'd':
        case 'D':
            steering_angle =
                std::clamp(steering_angle + STEER_STEP_RAD, -max_steer, max_steer);
            return true;
        case 'c':
        case 'C':
            steering_angle = 0.0;
            return true;
        case ' ':
        case 'x':
        case 'X':
            velocity = 0.0;
            emergency_brake = true;
            return true;
        default:
            return false;
    }
}

int adas::core::Orchestrator::run(bool manual_mode) {
    //Spin up webserver
    if (enable_webserver && !is_webserver_running()) {
        start_webserver();
    }

    std::cout << "[Orchestrator] Starting live demo on webcam ID: " << webcam_id
              << std::endl;
    cv::VideoCapture cap(webcam_id);
    if (!cap.isOpened()) {
        std::cerr << "[Orchestrator] Error: Could not open webcam with ID "
                  << webcam_id << std::endl;
        return -1;
    }

    const std::string window_name ="ADAS Perception Engine Live Demo";
    cv::namedWindow(window_name, cv::WINDOW_AUTOSIZE);

    cv::Mat raw_frame;
    cv::Mat paused_frame;
    cv::Mat inv_ipm = perception_engine.get_ipm().inv();

    double manual_velocity = 0.0;
    double manual_steering = 0.0;
    bool manual_brake = false;

    if (manual_mode) {
        std::cout
            << "[Orchestrator] Manual mode running. Controls: W/S=Speed (+/-5), A/D=Steer (+/-5 deg), C=Center, Space/X=Stop, R=Pause/Resume, Q/ESC=Exit."
            << std::endl;
    } else {
        std::cout << "[Orchestrator] Live demo running. Press 'r' to pause/resume, or 'q' or 'ESC' to exit."
                  << std::endl;
    }

    //Keep track of the effective rate/frequency.
    auto last_time = std::chrono::steady_clock::now();
    int num_iterations = 0;
    
    while (true) {
        if (state == STOPPED) {
            stop_vehicle();
            if (cap.isOpened()) {
                cap.grab();
            }
            if (!paused_frame.empty()) {
                cv::imshow(window_name, paused_frame);
            }

            // Wait briefly for user to resume or exit without stalling stale frames
            int key = cv::waitKey(30);
            int ch = (key >= 0) ? (key & 0xFF) : -1;
            if (ch == 'r' || ch == 'R') {
                std::cout << "[Orchestrator] Entering CRUISE state" << std::endl;
                state = CRUISE;
                last_time = std::chrono::steady_clock::now();
                num_iterations = 0;
            } else if (ch == 27 || ch == 'q' || ch == 'Q') {
                stop_vehicle();
                std::cout << "[adas::core::Orchestrator] Live demo stopped by user."
                          << std::endl;
                break;
            }
            continue;
        }

        cap >> raw_frame;
        if (raw_frame.empty()) {
            std::cerr << "[Orchestrator] Warning: Captured empty frame."
                      << std::endl;
            break;
        }

        // Standardize input frame to 640x480 matching the homography IPM model
        cv::Mat frame;
        if (raw_frame.cols != 640 || raw_frame.rows != 480) {
            cv::resize(raw_frame, frame, cv::Size(640, 480));
        } else {
            frame = raw_frame;
        }

        // Process frame through adas::core::Orchestrator
        adas::core::WorldModel world_model =
            perception_engine.process_frame(frame);

        // Plan trajectory through Planner (including lane-change state machine)
        world_model.trajectory = plan_with_lane_change(world_model);

        // Compute vehicle control command (either keyboard manual or Stanley controller)
        adas::core::VehicleControlCommand control_cmd;
        if (manual_mode) {
            if (is_force_stop_active()) {
                manual_velocity = 0.0;
                manual_brake = true;
            }
            control_cmd.timestamp_us = adas::core::get_current_timestamp_us();
            control_cmd.target_steering_angle = manual_steering;
            control_cmd.target_velocity = manual_velocity;
            control_cmd.target_acceleration = 0.0;
            control_cmd.emergency_brake = manual_brake;
        } else {
            control_cmd = controller.compute_control_command(
                world_model.trajectory, world_model.ego_state);
        }
        world_model.control_command = control_cmd;
        enforce_force_stop(world_model, control_cmd);

        //TODO: Move blocking webserver broadcast out of control loop
        // Serialize and broadcast worldmodel (with embedded control command) over network through webserver
        if (is_webserver_running()) {
            broadcast_world_model(world_model);
        }

// Transmit to MCU via SPI
        bool result = send_control_command(control_cmd);
        (void)result;
//TODO: Handle SPI result failure if needed

        if (enable_main_frequency_prints) {
            num_iterations++;

            auto current_time = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(current_time - last_time).count();
            if (dt >= 1.0) {
                std::cout << "[Orchestrator] Frequency: " << (static_cast<double>(num_iterations) / dt) << " Hz" << std::endl;
                last_time = current_time;
                num_iterations = 0;
            }
        }

        // Prepare visualization canvas
        cv::Mat display_frame = frame.clone();

        // Project BEV polynomial boundaries back to camera view
        auto project_boundary_to_cam =
            [&](const adas::core::PolynomialLaneBoundary& boundary) {
                std::vector<cv::Point2f> pts_bev;
                for (int y = 140; y <= 420; y += 4) {
                    double x = boundary.evaluate(y);
                    if (x >= 0.0 && x < 640.0) {
                        pts_bev.emplace_back(static_cast<float>(x),
                                             static_cast<float>(y));
                    }
                }
                std::vector<cv::Point> pts_cam_int;
                if (pts_bev.size() >= 2) {
                    std::vector<cv::Point2f> pts_cam;
                    cv::perspectiveTransform(pts_bev, pts_cam, inv_ipm);
                    for (const auto& pt : pts_cam) {
                        if (pt.x >= -50.0f &&
                            pt.x <= display_frame.cols + 50.0f &&
                            pt.y >= 0.0f && pt.y < display_frame.rows) {
                            pts_cam_int.emplace_back(
                                static_cast<int>(std::round(pt.x)),
                                static_cast<int>(std::round(pt.y)));
                        }
                    }
                }
                return pts_cam_int;
            };

        bool has_valid_lane =
            (world_model.current_lane.lane_id > 0) ||
            (world_model.current_lane.left_boundary.c0 != 0.0 ||
             world_model.current_lane.right_boundary.c0 != 0.0);

        if (has_valid_lane) {
            auto left_pts =
                project_boundary_to_cam(world_model.current_lane.left_boundary);
            auto right_pts = project_boundary_to_cam(
                world_model.current_lane.right_boundary);
            auto center_pts =
                project_boundary_to_cam(world_model.current_lane.centerline);

            // Shaded corridor overlay between left and right boundaries
            if (left_pts.size() >= 2 && right_pts.size() >= 2) {
                std::vector<cv::Point> corridor;
                corridor.insert(corridor.end(), left_pts.begin(),
                                left_pts.end());
                corridor.insert(corridor.end(), right_pts.rbegin(),
                                right_pts.rend());

                cv::Mat overlay = display_frame.clone();
                std::vector<std::vector<cv::Point>> polys = {corridor};
                cv::fillPoly(
                    overlay, polys,
                    cv::Scalar(0, 200, 100));  // semi-transparent cyan/green
                cv::addWeighted(overlay, 0.3, display_frame, 0.7, 0,
                                display_frame);
            }

            // Draw left boundary in bright yellow
            if (left_pts.size() >= 2) {
                const cv::Point* pts = left_pts.data();
                int npts = static_cast<int>(left_pts.size());
                cv::polylines(display_frame, &pts, &npts, 1, false,
                              cv::Scalar(0, 215, 255), 3, cv::LINE_AA);
            }

            // Draw right boundary in bright cyan
            if (right_pts.size() >= 2) {
                const cv::Point* pts = right_pts.data();
                int npts = static_cast<int>(right_pts.size());
                cv::polylines(display_frame, &pts, &npts, 1, false,
                              cv::Scalar(255, 200, 0), 3, cv::LINE_AA);
            }

            // Draw centerline in green
            if (center_pts.size() >= 2) {
                const cv::Point* pts = center_pts.data();
                int npts = static_cast<int>(center_pts.size());
                cv::polylines(display_frame, &pts, &npts, 1, false,
                              cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
            }
        }

        // Draw returned obstacles
        for (const auto& obj : world_model.obstacles) {
            cv::Rect bbox_int(static_cast<int>(obj.bounding_box.x),
                              static_cast<int>(obj.bounding_box.y),
                              static_cast<int>(obj.bounding_box.width),
                              static_cast<int>(obj.bounding_box.height));

            if (bbox_int.width > 0 && bbox_int.height > 0) {
                cv::rectangle(display_frame, bbox_int, cv::Scalar(0, 255, 0),
                              2);

                std::string line1 =
                    cv::format("%s %.2f | Fwd: %.2fm", obj.label.c_str(),
                               obj.confidence, obj.position.x);
                std::string line2 =
                    cv::format("Ground: [X=%.2f, Y=%.2f, Z=%.2f]m",
                               obj.position.x, obj.position.y, obj.position.z);

                int font = cv::FONT_HERSHEY_SIMPLEX;
                double scale = 0.45;
                int thick = 1;
                int b1 = 0, b2 = 0;
                cv::Size s1 = cv::getTextSize(line1, font, scale, thick, &b1);
                cv::Size s2 = cv::getTextSize(line2, font, scale, thick, &b2);
                int banner_w = std::max(s1.width, s2.width) + 8;
                int banner_h = s1.height + s2.height + 8;

                int banner_x = std::clamp(
                    bbox_int.x, 0, std::max(0, display_frame.cols - banner_w));
                int banner_y = std::max(banner_h + 2, bbox_int.y);

                cv::rectangle(display_frame,
                              cv::Point(banner_x, banner_y - banner_h),
                              cv::Point(banner_x + banner_w, banner_y),
                              cv::Scalar(25, 25, 25), cv::FILLED);

                cv::putText(display_frame, line1,
                            cv::Point(banner_x + 4, banner_y - s2.height - 4),
                            font, scale, cv::Scalar(0, 255, 0), thick);

                cv::putText(display_frame, line2,
                            cv::Point(banner_x + 4, banner_y - 2), font, scale,
                            cv::Scalar(0, 255, 255), thick);
            }
        }

        // Top HUD bar
        cv::rectangle(display_frame, cv::Point(0, 0),
                      cv::Point(display_frame.cols, 28), cv::Scalar(25, 25, 25),
                      cv::FILLED);
        std::string hud_lane =
            has_valid_lane
                ? cv::format("Lane: Tracked (W=%.2fm L:%s R:%s)",
                             world_model.current_lane.lane_width,
                             world_model.current_lane.can_change_left ? "DASH"
                                                                      : "SOLID",
                             world_model.current_lane.can_change_right
                                 ? "DASH"
                                 : "SOLID")
                : "Lane: None";
        std::string ws_hud = "";
        if (is_webserver_running()) {
            ws_hud =
                cv::format(" | WS: Port %u (%zu clients)", streamer->get_port(),
                           streamer->get_active_client_count());
        }
        std::string hud_info = cv::format(
            "%sSeq: %u | %s | Obstacles: %zu%s | %s",
            manual_mode ? "[MANUAL] " : "", world_model.frame_seq,
            hud_lane.c_str(), world_model.obstacles.size(), ws_hud.c_str(),
            manual_mode ? "W/S:Spd A/D:Steer Space:Stop" : "'q'/ESC to exit");
        cv::putText(display_frame, hud_info, cv::Point(10, 20),
                    cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 255, 255), 1,
                    cv::LINE_AA);

        // Bottom HUD bar (Manual or Stanley Controller)
        cv::rectangle(display_frame, cv::Point(0, display_frame.rows - 28),
                      cv::Point(display_frame.cols, display_frame.rows),
                      cv::Scalar(25, 25, 25), cv::FILLED);
        std::string hud_ctrl =
            manual_mode
                ? cv::format(
                      "Manual: Steer=%.2f deg (%.3f rad) | Effort=%.1f | Brake=%s",
                      control_cmd.target_steering_angle * 180.0 /
                          3.14159265358979323846,
                      control_cmd.target_steering_angle,
                      control_cmd.target_velocity,
                      control_cmd.emergency_brake ? "YES" : "NO")
                : cv::format(
                      "Stanley: Steer=%.2f deg (%.3f rad) | Target V=%.2f m/s | Brake=%s",
                      control_cmd.target_steering_angle * 180.0 /
                          3.14159265358979323846,
                      control_cmd.target_steering_angle,
                      control_cmd.target_velocity,
                      control_cmd.emergency_brake ? "YES" : "NO");
        cv::putText(display_frame, hud_ctrl,
                    cv::Point(10, display_frame.rows - 8),
                    cv::FONT_HERSHEY_SIMPLEX, 0.50,
                    is_force_stop_active() ? cv::Scalar(80, 80, 255)
                                           : cv::Scalar(0, 255, 100),
                    1, cv::LINE_AA);

        if (is_force_stop_active()) {
            cv::rectangle(display_frame, cv::Point(0, 28),
                          cv::Point(display_frame.cols, 58),
                          cv::Scalar(0, 0, 200), cv::FILLED);
            cv::putText(display_frame,
                        "REMOTE FORCE STOP (E-STOP) ENGAGED - MCU COMMANDED TO 0",
                        cv::Point(10, 48), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        } else if (planner.is_lane_changing()) {
            const bool is_left_lc =
                planner.get_lane_change_state() ==
                adas::planning::LaneChangeState::CHANGING_LEFT;
            cv::rectangle(display_frame, cv::Point(0, 28),
                          cv::Point(display_frame.cols, 58),
                          cv::Scalar(180, 100, 0), cv::FILLED);
            cv::putText(
                display_frame,
                is_left_lc ? "LANE CHANGE IN PROGRESS -> LEFT"
                           : "LANE CHANGE IN PROGRESS -> RIGHT",
                cv::Point(10, 48), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        }

        cv::imshow(window_name, display_frame);

        int key = cv::waitKey(1);
        int ch = (key >= 0) ? (key & 0xFF) : -1;

        if (ch == 'r' || ch == 'R') {
            auto key_press_time = std::chrono::steady_clock::now();
            state = STOPPED;
            if (manual_mode) {
                manual_velocity = 0.0;
                manual_brake = true;
            }
            auto stop_cmd = stop_vehicle();
            auto stop_cmd_time = std::chrono::steady_clock::now();
            double stop_latency_ms =
                std::chrono::duration<double, std::milli>(stop_cmd_time -
                                                          key_press_time)
                    .count();
            std::cout
                << "[Orchestrator] Stopping. Entering STOP state (MCU stop latency: "
                << stop_latency_ms << " ms)" << std::endl;

            if (is_webserver_running()) {
                world_model.control_command = stop_cmd;
                broadcast_world_model(world_model);
            }
            paused_frame = display_frame.clone();
            cv::rectangle(paused_frame, cv::Point(0, 28),
                          cv::Point(paused_frame.cols, 58),
                          cv::Scalar(0, 0, 180), cv::FILLED);
            cv::putText(paused_frame,
                        "PAUSED (STOPPED) - Press 'r' to resume, 'q'/ESC to exit",
                        cv::Point(10, 48), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            cv::imshow(window_name, paused_frame);
            continue;
        }

        if (ch == 27 || ch == 'q' || ch == 'Q') {
            auto key_press_time = std::chrono::steady_clock::now();
            stop_vehicle();
            auto stop_cmd_time = std::chrono::steady_clock::now();
            double stop_latency_ms =
                std::chrono::duration<double, std::milli>(stop_cmd_time -
                                                          key_press_time)
                    .count();
            std::cout
                << "[adas::core::Orchestrator] Live demo stopped by user. (MCU stop latency: "
                << stop_latency_ms << " ms)" << std::endl;
            break;
        }

        if (manual_mode && ch >= 0) {
            apply_manual_key(ch, manual_velocity, manual_steering, manual_brake,
                             config.max_steering_angle);
        }
    }

    if (is_webserver_running()) {
        stop_webserver();
    }

    cap.release();
    cv::destroyWindow(window_name);
    return true;
}