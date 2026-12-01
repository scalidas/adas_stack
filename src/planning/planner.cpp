#include "planning/planner.hpp"
#include <algorithm>
#include <cmath>
#include "core/core_types.hpp"

namespace adas::planning {

Planner::Planner(const adas::config::PerceptionConfig& config)
    : num_poses(config.num_poses),
      path_step_size(config.path_step_size),
      cruise_velocity(config.cruise_velocity),
      lookahead_distance(config.lookahead_distance),
      enable_stop_signs(config.enable_stop_signs),
      stop_sign_distance(config.stop_sign_distance),
      stop_sign_buffer(config.stop_sign_buffer),
      stop_sign_hold_time_s(config.stop_sign_hold_time_s),
      stop_sign_min_velocity(config.stop_sign_min_velocity),
      stop_sign_cooldown_s(config.stop_sign_cooldown_s) {}

adas::core::Trajectory Planner::plan_trajectory(
    const adas::core::WorldModel& world_model) {

    adas::core::PolynomialLaneBoundary center_line =
        world_model.current_lane.centerline;

    adas::core::Trajectory trajectory;
    trajectory.timestamp_us = adas::core::get_current_timestamp_us();

    // Find the nearest stop sign
    std::optional<double> nearest_stop_sign_dist;
    if (enable_stop_signs) {
        for (const auto& obj : world_model.obstacles) {
            if (obj.label == "stop sign" && obj.position.x > 0.0) {
                if (!nearest_stop_sign_dist.has_value() ||
                    obj.position.x < nearest_stop_sign_dist.value()) {
                    nearest_stop_sign_dist = obj.position.x;
                }
            }
        }
    }

    // Handle stop sign based on state
    double effective_sign_dist = -1.0;

    if (enable_stop_signs) {
        auto now = std::chrono::steady_clock::now();

        switch (stop_state_) {
            case StopSignState::CRUISING:
                if (has_stopped_for_sign_) {
                    double cooldown_elapsed_s =
                        std::chrono::duration<double>(now - stop_cooldown_start_)
                            .count();
                    if (cooldown_elapsed_s < stop_sign_cooldown_s) {
                        approaching_stop_sign_ = false;
                        missed_stop_sign_frames_ = 0;
                        break;
                    }
                    has_stopped_for_sign_ = false;
                }
                if (nearest_stop_sign_dist.has_value()) {
                    double sign_dist = nearest_stop_sign_dist.value();
                    double dist_to_stop = sign_dist - stop_sign_buffer;
                    missed_stop_sign_frames_ = 0;
                    if (sign_dist <= stop_sign_distance) {
                        if (dist_to_stop <= 0.05) {
                            // Reached the stopping distance - stop the car
                            stop_state_ = StopSignState::STOPPED;
                            stop_start_time_ = now;
                            approaching_stop_sign_ = false;
                        } else {
                            effective_sign_dist = sign_dist;
                            approaching_stop_sign_ = true;
                            last_stop_sign_dist_ = sign_dist;
                        }
                    } else {
                        approaching_stop_sign_ = false;
                    }
                } else if (approaching_stop_sign_) {
                    // Sign disappeared while decelerating (e.g., exited top/side of FOV).
                    // Hold deceleration across brief 1-2 frame flicker, then trigger stop
                    // if we had already closed in near the stop zone.
                    missed_stop_sign_frames_++;
                    double exit_trigger_dist =
                        std::min(stop_sign_distance, stop_sign_buffer + 0.8);
                    if (missed_stop_sign_frames_ >= 3 &&
                        last_stop_sign_dist_ <= exit_trigger_dist) {
                        stop_state_ = StopSignState::STOPPED;
                        stop_start_time_ = now;
                        approaching_stop_sign_ = false;
                        missed_stop_sign_frames_ = 0;
                    } else if (missed_stop_sign_frames_ >= 5) {
                        approaching_stop_sign_ = false;
                        missed_stop_sign_frames_ = 0;
                    } else {
                        effective_sign_dist = last_stop_sign_dist_;
                    }
                }
                break;

            case StopSignState::STOPPED: {
                double elapsed_s =
                    std::chrono::duration<double>(now - stop_start_time_)
                        .count();
                if (elapsed_s >= stop_sign_hold_time_s) {
                    stop_state_ = nearest_stop_sign_dist.has_value()
                                      ? StopSignState::PROCEEDING
                                      : StopSignState::CRUISING;
                    has_stopped_for_sign_ = true;
                    stop_cooldown_start_ = now;
                    approaching_stop_sign_ = false;
                    missed_stop_sign_frames_ = 0;
                }
                break;
            }

            case StopSignState::PROCEEDING:
                if (!nearest_stop_sign_dist.has_value()) {
                    stop_state_ = StopSignState::CRUISING;
                    approaching_stop_sign_ = false;
                    missed_stop_sign_frames_ = 0;
                }
                break;
        }
    }

    // Check if centerline is in BEV pixel coordinates or already in metric coordinates
    constexpr double METERS_PER_BEV_PIXEL = 0.00084;
    constexpr double BEV_FRAME_BOTTOM_Y = 480.0;  // Very bottom of camera frame in BEV pixels
    constexpr double BEV_ANCHOR_Y = 260.0;        // Mid-frame anchor inside calibrated BEV view
    constexpr double BEV_CENTER_X = 320.0;        // Vehicle center in BEV pixels

    bool is_bev_pixels =
        (world_model.current_lane.lane_id > 0) ||
        (std::abs(center_line.c0) > 10.0);

    const double effective_lookahead = std::max(0.0, lookahead_distance);
    const double x_anchor =
        effective_lookahead +
        (BEV_FRAME_BOTTOM_Y - BEV_ANCHOR_Y) * METERS_PER_BEV_PIXEL;
    const double y_anchor =
        is_bev_pixels
            ? (center_line.evaluate(BEV_ANCHOR_Y) - BEV_CENTER_X) *
                  METERS_PER_BEV_PIXEL
            : 0.0;

    // Populate the poses in the trajectory
    for (int i = 0; i < num_poses; i++) {
        double x = i * path_step_size;
        double y = 0.0;

        if (is_bev_pixels) {
            if (x < x_anchor) {
                // Connect smoothly from vehicle origin (0, 0) to the visible BEV anchor
                // instead of extrapolating the quadratic backwards into the blind zone.
                y = (x_anchor > 1e-6) ? ((x / x_anchor) * y_anchor) : y_anchor;
            } else {
                double y_bev = std::max(
                    0.0,
                    BEV_FRAME_BOTTOM_Y -
                        ((x - effective_lookahead) / METERS_PER_BEV_PIXEL));
                double x_bev = center_line.evaluate(y_bev);
                y = (x_bev - BEV_CENTER_X) * METERS_PER_BEV_PIXEL;
            }
        } else {
            y = center_line.evaluate(x - lookahead_distance);
        }

        // Velocity scaling at stop signs if needed
        double target_velocity = cruise_velocity;
        if (enable_stop_signs) {
            if (stop_state_ == StopSignState::STOPPED) {
                target_velocity = 0.0;
            } else if (stop_state_ == StopSignState::CRUISING &&
                       effective_sign_dist > 0.0) {
                double d_stop_line = effective_sign_dist - stop_sign_buffer;
                double d_rem = d_stop_line - x;
                double d_decel =
                    std::max(0.05, stop_sign_distance - stop_sign_buffer);

                if (d_rem <= 0.0) {
                    target_velocity = 0.0;
                } else {
                    double ratio = std::clamp(d_rem / d_decel, 0.0, 1.0);
                    double min_vel =
                        (cruise_velocity >= stop_sign_min_velocity &&
                         stop_sign_min_velocity > 0.0)
                            ? stop_sign_min_velocity
                            : 0.0;
                    target_velocity =
                        min_vel + (cruise_velocity - min_vel) * ratio;
                }
            }
        }

        trajectory.points.push_back(
            adas::core::TrajectoryPoint(x, y, 0.0, target_velocity));
    }

    // Set yaw for each pose so that poses point in the direction of travel
    const size_t n_pts = trajectory.points.size();
    for (size_t i = 0; i < n_pts; ++i) {
        if (i + 1 < n_pts) {
            double dx = trajectory.points[i + 1].x - trajectory.points[i].x;
            double dy = trajectory.points[i + 1].y - trajectory.points[i].y;
            trajectory.points[i].yaw = std::atan2(dy, dx);
        } else if (i > 0) {
            trajectory.points[i].yaw = trajectory.points[i - 1].yaw;
        } else {
            trajectory.points[i].yaw = 0.0;
        }
    }

    return trajectory;
}
}  // namespace adas::planning