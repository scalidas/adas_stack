#pragma once

#include <chrono>
#include "config/config.hpp"
#include "core/core_types.hpp"

namespace adas::planning {

enum class StopSignState {
    CRUISING,
    STOPPED,
    PROCEEDING
};

enum class LaneChangeState {
    IDLE,
    CHANGING_LEFT,
    CHANGING_RIGHT
};

class Planner {
   private:
    int num_poses;
    double path_step_size;
    double cruise_velocity;
    double lookahead_distance{0.0};
    double default_lane_width_m{0.27};

    bool enable_stop_signs{false};
    double stop_sign_distance{2.0};
    double stop_sign_buffer{0.3};
    double stop_sign_hold_time_s{1.0};
    double stop_sign_min_velocity{15.0};
    double stop_sign_cooldown_s{5.0};

    StopSignState stop_state_{StopSignState::CRUISING};
    std::chrono::steady_clock::time_point stop_start_time_{};
    bool has_stopped_for_sign_{false};
    std::chrono::steady_clock::time_point stop_cooldown_start_{};
    bool approaching_stop_sign_{false};
    double last_stop_sign_dist_{0.0};
    int missed_stop_sign_frames_{0};

    double lane_change_duration_s{2.6};
    double lane_change_distance_m{0.8};
    double lane_change_dive_fraction{0.72};
    double lane_change_counter_steer_gain{0.65};
    LaneChangeState lane_change_state_{LaneChangeState::IDLE};
    std::chrono::steady_clock::time_point lane_change_start_time_{};
    double lane_change_target_width_m_{0.27};

   public:
    explicit Planner(const adas::config::PerceptionConfig& config = {});

    // Plan a feasible trajectory given the current world model
    adas::core::Trajectory plan_trajectory(
        const adas::core::WorldModel& world_model);

    bool request_lane_change(adas::core::LaneChangeDirection direction,
                             double lane_width_m = 0.0);
    bool is_lane_changing() const {
        return lane_change_state_ != LaneChangeState::IDLE;
    }
    LaneChangeState get_lane_change_state() const { return lane_change_state_; }
    void cancel_lane_change() { lane_change_state_ = LaneChangeState::IDLE; }

    StopSignState get_stop_sign_state() const { return stop_state_; }
    void reset_stop_sign_state() {
        stop_state_ = StopSignState::CRUISING;
        has_stopped_for_sign_ = false;
        approaching_stop_sign_ = false;
        last_stop_sign_dist_ = 0.0;
        missed_stop_sign_frames_ = 0;
    }

    double get_lookahead_distance() const { return lookahead_distance; }
    void set_lookahead_distance(double dist) { lookahead_distance = dist; }
};

}  // namespace adas::planning
