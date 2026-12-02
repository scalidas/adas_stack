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

class Planner {
   private:
    int num_poses;
    double path_step_size;
    double cruise_velocity;
    double lookahead_distance{0.0};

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

   public:
    explicit Planner(const adas::config::PerceptionConfig& config = {});

    // Plan a feasible trajectory given the current world model
    adas::core::Trajectory plan_trajectory(
        const adas::core::WorldModel& world_model);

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
