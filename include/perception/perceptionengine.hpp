#pragma once

#include <chrono>
#include <unordered_set>
#include <vector>


#include <opencv2/opencv.hpp>

#include "config/config.hpp"
#include "core/core_types.hpp"
#include "mcu_link/mcu_link.h"
#include "yolo/inference_engine.hpp"
#include "yolo/opencv_dnn_engine.hpp"

namespace adas::streaming {
class WebSocketStreamer;
}

namespace adas::perception {

/*
PerceptionEngine is the single class which will be instantiated in main, and 
actually call all the individual perception algorithms, and build up a cohesive world
model.

It will return a WorldModel representing the current state of perception which
can be passed on to the planning module, and also be converted to JSON and streamed
via websocket
*/
class PerceptionEngine {
   private:
    config::PerceptionConfig config;

    std::unique_ptr<yolo::InferenceEngine> inference_engine;

    std::unordered_set<std::string> target_labels;

    uint32_t frame_counter{0};

    cv::Mat ipm;

    std::unique_ptr<streaming::WebSocketStreamer> streamer;

    #ifdef ADAS_ENABLE_MCU_LINK
    mcu_link::McuLink mcu_link;
    #endif

    // Lane tracking state across frames
    std::optional<adas::core::Lane> last_valid_lane;
    int lost_lane_frame_count{0};
    double last_known_lane_width_px{200.0};

    //Extract all tracked objects from the given frame
    std::vector<adas::core::TrackedObject> process_obstacles(
        const cv::Mat& frame);

   public:
    PerceptionEngine();
    explicit PerceptionEngine(const adas::config::PerceptionConfig& cfg);
    ~PerceptionEngine();

    //Extract the current lane from the given frame
    std::optional<adas::core::Lane> process_lanes(const cv::Mat& frame);

    adas::core::WorldModel process_frame(const cv::Mat& frame);

    const cv::Mat& get_ipm() const { return ipm; }
    const cv::Mat& get_ipm() { return ipm; }
    void set_ipm(const cv::Mat& new_ipm) { ipm = new_ipm.clone(); }

    const std::optional<adas::core::Lane>& get_last_valid_lane() const { return last_valid_lane; }
    int get_lost_lane_frame_count() const { return lost_lane_frame_count; }
    double get_last_known_lane_width_px() const { return last_known_lane_width_px; }
    void reset_lane_tracker() { last_valid_lane.reset(); lost_lane_frame_count = 0; }
};

}  // namespace adas::perception