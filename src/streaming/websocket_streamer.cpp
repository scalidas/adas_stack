#include "streaming/websocket_streamer.hpp"
#include <iostream>

namespace adas::core {

void to_json(nlohmann::json& j, const Vector3D& v) {
    j = nlohmann::json{{"x", v.x}, {"y", v.y}, {"z", v.z}};
}

void to_json(nlohmann::json& j, const TrackedObject& obj) {
    j = nlohmann::json{{"id", obj.id},
                       {"label", obj.label},
                       {"bounding_box",
                        {{"x", obj.bounding_box.x},
                         {"y", obj.bounding_box.y},
                         {"width", obj.bounding_box.width},
                         {"height", obj.bounding_box.height}}},
                       {"position", obj.position},
                       {"velocity", obj.velocity},
                       {"length", obj.length},
                       {"width", obj.width},
                       {"height", obj.height},
                       {"confidence", obj.confidence}};
}

void to_json(nlohmann::json& j, const PolynomialLaneBoundary& poly) {
    j = nlohmann::json{{"c0", poly.c0},
                       {"c1", poly.c1},
                       {"c2", poly.c2},
                       {"is_dashed", poly.is_dashed}};
}

void to_json(nlohmann::json& j, const Lane& lane) {
    j = nlohmann::json{{"lane_id", lane.lane_id},
                       {"left_boundary", lane.left_boundary},
                       {"right_boundary", lane.right_boundary},
                       {"centerline", lane.centerline},
                       {"lane_width", lane.lane_width},
                       {"can_change_left", lane.can_change_left},
                       {"can_change_right", lane.can_change_right}};
}

void to_json(nlohmann::json& j, const EgoState& ego) {
    j = nlohmann::json{{"x", ego.x},
                       {"y", ego.y},
                       {"yaw", ego.yaw},
                       {"velocity", ego.velocity},
                       {"steering_angle", ego.steering_angle}};
}

void to_json(nlohmann::json& j, const TrajectoryPoint& pt) {
    j = nlohmann::json{{"x", pt.x},
                       {"y", pt.y},
                       {"yaw", pt.yaw},
                       {"target_velocity", pt.target_velocity}};
}

void from_json(const nlohmann::json& j, TrajectoryPoint& pt) {
    pt.x = j.value("x", 0.0);
    pt.y = j.value("y", 0.0);
    pt.yaw = j.value("yaw", 0.0);
    pt.target_velocity = j.value("target_velocity", 0.0);
}

void to_json(nlohmann::json& j, const Trajectory& traj) {
    j = nlohmann::json{{"timestamp_us", traj.timestamp_us},
                       {"points", traj.points},
                       {"is_emergency_stop", traj.is_emergency_stop}};
}

void from_json(const nlohmann::json& j, Trajectory& traj) {
    traj.timestamp_us = j.value("timestamp_us", static_cast<uint64_t>(0));
    traj.is_emergency_stop = j.value("is_emergency_stop", false);
    if (j.contains("points") && j["points"].is_array()) {
        traj.points.clear();
        for (const auto& item : j["points"]) {
            TrajectoryPoint pt;
            from_json(item, pt);
            traj.points.push_back(pt);
        }
    }
}

void to_json(nlohmann::json& j, const VehicleControlCommand& cmd) {
    j = nlohmann::json{{"timestamp_us", cmd.timestamp_us},
                       {"target_steering_angle", cmd.target_steering_angle},
                       {"target_velocity", cmd.target_velocity},
                       {"target_acceleration", cmd.target_acceleration},
                       {"emergency_brake", cmd.emergency_brake}};
}

void from_json(const nlohmann::json& j, VehicleControlCommand& cmd) {
    cmd.timestamp_us = j.value("timestamp_us", 0ULL);
    cmd.target_steering_angle = j.value("target_steering_angle", 0.0);
    cmd.target_velocity = j.value("target_velocity", 0.0);
    cmd.target_acceleration = j.value("target_acceleration", 0.0);
    cmd.emergency_brake = j.value("emergency_brake", false);
}

void to_json(nlohmann::json& j, const WorldModel& wm) {
    j = nlohmann::json{
        {"timestamp_us", wm.timestamp_us},
        {"frame_seq", wm.frame_seq},
        {"ego_state", wm.ego_state},
        {"current_lane", wm.current_lane},
        {"left_neighbor_lane",
         wm.left_neighbor_lane.has_value()
             ? nlohmann::json(wm.left_neighbor_lane.value())
             : nlohmann::json(nullptr)},
        {"right_neighbor_lane",
         wm.right_neighbor_lane.has_value()
             ? nlohmann::json(wm.right_neighbor_lane.value())
             : nlohmann::json(nullptr)},
        {"obstacles", wm.obstacles},
        {"trajectory", wm.trajectory},
        {"control_command", wm.control_command.has_value()
                                ? nlohmann::json(wm.control_command.value())
                                : nlohmann::json(nullptr)}};
}

}  // namespace adas::core

namespace adas::streaming {

WebSocketStreamer::WebSocketStreamer(
    const adas::config::PerceptionConfig& config)
    : config_(config),
      port_(config.webserver_port),
      host_(config.webserver_host),
      enable_logging_(config.webserver_logging),
      max_queue_size_(config.webserver_max_queue_size),
      endpoint_path_(config.webserver_endpoint_path) {
    init_server();
}

WebSocketStreamer::~WebSocketStreamer() {
    stop();
}

void WebSocketStreamer::init_server() {
    if (!enable_logging_) {
        server_.clear_access_channels(websocketpp::log::alevel::all);
        server_.clear_error_channels(websocketpp::log::elevel::all);
    } else {
        server_.set_access_channels(websocketpp::log::alevel::all);
        server_.clear_access_channels(websocketpp::log::alevel::frame_payload);
        server_.set_error_channels(websocketpp::log::elevel::all);
    }

    server_.init_asio();
    server_.set_reuse_addr(true);

    server_.set_open_handler([this](ConnectionHdl hdl) { on_open(hdl); });
    server_.set_close_handler([this](ConnectionHdl hdl) { on_close(hdl); });
    server_.set_message_handler(
        [this](ConnectionHdl hdl, MessagePtr msg) { on_message(hdl, msg); });
}

bool WebSocketStreamer::start() {
    if (is_running_.load()) {
        return true;
    }

    websocketpp::lib::error_code ec;

    server_.reset();

    if (host_.empty() || host_ == "0.0.0.0") {
        server_.listen(port_, ec);
    } else {
        server_.listen(host_, std::to_string(port_), ec);
    }

    if (ec) {
        std::cerr << "[WebSocketStreamer] Listen failed on " << host_ << ":"
                  << port_ << " - " << ec.message() << std::endl;
        return false;
    }

    server_.start_accept(ec);
    if (ec) {
        std::cerr << "[WebSocketStreamer] start_accept failed: " << ec.message()
                  << std::endl;
        return false;
    }

    is_running_.store(true);
    server_thread_ = std::thread([this]() {
        try {
            server_.run();
        } catch (const std::exception& e) {
            std::cerr << "[WebSocketStreamer] Exception in server thread: "
                      << e.what() << std::endl;
        }
        is_running_.store(false);
    });

    if (enable_logging_) {
        std::cout << "[WebSocketStreamer] Listening on " << host_ << ":"
                  << port_ << std::endl;
    }

    return true;
}

void WebSocketStreamer::stop() {
    if (!is_running_.load()) {
        return;
    }

    is_running_.store(false);

    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        for (const auto& hdl : connections_) {
            websocketpp::lib::error_code ec;
            server_.close(hdl, websocketpp::close::status::going_away,
                          "Server shutting down", ec);
        }
        connections_.clear();
    }

    websocketpp::lib::error_code ec;
    server_.stop_listening(ec);
    server_.stop();

    if (server_thread_.joinable()) {
        server_thread_.join();
    }

    if (enable_logging_) {
        std::cout << "[WebSocketStreamer] Stopped." << std::endl;
    }
}

bool WebSocketStreamer::is_running() const {
    return is_running_.load();
}

void WebSocketStreamer::publish(const adas::core::WorldModel& world_model) {
    if (!is_running_.load()) {
        return;
    }
    broadcast_json(serialize_world_model(world_model));
}

nlohmann::json WebSocketStreamer::serialize_world_model(
    const adas::core::WorldModel& world_model) const {
    nlohmann::json j;
    adas::core::to_json(j, world_model);
    return j;
}

void WebSocketStreamer::broadcast_json(const nlohmann::json& j) {
    broadcast_string(j.dump());
}

void WebSocketStreamer::broadcast_string(const std::string& message) {
    std::lock_guard<std::mutex> lock(connections_mutex_);
    for (const auto& hdl : connections_) {
        websocketpp::lib::error_code ec;
        server_.send(hdl, message, websocketpp::frame::opcode::text, ec);
        if (ec && enable_logging_) {
            std::cerr << "[WebSocketStreamer] Send failed: " << ec.message()
                      << std::endl;
        }
    }
}

void WebSocketStreamer::on_open(ConnectionHdl hdl) {
    std::lock_guard<std::mutex> lock(connections_mutex_);
    connections_.insert(hdl);
    if (enable_logging_) {
        std::cout << "[WebSocketStreamer] Client connected. Active clients: "
                  << connections_.size() << std::endl;
    }
}

void WebSocketStreamer::on_close(ConnectionHdl hdl) {
    std::lock_guard<std::mutex> lock(connections_mutex_);
    connections_.erase(hdl);
    if (enable_logging_) {
        std::cout << "[WebSocketStreamer] Client disconnected. Active clients: "
                  << connections_.size() << std::endl;
    }
}

void WebSocketStreamer::on_message(ConnectionHdl /*hdl*/, MessagePtr msg) {
    if (!msg) {
        return;
    }
    const std::string& payload = msg->get_payload();
    if (enable_logging_) {
        std::cout << "[WebSocketStreamer] Received message: " << payload
                  << std::endl;
    }
    handle_incoming_payload(payload);
}

void WebSocketStreamer::handle_incoming_payload(const std::string& payload) {
    try {
        auto j = nlohmann::json::parse(payload);
        if (!j.is_object()) {
            return;
        }
        const std::string msg_type = j.value("type", std::string{});
        if (msg_type == "force_stop" &&
            j.contains("force_stop") && j["force_stop"].is_boolean()) {
            const bool engaged = j["force_stop"].get<bool>();
            force_stop_.store(engaged);
            std::cout << "[WebSocketStreamer] Remote Force Stop "
                      << (engaged ? "ENGAGED" : "RELEASED") << std::endl;

            std::function<void(bool)> cb;
            {
                std::lock_guard<std::mutex> lock(callback_mutex_);
                cb = force_stop_callback_;
            }
            if (cb) {
                cb(engaged);
            }
        } else if (msg_type == "lane_change" &&
                   j.contains("direction") && j["direction"].is_string()) {
            const std::string dir_str = j["direction"].get<std::string>();
            adas::core::LaneChangeDirection dir =
                adas::core::LaneChangeDirection::NONE;
            if (dir_str == "left") {
                dir = adas::core::LaneChangeDirection::LEFT;
            } else if (dir_str == "right") {
                dir = adas::core::LaneChangeDirection::RIGHT;
            }
            if (dir != adas::core::LaneChangeDirection::NONE) {
                std::cout << "[WebSocketStreamer] Lane Change request: "
                          << dir_str << std::endl;
                std::function<void(adas::core::LaneChangeDirection)> cb;
                {
                    std::lock_guard<std::mutex> lock(callback_mutex_);
                    cb = lane_change_callback_;
                }
                if (cb) {
                    cb(dir);
                }
            }
        }
    } catch (const std::exception& e) {
        if (enable_logging_) {
            std::cerr << "[WebSocketStreamer] Failed to parse message: "
                      << e.what() << std::endl;
        }
    }
}

bool WebSocketStreamer::is_force_stop() const {
    return force_stop_.load();
}

void WebSocketStreamer::set_force_stop(bool active) {
    force_stop_.store(active);
}

void WebSocketStreamer::set_force_stop_callback(
    std::function<void(bool)> callback) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    force_stop_callback_ = std::move(callback);
}

void WebSocketStreamer::set_lane_change_callback(
    std::function<void(adas::core::LaneChangeDirection)> callback) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    lane_change_callback_ = std::move(callback);
}

size_t WebSocketStreamer::get_active_client_count() const {
    std::lock_guard<std::mutex> lock(connections_mutex_);
    return connections_.size();
}

uint16_t WebSocketStreamer::get_port() const {
    return port_;
}

std::string WebSocketStreamer::get_host() const {
    return host_;
}

bool WebSocketStreamer::is_logging_enabled() const {
    return enable_logging_;
}

size_t WebSocketStreamer::get_max_queue_size() const {
    return max_queue_size_;
}

const std::string& WebSocketStreamer::get_endpoint_path() const {
    return endpoint_path_;
}

const adas::config::PerceptionConfig& WebSocketStreamer::get_config() const {
    return config_;
}

}  // namespace adas::streaming
