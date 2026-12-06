#pragma once

#include "config/config.hpp"
#include "core/core_types.hpp"
#include <nlohmann/json.hpp>
#ifndef ASIO_STANDALONE
#define ASIO_STANDALONE
#endif
#ifndef _WEBSOCKETPP_CPP11_STL_
#define _WEBSOCKETPP_CPP11_STL_
#endif
#include <websocketpp/config/asio_no_tls.hpp>
#include <websocketpp/server.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace adas::core {

void to_json(nlohmann::json &j, const Vector3D &v);
void to_json(nlohmann::json &j, const TrackedObject &obj);
void to_json(nlohmann::json &j, const PolynomialLaneBoundary &poly);
void to_json(nlohmann::json &j, const Lane &lane);
void to_json(nlohmann::json &j, const EgoState &ego);
void to_json(nlohmann::json &j, const TrajectoryPoint &pt);
void to_json(nlohmann::json &j, const Trajectory &traj);
void to_json(nlohmann::json &j, const VehicleControlCommand &cmd);
void to_json(nlohmann::json &j, const WorldModel &wm);

void from_json(const nlohmann::json &j, TrajectoryPoint &pt);
void from_json(const nlohmann::json &j, Trajectory &traj);
void from_json(const nlohmann::json &j, VehicleControlCommand &cmd);

} // namespace adas::core

namespace adas::streaming {

class WebSocketStreamer {
public:
  using Server = websocketpp::server<websocketpp::config::asio_no_tls>;
  using ConnectionHdl = websocketpp::connection_hdl;
  using MessagePtr = Server::message_ptr;
  using ConnectionSet = std::set<ConnectionHdl, std::owner_less<ConnectionHdl>>;

  // Constructor & Destructor
  explicit WebSocketStreamer(
      const adas::config::PerceptionConfig &config =
          adas::config::PerceptionConfig{});
  ~WebSocketStreamer();

  // Prevent copying
  WebSocketStreamer(const WebSocketStreamer &) = delete;
  WebSocketStreamer &operator=(const WebSocketStreamer &) = delete;

  // Server Lifecycle Management
  bool start();
  void stop();
  bool is_running() const;

  // Data Ingestion & Broadcast Interface
  void publish(const adas::core::WorldModel &world_model);
  nlohmann::json
  serialize_world_model(const adas::core::WorldModel &world_model) const;
  void broadcast_json(const nlohmann::json &j);
  void broadcast_string(const std::string &message);

  // WebSocket Event Handlers
  void on_open(ConnectionHdl hdl);
  void on_close(ConnectionHdl hdl);
  void on_message(ConnectionHdl hdl, MessagePtr msg);
  void handle_incoming_payload(const std::string &payload);

  // Remote Force Stop (E-Stop) & Lane Change state / callbacks
  bool is_force_stop() const;
  void set_force_stop(bool active);
  void set_force_stop_callback(std::function<void(bool)> callback);
  void set_lane_change_callback(
      std::function<void(adas::core::LaneChangeDirection)> callback);

  // Diagnostics & Getters
  size_t get_active_client_count() const;
  uint16_t get_port() const;
  std::string get_host() const;
  bool is_logging_enabled() const;
  size_t get_max_queue_size() const;
  const std::string &get_endpoint_path() const;
  const adas::config::PerceptionConfig &get_config() const;

private:
  void init_server();

  adas::config::PerceptionConfig config_;
  uint16_t port_{9002};
  std::string host_{"0.0.0.0"};
  bool enable_logging_{false};
  size_t max_queue_size_{100};
  std::string endpoint_path_{"/world_model"};

  Server server_;

  ConnectionSet connections_;
  mutable std::mutex connections_mutex_;

  std::thread server_thread_;
  std::atomic<bool> is_running_{false};
  std::atomic<bool> force_stop_{false};
  std::function<void(bool)> force_stop_callback_;
  std::function<void(adas::core::LaneChangeDirection)> lane_change_callback_;
  mutable std::mutex callback_mutex_;
};

} // namespace adas::streaming
