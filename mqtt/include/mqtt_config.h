#pragma once

#include <string>

namespace hms {

/// MQTT connection configuration (standalone, no yaml-cpp dependency)
struct MqttConfig {
    std::string broker = "localhost";
    int port = 1883;
    std::string username;
    std::string password;
    std::string client_id;          // Empty = auto-generate from PID
    std::string topic_prefix;       // Empty = no LWT status topic
    int qos = 1;

    /// false keeps the session on the broker between connections: with a
    /// fixed client_id, its subscriptions survive and the QoS 1 and 2
    /// messages sent while it was away are delivered on the next connect.
    /// Subscribe before connect(), so the replayed messages find a callback.
    /// Such a client connects as MQTT 5 (clean start off), the only version
    /// that says how long the broker keeps the session: session_expiry_s.
    bool clean_session = true;
    int session_expiry_s = 86400;

    /// true sends a non-retained publish at the QoS asked for. By default it
    /// goes at QoS 0, which a broker does not keep for an absent session.
    bool publish_exact_qos = false;
};

}  // namespace hms
