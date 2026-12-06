#pragma once

#include "mqtt_config.h"

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <mqtt/async_client.h>

namespace hms {

/// Thread-safe Paho MQTT async_client wrapper with auto-reconnect.
/// Pattern: fire-and-forget publish (no token->wait()), batch subscribe,
/// callback-based message dispatch with wildcard matching.
class MqttClient : public mqtt::callback {
public:
    using MessageCallback = std::function<void(const std::string& topic,
                                               const std::string& payload)>;

    /// Sees every publish of every MqttClient in the process, before the
    /// broker does, whether or not a broker is connected or configured.
    /// Returns true to send the message on to the broker as usual, false to
    /// keep it off the broker (the tap has it). Unset (the default), publish
    /// behaves exactly as without it. The tap runs on the publishing thread
    /// and must not call publish itself.
    using PublishTap = std::function<bool(const std::string& topic,
                                          const std::string& payload,
                                          int qos, bool retain)>;
    static void setPublishTap(PublishTap tap);

    /// Publishes Paho may hold before they reach the socket (its default is
    /// 100, which one discovery burst exceeds).
    static constexpr int kMaxQueuedPublishes = 10000;

    /// An empty broker makes an offline client: no Paho client is made,
    /// connect() and subscribe() do nothing, and publish() reaches the tap
    /// only (true when a tap took it, false otherwise).
    explicit MqttClient(const MqttConfig& config);

    /// No broker configured (see the constructor).
    bool offline() const { return client_ == nullptr; }
    ~MqttClient() override;

    MqttClient(const MqttClient&) = delete;
    MqttClient& operator=(const MqttClient&) = delete;

    /// Connect to broker (blocking, with timeout). Returns true on success.
    bool connect();

    /// Disconnect gracefully
    void disconnect();

    /// Publish to a topic. Returns true if the message was handed to Paho.
    bool publish(const std::string& topic, const std::string& payload,
                 int qos = 1, bool retain = false);

    /// Subscribe to a single topic with a callback.
    bool subscribe(const std::string& topic, MessageCallback callback, int qos = 1);

    /// Subscribe to multiple topics with a single callback (batch).
    void subscribe(const std::vector<std::string>& topics,
                   MessageCallback callback, int qos = 1);

    /// Thread-safe connection status check: the broker, nothing else.
    bool isConnected() const;

    /// Whether a publish now reaches anyone: the broker is connected, or a
    /// publish tap is set. Use this to decide whether to publish; use
    /// isConnected() to report the broker's state.
    bool canPublish() const;

    /// Topic prefix from config
    const std::string& topicPrefix() const { return config_.topic_prefix; }

private:
    // mqtt::callback overrides (called on Paho's internal thread)
    void connected(const std::string& cause) override;
    void connection_lost(const std::string& cause) override;
    void message_arrived(mqtt::const_message_ptr msg) override;

    static bool topicMatches(const std::string& pattern, const std::string& topic);

    // publish() without asking Paho whether it is connected: for connected(),
    // which Paho calls with its lock held (see there).
    bool publishImpl(const std::string& topic, const std::string& payload,
                     int qos, bool retain, bool known_connected);

    MqttConfig config_;
    std::unique_ptr<mqtt::async_client> client_;
    mqtt::connect_options conn_opts_;

    mutable std::recursive_mutex mutex_;
    std::map<std::string, MessageCallback> subscriptions_;

    struct PendingSub {
        std::vector<std::string> topics;
        int qos;
    };
    std::vector<PendingSub> pending_subs_;
};

}  // namespace hms
