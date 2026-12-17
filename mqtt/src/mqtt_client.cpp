#include "mqtt_client.h"

#include <spdlog/spdlog.h>
#include <algorithm>
#include <sstream>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace hms {

namespace {
std::mutex g_tap_mu;
std::shared_ptr<const MqttClient::PublishTap> g_tap;

std::shared_ptr<const MqttClient::PublishTap> currentTap() {
    std::lock_guard<std::mutex> lk(g_tap_mu);
    return g_tap;
}
}  // namespace

void MqttClient::setPublishTap(PublishTap tap) {
    std::lock_guard<std::mutex> lk(g_tap_mu);
    g_tap = tap ? std::make_shared<const PublishTap>(std::move(tap)) : nullptr;
}

MqttClient::MqttClient(const MqttConfig& config)
    : config_(config)
{
    if (config_.broker.empty()) {
        spdlog::info("MQTT: no broker configured; publishes reach only a publish tap, if one is set");
        return;
    }

    std::string broker_uri = "tcp://" + config_.broker + ":" + std::to_string(config_.port);

    // Client ID: use configured value or auto-generate from PID
#ifdef _WIN32
    auto pid = _getpid();
#else
    auto pid = ::getpid();
#endif
    std::string cid = config_.client_id.empty()
        ? ("hms_" + std::to_string(pid))
        : config_.client_id;

    // Paho queues at most 100 publishes not yet written to the socket, even
    // while connected, and refuses the rest with -12 ("No more messages can
    // be buffered"). A service announcing itself (Home Assistant discovery,
    // its retained states) sends more than that in one go, so the queue gets
    // room for a burst. Off-line sending stays off: publish() still refuses
    // while disconnected.
    // A kept session speaks MQTT 5 (see the connect options below), and Paho
    // only makes an MQTT 5 connect on a client created for it.
    mqtt::create_options create_opts =
        config_.clean_session ? mqtt::create_options() : mqtt::create_options(MQTTVERSION_5);
    create_opts.set_max_buffered_messages(kMaxQueuedPublishes);
    client_ = std::make_unique<mqtt::async_client>(broker_uri, cid, create_opts);
    client_->set_callback(*this);

    auto builder = mqtt::connect_options_builder()
        .automatic_reconnect(std::chrono::seconds(1), std::chrono::seconds(64))
        .clean_session(true)
        .keep_alive_interval(std::chrono::seconds(60))
        .connect_timeout(std::chrono::seconds(10));

    // LWT: publish "offline" on unexpected disconnect (only if topic_prefix set)
    if (!config_.topic_prefix.empty()) {
        std::string will_topic = config_.topic_prefix + "/status";
        mqtt::will_options will(will_topic, std::string("offline"), 1, true);
        builder.will(std::move(will));
    }

    conn_opts_ = builder.finalize();

    // A kept session needs MQTT 5: clean start off alone is not enough, since
    // a session expiry of 0 (the default) still ends it at the disconnect.
    // Set on conn_opts_ itself, after the copy above: Paho C++ 1.2 (Ubuntu
    // 24.04) does not re-point the properties when connect options are copied,
    // so properties given to the builder dangled (a crash, or no expiry).
    // The clean client is left as it always was; it may connect as MQTT 5 with
    // clean start off, but with no expiry its session ends at the disconnect,
    // so do not give it the client_id of a kept session.
    if (!config_.clean_session) {
        conn_opts_.set_mqtt_version(MQTTVERSION_5);
        conn_opts_.set_clean_start(false);
        conn_opts_.set_properties({mqtt::property(mqtt::property::SESSION_EXPIRY_INTERVAL,
                                                  config_.session_expiry_s)});
    }

    if (!config_.username.empty()) {
        conn_opts_.set_user_name(config_.username);
        conn_opts_.set_password(config_.password);
    }
}

MqttClient::~MqttClient() {
    disconnect();
}

bool MqttClient::connect() {
    if (!client_) return false;
    try {
        spdlog::info("MQTT: connecting to {}:{}...", config_.broker, config_.port);
        auto tok = client_->connect(conn_opts_);
        tok->wait_for(std::chrono::seconds(10));

        if (client_->is_connected()) {
            spdlog::info("MQTT: connected to {}:{}", config_.broker, config_.port);
            return true;
        }

        spdlog::warn("MQTT: connection pending (will auto-reconnect in background)");
        return false;

    } catch (const mqtt::exception& e) {
        spdlog::warn("MQTT: connection failed: {} (will auto-reconnect)", e.what());
        return false;
    }
}

void MqttClient::disconnect() {
    if (!client_) return;

    try {
        if (client_->is_connected()) {
            if (!config_.topic_prefix.empty()) {
                publish(config_.topic_prefix + "/status", "offline", 1, true);
            }
            auto tok = client_->disconnect();
            tok->wait_for(std::chrono::seconds(2));
        }
    } catch (const mqtt::exception& e) {
        spdlog::debug("MQTT: disconnect error: {}", e.what());
    }
}

bool MqttClient::publish(const std::string& topic, const std::string& payload,
                          int qos, bool retain) {
    return publishImpl(topic, payload, qos, retain, /*known_connected=*/false);
}

bool MqttClient::publishImpl(const std::string& topic, const std::string& payload,
                              int qos, bool retain, bool known_connected) {
    if (auto tap = currentTap()) {
        bool to_broker = true;
        try {
            to_broker = (*tap)(topic, payload, qos, retain);
        } catch (const std::exception& e) {
            spdlog::warn("MQTT: publish tap threw on {}: {}", topic, e.what());
        }
        if (!to_broker) return true;   // the tap has it
        if (!client_) return true;     // offline: the tap was the only receiver
    }
    if (!client_ || (!known_connected && !client_->is_connected())) return false;

    try {
        int effective_qos = (retain || config_.publish_exact_qos) ? qos : 0;
        client_->publish(topic, payload.data(), payload.size(),
                         effective_qos, retain);
        return true;
    } catch (const mqtt::exception& e) {
        spdlog::warn("MQTT: publish failed on {}: {}", topic, e.what());
        return false;
    }
}

bool MqttClient::subscribe(const std::string& topic, MessageCallback callback, int qos) {
    subscribe(std::vector<std::string>{topic}, std::move(callback), qos);
    return true;
}

void MqttClient::subscribe(const std::vector<std::string>& topics,
                            MessageCallback callback, int qos) {
    // The lock covers our own tables only, never a Paho call. Paho's receive
    // thread holds Paho's lock while it delivers into message_arrived(), which
    // takes this one; holding this one across the Paho subscribe (and its wait)
    // is the opposite order, and a subscribe made while retained messages were
    // arriving hung both threads.
    {
        std::lock_guard lock(mutex_);
        for (const auto& topic : topics) {
            subscriptions_[topic] = callback;
        }
        pending_subs_.push_back({topics, qos});
    }

    if (!client_ || !client_->is_connected()) return;

    try {
        auto topic_coll = mqtt::string_collection::create(topics);
        std::vector<int> qos_levels(topics.size(), qos);
        client_->subscribe(topic_coll, qos_levels)->wait_for(std::chrono::seconds(5));

        for (const auto& t : topics) {
            spdlog::info("MQTT: subscribed to {}", t);
        }
    } catch (const mqtt::exception& e) {
        spdlog::warn("MQTT: subscribe failed: {}", e.what());
    }
}

bool MqttClient::isConnected() const {
    return client_ && client_->is_connected();
}

bool MqttClient::canPublish() const {
    return isConnected() || currentTap() != nullptr;
}

// --- Paho callbacks ---

void MqttClient::connected(const std::string& cause) {
    spdlog::info("MQTT: connected ({})", cause.empty() ? "initial" : cause);

    // Every connect, not just the first: a broker restart publishes the
    // retained LWT "offline", and nothing else would ever replace it.
    // Without the is_connected() check: Paho C 1.3.13 (Ubuntu 24.04) calls
    // this with its lock held, and is_connected() takes that lock, so this
    // thread waited on itself and every other Paho call waited behind it.
    if (!config_.topic_prefix.empty()) {
        publishImpl(config_.topic_prefix + "/status", "online", 1, true,
                    /*known_connected=*/true);
    }

    // A copy, so the Paho calls below run without our lock (see subscribe()).
    std::vector<PendingSub> subs;
    {
        std::lock_guard lock(mutex_);
        subs = pending_subs_;
    }
    for (const auto& sub : subs) {
        try {
            auto topic_coll = mqtt::string_collection::create(sub.topics);
            std::vector<int> qos_levels(sub.topics.size(), sub.qos);
            client_->subscribe(topic_coll, qos_levels);
        } catch (const mqtt::exception& e) {
            spdlog::warn("MQTT: re-subscribe failed: {}", e.what());
        }
    }
}

void MqttClient::connection_lost(const std::string& cause) {
    spdlog::warn("MQTT: connection lost: {} (auto-reconnect enabled)",
                 cause.empty() ? "unknown" : cause);
}

void MqttClient::message_arrived(mqtt::const_message_ptr msg) {
    const auto& topic = msg->get_topic();
    auto payload = msg->get_payload_str();

    // Find the callback under the lock, run it without: a callback that
    // subscribes or publishes must not reach Paho while we hold our lock.
    MessageCallback callback;
    {
        std::lock_guard lock(mutex_);
        for (const auto& [pattern, cb] : subscriptions_) {
            if (topicMatches(pattern, topic)) {
                callback = cb;
                break;
            }
        }
    }
    if (!callback) return;
    try {
        callback(topic, payload);
    } catch (const std::exception& e) {
        spdlog::error("MQTT: callback error for {}: {}", topic, e.what());
    }
}

bool MqttClient::topicMatches(const std::string& pattern, const std::string& topic) {
    auto split = [](const std::string& s) {
        std::vector<std::string> parts;
        std::istringstream iss(s);
        std::string part;
        while (std::getline(iss, part, '/')) {
            parts.push_back(part);
        }
        return parts;
    };

    auto pat_parts = split(pattern);
    auto top_parts = split(topic);

    size_t pi = 0;
    for (size_t ti = 0; ti < top_parts.size(); ++ti) {
        if (pi >= pat_parts.size()) return false;
        if (pat_parts[pi] == "#") return true;
        if (pat_parts[pi] == "+") { ++pi; continue; }
        if (pat_parts[pi] != top_parts[ti]) return false;
        ++pi;
    }

    return pi == pat_parts.size();
}

}  // namespace hms
