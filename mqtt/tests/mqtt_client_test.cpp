#include <catch2/catch_test_macros.hpp>
#include "mqtt_client.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Needs a real broker: HMS_MQTT_TEST_BROKER (host), optional
// HMS_MQTT_TEST_PORT / HMS_MQTT_TEST_USER / HMS_MQTT_TEST_PASS.
// Skipped when the broker is not configured.

namespace {

std::string env(const char* name, const char* fallback = "") {
    const char* v = std::getenv(name);
    return v ? v : fallback;
}

hms::MqttConfig brokerConfig() {
    hms::MqttConfig c;
    c.broker = env("HMS_MQTT_TEST_BROKER");
    c.port = std::stoi(env("HMS_MQTT_TEST_PORT", "1883"));
    c.username = env("HMS_MQTT_TEST_USER");
    c.password = env("HMS_MQTT_TEST_PASS");
    return c;
}

// Records every payload seen on one topic, retained ones included.
struct Observer {
    std::mutex m;
    std::vector<std::string> seen;

    void add(const std::string& p) {
        std::lock_guard lock(m);
        seen.push_back(p);
    }
    std::string last() {
        std::lock_guard lock(m);
        return seen.empty() ? "" : seen.back();
    }
    bool sawAfter(size_t from, const std::string& p) {
        std::lock_guard lock(m);
        for (size_t i = from; i < seen.size(); ++i)
            if (seen[i] == p) return true;
        return false;
    }
    size_t size() {
        std::lock_guard lock(m);
        return seen.size();
    }
};

template <typename Pred>
bool waitFor(Pred pred, std::chrono::seconds limit) {
    auto end = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < end) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return pred();
}

}  // namespace

TEST_CASE("Status returns to online after the broker drops the client", "[mqtt][broker]") {
    if (env("HMS_MQTT_TEST_BROKER").empty()) SKIP("HMS_MQTT_TEST_BROKER not set");

    const std::string id = "hms_shared_test_" + std::to_string(
        std::chrono::system_clock::now().time_since_epoch().count());
    const std::string status = id + "/status";

    Observer obs;
    auto watcherCfg = brokerConfig();
    watcherCfg.client_id = id + "_watch";
    hms::MqttClient watcher(watcherCfg);
    REQUIRE(watcher.connect());
    watcher.subscribe(status, [&](const std::string&, const std::string& p) { obs.add(p); });

    {
        auto cfg = brokerConfig();
        cfg.client_id = id;
        cfg.topic_prefix = id;
        hms::MqttClient svc(cfg);
        REQUIRE(svc.connect());

        // The first connect announces itself: no caller publishes "online".
        REQUIRE(waitFor([&] { return obs.last() == "online"; }, std::chrono::seconds(5)));

        // Take the client id over: the broker drops svc without a DISCONNECT,
        // which publishes its retained LWT "offline", the same as a broker restart.
        size_t mark = obs.size();
        {
            auto kickCfg = brokerConfig();
            kickCfg.client_id = id;
            hms::MqttClient kicker(kickCfg);
            REQUIRE(kicker.connect());
        }
        REQUIRE(waitFor([&] { return obs.sawAfter(mark, "offline"); }, std::chrono::seconds(5)));

        // svc reconnects on its own and must replace the retained "offline".
        mark = obs.size();
        REQUIRE(waitFor([&] { return svc.isConnected() && obs.sawAfter(mark, "online"); },
                        std::chrono::seconds(15)));
        CHECK(obs.last() == "online");
    }

    // Leave no retained message behind on the broker.
    watcher.publish(status, "", 1, true);
}

// Paho queued at most 100 publishes not yet written to the socket and refused
// the rest with -12, so a discovery burst at connect lost its tail.
TEST_CASE("A burst of retained publishes is all accepted", "[mqtt][broker]") {
    if (env("HMS_MQTT_TEST_BROKER").empty()) SKIP("HMS_MQTT_TEST_BROKER not set");
    const std::string run = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count() % 1000000007);
    const std::string base = "hms_shared_test/burst_" + run;
    constexpr int kBurst = 500;

    auto cfg = brokerConfig();
    cfg.client_id = "hms_shared_burst_" + run;
    hms::MqttClient client(cfg);
    REQUIRE(client.connect());

    int accepted = 0;
    // Big enough that the socket cannot keep up and Paho has to queue, the
    // way a slower box or broker makes a discovery burst queue.
    const std::string payload(64 * 1024, 'x');
    for (int i = 0; i < kBurst; ++i)
        if (client.publish(base + "/" + std::to_string(i), payload, 1, true)) ++accepted;
    CHECK(accepted == kBurst);

    // Leave no retained message behind on the broker.
    for (int i = 0; i < kBurst; ++i) client.publish(base + "/" + std::to_string(i), "", 1, true);
    std::this_thread::sleep_for(std::chrono::seconds(2));
}

// subscribe() held the client's lock across the Paho subscribe and its wait,
// while Paho's receive thread held Paho's lock to deliver a message into that
// same lock. A second subscribe made while the first one's retained messages
// were still arriving hung both threads for good. A service subscribing to a
// few topics at startup, one of them retained, is exactly that.
TEST_CASE("A subscribe while retained messages arrive does not deadlock", "[mqtt][broker]") {
    if (env("HMS_MQTT_TEST_BROKER").empty()) SKIP("HMS_MQTT_TEST_BROKER not set");

    const std::string id = "hms_shared_dl_" + std::to_string(
        std::chrono::system_clock::now().time_since_epoch().count());
    constexpr int kRetained = 200;

    auto seedCfg = brokerConfig();
    seedCfg.client_id = id + "_seed";
    hms::MqttClient seed(seedCfg);
    REQUIRE(seed.connect());
    for (int i = 0; i < kRetained; ++i)
        seed.publish(id + "/a/" + std::to_string(i), "x", 1, true);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    Observer obs;
    auto cfg = brokerConfig();
    cfg.client_id = id;
    auto client = std::make_unique<hms::MqttClient>(cfg);
    REQUIRE(client->connect());

    // On a thread with a deadline: a deadlock must fail the test, not hang CI.
    auto done = std::make_shared<std::atomic<bool>>(false);
    std::thread t([&, done] {
        for (int round = 0; round < 20; ++round) {
            client->subscribe(id + "/a/#", [&](const std::string&, const std::string& p) {
                obs.add(p);
            });
            client->subscribe(id + "/b/" + std::to_string(round),
                              [](const std::string&, const std::string&) {});
        }
        *done = true;
    });
    const bool finished = waitFor([&] { return done->load(); }, std::chrono::seconds(30));
    if (!finished) {
        t.detach();
        client.release();   // its threads are wedged; destroying it would hang too
        FAIL("subscribe deadlocked while retained messages were being delivered");
    }
    t.join();
    CHECK(waitFor([&] { return obs.size() >= static_cast<size_t>(kRetained); },
                  std::chrono::seconds(10)));

    for (int i = 0; i < kRetained; ++i)
        seed.publish(id + "/a/" + std::to_string(i), "", 1, true);
}

// ── The publish tap and the offline client: no broker needed ──────────────

namespace {
struct TapRecord {
    std::mutex m;
    std::vector<std::string> topics;
    std::vector<std::string> payloads;
    std::vector<bool> retains;
};
// Clears the process-wide tap when a test ends, pass or fail.
struct TapGuard { ~TapGuard() { hms::MqttClient::setPublishTap(nullptr); } };
}  // namespace

TEST_CASE("An empty broker makes an offline client that does nothing", "[mqtt][tap]") {
    TapGuard guard;
    hms::MqttConfig c;
    c.broker = "";  // no broker: offline (the default is "localhost")
    hms::MqttClient client(c);
    REQUIRE(client.offline());
    REQUIRE_FALSE(client.connect());
    REQUIRE_FALSE(client.isConnected());
    REQUIRE(client.subscribe("a/b", [](const std::string&, const std::string&) {}));
    // No tap: an offline publish goes nowhere and says so.
    REQUIRE_FALSE(client.publish("a/b", "x"));
    client.disconnect();  // must not throw
}

TEST_CASE("The tap sees every publish of an offline client", "[mqtt][tap]") {
    TapGuard guard;
    auto rec = std::make_shared<TapRecord>();
    hms::MqttClient::setPublishTap([rec](const std::string& t, const std::string& p, int, bool r) {
        std::lock_guard lk(rec->m);
        rec->topics.push_back(t);
        rec->payloads.push_back(p);
        rec->retains.push_back(r);
        return true;
    });
    hms::MqttConfig c;
    c.broker = "";
    hms::MqttClient a(c), b(c);
    REQUIRE(a.publish("homeassistant/sensor/x/ahi/config", "{\"name\":\"AHI\"}", 1, true));
    REQUIRE(b.publish("cpap/x/ahi", "1.4", 0, false));
    std::lock_guard lk(rec->m);
    REQUIRE(rec->topics == std::vector<std::string>{"homeassistant/sensor/x/ahi/config", "cpap/x/ahi"});
    REQUIRE(rec->payloads[1] == "1.4");
    REQUIRE(rec->retains == std::vector<bool>{true, false});
}

TEST_CASE("A tap that keeps a message off the broker still reports it delivered", "[mqtt][tap]") {
    TapGuard guard;
    int seen = 0;
    hms::MqttClient::setPublishTap([&seen](const std::string&, const std::string&, int, bool) {
        ++seen;
        return false;
    });
    hms::MqttConfig c;
    c.broker = "127.0.0.1";  // a real (but never connected) client
    c.port = 1;
    hms::MqttClient client(c);
    REQUIRE_FALSE(client.offline());
    REQUIRE(client.publish("cpap/x/ahi", "1.4"));
    REQUIRE(seen == 1);
}

TEST_CASE("A tap that sends on leaves an unconnected client failing as before", "[mqtt][tap]") {
    TapGuard guard;
    hms::MqttClient::setPublishTap([](const std::string&, const std::string&, int, bool) { return true; });
    hms::MqttConfig c;
    c.broker = "127.0.0.1";
    c.port = 1;
    hms::MqttClient client(c);
    REQUIRE_FALSE(client.publish("cpap/x/ahi", "1.4"));  // not connected: same answer as without a tap
}

TEST_CASE("A tap that throws does not stop the publish", "[mqtt][tap]") {
    TapGuard guard;
    hms::MqttClient::setPublishTap([](const std::string&, const std::string&, int, bool) -> bool {
        throw std::runtime_error("boom");
    });
    hms::MqttConfig c;
    c.broker = "";
    hms::MqttClient client(c);
    REQUIRE(client.publish("cpap/x/ahi", "1.4"));  // offline with a tap: delivered to the tap path
}

TEST_CASE("canPublish is true with a tap even when no broker is connected", "[mqtt][tap]") {
    TapGuard guard;
    hms::MqttConfig c;
    c.broker = "";
    hms::MqttClient client(c);
    REQUIRE_FALSE(client.canPublish());
    hms::MqttClient::setPublishTap([](const std::string&, const std::string&, int, bool) { return true; });
    REQUIRE(client.canPublish());
    REQUIRE_FALSE(client.isConnected());  // the broker state is still reported as it is
}

TEST_CASE("Clearing the tap restores the plain behaviour", "[mqtt][tap]") {
    TapGuard guard;
    hms::MqttClient::setPublishTap([](const std::string&, const std::string&, int, bool) { return false; });
    hms::MqttClient::setPublishTap(nullptr);
    hms::MqttConfig c;
    c.broker = "";
    hms::MqttClient client(c);
    REQUIRE_FALSE(client.publish("cpap/x/ahi", "1.4"));
}

// ── More against a real broker ────────────────────────────────────────────

TEST_CASE("A broker that refuses the connection makes connect return false", "[mqtt]") {
    hms::MqttConfig c;
    c.broker = "127.0.0.1";
    c.port = 1;   // nothing listens here
    c.username = "someone";
    c.password = "pw";
    hms::MqttClient client(c);
    REQUIRE_FALSE(client.connect());
    REQUIRE_FALSE(client.isConnected());
    REQUIRE_FALSE(client.canPublish());
    REQUIRE_FALSE(client.publish("a/b", "x"));
}

TEST_CASE("A callback that throws does not stop the messages after it", "[mqtt][broker]") {
    if (env("HMS_MQTT_TEST_BROKER").empty()) SKIP("HMS_MQTT_TEST_BROKER not set");

    const std::string id = "hms_shared_cb_" + std::to_string(
        std::chrono::system_clock::now().time_since_epoch().count());
    auto cfg = brokerConfig();
    cfg.client_id = id;
    hms::MqttClient client(cfg);
    REQUIRE(client.connect());

    Observer obs;
    REQUIRE(client.subscribe(id + "/+/state", [&](const std::string& topic, const std::string& p) {
        obs.add(topic + "=" + p);
        if (p == "bad") throw std::runtime_error("handler failed");
    }));
    // Subscribed while connected: the broker has it by the time this returns.
    REQUIRE(client.publish(id + "/one/state", "bad", 1, false));
    REQUIRE(client.publish(id + "/two/state", "good", 1, false));
    // Not matched by the pattern: no callback.
    REQUIRE(client.publish(id + "/one/other", "ignored", 1, false));

    REQUIRE(waitFor([&] { return obs.size() >= 2; }, std::chrono::seconds(5)));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::lock_guard lock(obs.m);
    REQUIRE(obs.seen == std::vector<std::string>{id + "/one/state=bad", id + "/two/state=good"});
}

// ── Persistent sessions ───────────────────────────────────────────────────

namespace {

// Registers a session (kept on the broker unless clean), then leaves.
void registerAndLeave(const std::string& id, const std::string& topic, bool clean = false) {
    auto cfg = brokerConfig();
    cfg.client_id = id;
    cfg.clean_session = clean;
    hms::MqttClient c(cfg);
    c.subscribe(topic, [](const std::string&, const std::string&) {}, 1);
    REQUIRE(c.connect());
    std::this_thread::sleep_for(std::chrono::milliseconds(300));   // the SUBACK
    c.disconnect();
}

// Comes back as the same id, subscribed before connect, and counts what arrives.
size_t comeBack(const std::string& id, const std::string& topic, bool clean) {
    auto cfg = brokerConfig();
    cfg.client_id = id;
    cfg.clean_session = clean;
    hms::MqttClient c(cfg);
    Observer obs;
    c.subscribe(topic, [&](const std::string&, const std::string& p) { obs.add(p); }, 1);
    REQUIRE(c.connect());
    waitFor([&] { return obs.size() >= 3; }, std::chrono::seconds(3));
    const size_t n = obs.size();
    c.disconnect();
    return n;
}

void sendThree(const std::string& topic, bool exact_qos) {
    auto cfg = brokerConfig();
    cfg.client_id = topic + "_pub";
    cfg.publish_exact_qos = exact_qos;
    hms::MqttClient pub(cfg);
    REQUIRE(pub.connect());
    for (int i = 1; i <= 3; ++i) REQUIRE(pub.publish(topic, "m" + std::to_string(i), 1, false));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));   // the PUBACKs
    pub.disconnect();
}

std::string uniqueId(const char* base) {
    return std::string(base) + std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
}

}  // namespace

TEST_CASE("A persistent session gets the messages sent while it was away", "[mqtt][broker]") {
    if (env("HMS_MQTT_TEST_BROKER").empty()) SKIP("HMS_MQTT_TEST_BROKER not set");
    const std::string id = uniqueId("hms_shared_persist_");
    const std::string topic = id + "/inbox";
    registerAndLeave(id, topic);
    sendThree(topic, /*exact_qos=*/true);
    REQUIRE(comeBack(id, topic, /*clean=*/false) == 3);
    comeBack(id, topic, /*clean=*/true);   // ends the session on the broker
}

TEST_CASE("By default a non-retained publish is QoS 0 and not kept for an absent session",
          "[mqtt][broker]") {
    if (env("HMS_MQTT_TEST_BROKER").empty()) SKIP("HMS_MQTT_TEST_BROKER not set");
    const std::string id = uniqueId("hms_shared_qos0_");
    const std::string topic = id + "/inbox";
    registerAndLeave(id, topic);
    sendThree(topic, /*exact_qos=*/false);
    REQUIRE(comeBack(id, topic, /*clean=*/false) == 0);
    comeBack(id, topic, /*clean=*/true);
}

TEST_CASE("A default client's session ends when it disconnects", "[mqtt][broker]") {
    if (env("HMS_MQTT_TEST_BROKER").empty()) SKIP("HMS_MQTT_TEST_BROKER not set");
    const std::string id = uniqueId("hms_shared_clean_");
    const std::string topic = id + "/inbox";
    registerAndLeave(id, topic, /*clean=*/true);
    sendThree(topic, /*exact_qos=*/true);
    REQUIRE(comeBack(id, topic, /*clean=*/true) == 0);
}
