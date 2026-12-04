#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "config_manager.h"
#include <fstream>
#include <filesystem>

namespace fs = std::filesystem;

namespace {

// Helper to create a temporary config file
struct TempConfig {
    std::string path;

    TempConfig(const std::string& content) {
        // .string(): on Windows a path converts to a WIDE string only.
        path = (fs::temp_directory_path() / "test_config.yaml").string();
        std::ofstream f(path);
        f << content;
    }

    ~TempConfig() {
        fs::remove(path);
    }
};

} // anonymous namespace

TEST_CASE("ConfigManager loads camera configuration", "[config]") {
    TempConfig cfg(R"(
cameras:
  patio:
    name: "Patio"
    rtsp_url: "rtsp://admin:pass@192.168.1.100:554/stream"
    enabled: true
    classes: [person, dog, cat]
    confidence_threshold: 0.6
    immediate_notification_confidence: 0.75
  front_door:
    name: "Front Door"
    rtsp_url: "rtsp://admin:pass@192.168.1.101:554/stream"
    enabled: false
)");

    auto config = hms::ConfigManager::load(cfg.path);

    REQUIRE(config.cameras.size() == 2);

    SECTION("Camera properties are parsed correctly") {
        auto& patio = config.cameras.at("patio");
        CHECK(patio.name == "Patio");
        CHECK(patio.rtsp_url == "rtsp://admin:pass@192.168.1.100:554/stream");
        CHECK(patio.enabled == true);
        CHECK(patio.classes.size() == 3);
        CHECK(patio.classes[0] == "person");
        CHECK(patio.classes[1] == "dog");
        CHECK(patio.classes[2] == "cat");
        CHECK(patio.confidence_threshold == 0.6);
        CHECK(patio.immediate_notification_confidence == 0.75);
    }

    SECTION("Disabled camera is loaded") {
        auto& front = config.cameras.at("front_door");
        CHECK(front.enabled == false);
    }
}

TEST_CASE("ConfigManager uses defaults for missing sections", "[config]") {
    TempConfig cfg(R"(
cameras:
  test:
    name: "Test"
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.buffer.preroll_seconds == 5);
    CHECK(config.buffer.fps == 15);
    CHECK(config.detection.confidence_threshold == 0.5);
    CHECK(config.mqtt.port == 1883);
    CHECK(config.api.port == 8000);
    CHECK(config.database.port == 5432);
    CHECK(config.timeline.port == 8080);
    CHECK(config.logging.level == "info");
}

TEST_CASE("ConfigManager loads database settings", "[config]") {
    TempConfig cfg(R"(
cameras: {}
database:
  host: "10.0.0.1"
  port: 5433
  user: "testuser"
  password: "testpass"
  database: "testdb"
  pool_size: 8
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.database.host == "10.0.0.1");
    CHECK(config.database.port == 5433);
    CHECK(config.database.user == "testuser");
    CHECK(config.database.password == "testpass");
    CHECK(config.database.database == "testdb");
    CHECK(config.database.pool_size == 8);
}

TEST_CASE("ConfigManager loads timeline settings", "[config]") {
    TempConfig cfg(R"(
cameras: {}
timeline:
  host: "127.0.0.1"
  port: 9090
  static_files_path: "/var/www/html"
  events_dir: "/data/events"
  snapshots_dir: "/data/snapshots"
  detection_service_url: "http://detect:8000"
  cors_origins:
    - "http://localhost:4200"
    - "http://localhost:3000"
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.timeline.host == "127.0.0.1");
    CHECK(config.timeline.port == 9090);
    CHECK(config.timeline.static_files_path == "/var/www/html");
    CHECK(config.timeline.events_dir == "/data/events");
    CHECK(config.timeline.snapshots_dir == "/data/snapshots");
    CHECK(config.timeline.detection_service_url == "http://detect:8000");
    REQUIRE(config.timeline.cors_origins.size() == 2);
    CHECK(config.timeline.cors_origins[0] == "http://localhost:4200");
    CHECK(config.timeline.cors_origins[1] == "http://localhost:3000");
}

TEST_CASE("ConfigManager singleton get() works after load()", "[config]") {
    TempConfig cfg(R"(
cameras:
  test:
    name: "Test Camera"
)");

    hms::ConfigManager::load(cfg.path);
    const auto& config = hms::ConfigManager::get();

    CHECK(config.cameras.count("test") == 1);
    CHECK(config.cameras.at("test").name == "Test Camera");
}

TEST_CASE("ConfigManager loads llava settings", "[config]") {
    TempConfig cfg(R"(
cameras: {}
llava:
  enabled: true
  endpoint: "http://10.0.0.5:11434"
  model: "llava:13b"
  max_words: 20
  timeout_seconds: 90
  default_prompt: "Custom default: {class} in {max_words} words."
  prompts:
    patio: "Patio prompt for {class}."
    front_door: "Front door sees a {class}."
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.llava.enabled == true);
    CHECK(config.llava.endpoint == "http://10.0.0.5:11434");
    CHECK(config.llava.model == "llava:13b");
    CHECK(config.llava.max_words == 20);
    CHECK(config.llava.timeout_seconds == 90);
    CHECK(config.llava.default_prompt == "Custom default: {class} in {max_words} words.");

    REQUIRE(config.llava.prompts.size() == 2);
    CHECK(config.llava.prompts.at("patio") == "Patio prompt for {class}.");
    CHECK(config.llava.prompts.at("front_door") == "Front door sees a {class}.");
}

TEST_CASE("ConfigManager llava defaults when section missing", "[config]") {
    TempConfig cfg(R"(
cameras: {}
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.llava.enabled == false);
    CHECK(config.llava.model == "llava:7b");
    CHECK(config.llava.max_words == 15);
    CHECK(config.llava.timeout_seconds == 60);
    CHECK(config.llava.prompts.empty());
}

TEST_CASE("ConfigManager llava prompts map is camera-specific", "[config]") {
    TempConfig cfg(R"(
cameras: {}
llava:
  enabled: true
  prompts:
    default: "Default: {class}"
    patio: "Patio: {class}"
    side_window: "Side: {class}"
)");

    auto config = hms::ConfigManager::load(cfg.path);

    REQUIRE(config.llava.prompts.size() == 3);
    CHECK(config.llava.prompts.count("default") == 1);
    CHECK(config.llava.prompts.count("patio") == 1);
    CHECK(config.llava.prompts.count("side_window") == 1);
}

TEST_CASE("ConfigManager parses gpu_enabled true", "[config]") {
    TempConfig cfg(R"(
cameras: {}
detection:
  gpu_enabled: true
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.detection.gpu_enabled == true);
}

TEST_CASE("ConfigManager gpu_enabled defaults to false", "[config]") {
    TempConfig cfg(R"(
cameras: {}
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.detection.gpu_enabled == false);
}

TEST_CASE("ConfigManager throws on invalid file", "[config]") {
    REQUIRE_THROWS_AS(
        hms::ConfigManager::load("/nonexistent/path.yaml"),
        std::runtime_error
    );
}

// ────────────────────────────────────────────────────────────────────
// Periodic Snapshots + Search config tests
// ────────────────────────────────────────────────────────────────────

TEST_CASE("ConfigManager loads periodic_snapshot_interval", "[config]") {
    TempConfig cfg(R"(
cameras:
  patio:
    name: "Patio"
    periodic_snapshot_interval: 300
  front_door:
    name: "Front Door"
    periodic_snapshot_interval: 600
  side_window:
    name: "Side Window"
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.cameras.at("patio").periodic_snapshot_interval == 300);
    CHECK(config.cameras.at("front_door").periodic_snapshot_interval == 600);
    // Default when not specified
    CHECK(config.cameras.at("side_window").periodic_snapshot_interval == 0);
}

TEST_CASE("ConfigManager periodic_snapshot_interval defaults to 0 (disabled)", "[config]") {
    TempConfig cfg(R"(
cameras:
  test:
    name: "Test"
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.cameras.at("test").periodic_snapshot_interval == 0);
}

TEST_CASE("ConfigManager loads ollama_url in timeline section", "[config]") {
    TempConfig cfg(R"(
cameras: {}
timeline:
  ollama_url: "http://10.0.0.5:11434"
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.timeline.ollama_url == "http://10.0.0.5:11434");
}

TEST_CASE("ConfigManager ollama_url defaults to localhost", "[config]") {
    TempConfig cfg(R"(
cameras: {}
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.timeline.ollama_url == "http://localhost:11434");
}

TEST_CASE("ConfigManager loads both periodic and timeline config together", "[config]") {
    TempConfig cfg(R"(
cameras:
  patio:
    name: "Patio"
    enabled: true
    periodic_snapshot_interval: 300
timeline:
  ollama_url: "http://nvr:11434"
  port: 8080
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.cameras.at("patio").periodic_snapshot_interval == 300);
    CHECK(config.timeline.ollama_url == "http://nvr:11434");
    CHECK(config.timeline.port == 8080);
}

TEST_CASE("ConfigManager loads buffer, mqtt, api and logging settings", "[config]") {
    TempConfig cfg(R"(
buffer:
  preroll_seconds: 8
  fps: 10
  max_buffer_size_mb: 120
mqtt:
  broker: "mqtt.example"
  port: 8883
  username: "svc"
  password: "pw"
  topic_prefix: "cams"
  qos: 2
api:
  host: "127.0.0.1"
  port: 9000
  workers: 3
logging:
  level: "debug"
  file: "logs/test.log"
  max_bytes: 2048
  backup_count: 2
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.buffer.preroll_seconds == 8);
    CHECK(config.buffer.fps == 10);
    CHECK(config.buffer.max_buffer_size_mb == 120);
    CHECK(config.mqtt.broker == "mqtt.example");
    CHECK(config.mqtt.port == 8883);
    CHECK(config.mqtt.username == "svc");
    CHECK(config.mqtt.password == "pw");
    CHECK(config.mqtt.topic_prefix == "cams");
    CHECK(config.mqtt.qos == 2);
    CHECK(config.api.host == "127.0.0.1");
    CHECK(config.api.port == 9000);
    CHECK(config.api.workers == 3);
    CHECK(config.logging.level == "debug");
    CHECK(config.logging.file == "logs/test.log");
    CHECK(config.logging.max_bytes == 2048);
    CHECK(config.logging.backup_count == 2);
}

TEST_CASE("ConfigManager fills an empty section with its defaults", "[config]") {
    TempConfig cfg(R"(
buffer: {}
mqtt: {}
api: {}
logging: {}
)");

    auto config = hms::ConfigManager::load(cfg.path);

    CHECK(config.buffer.preroll_seconds == 5);
    CHECK(config.buffer.fps == 15);
    CHECK(config.mqtt.broker == "localhost");
    CHECK(config.mqtt.port == 1883);
    CHECK(config.mqtt.username.empty());
    CHECK(config.mqtt.topic_prefix == "yolo_detection");
    CHECK(config.mqtt.qos == 1);
    CHECK(config.api.host == "0.0.0.0");
    CHECK(config.api.port == 8000);
    CHECK(config.logging.level == "info");
    CHECK(config.logging.max_bytes == 10485760);
    CHECK(config.logging.backup_count == 5);
}

TEST_CASE("ConfigManager loads periodic_vision settings and its per-camera prompts", "[config]") {
    TempConfig cfg(R"(
llava:
  endpoint: "http://vision:8098"
  default_prompt: "Describe the {class}."
periodic_vision:
  enabled: true
  provider: "openai"
  endpoint: "http://small:11434"
  model: "tiny-vision"
  api_key: "test-key"
  max_words: 12
  timeout_seconds: 9
  temperature: 0.1
  max_tokens: 64
  prompts:
    patio: "What is on the patio?"
  default_prompt: "Describe the scene."
)");

    auto config = hms::ConfigManager::load(cfg.path);
    const auto& pv = config.periodic_vision;

    CHECK(config.llava.default_prompt == "Describe the {class}.");
    CHECK(pv.enabled);
    CHECK(pv.provider == "openai");
    CHECK(pv.endpoint == "http://small:11434");
    CHECK(pv.model == "tiny-vision");
    CHECK(pv.api_key == "test-key");
    CHECK(pv.max_words == 12);
    CHECK(pv.timeout_seconds == 9);
    CHECK(pv.temperature == 0.1);
    CHECK(pv.max_tokens == 64);
    CHECK(pv.prompts.at("patio") == "What is on the patio?");
    CHECK(pv.default_prompt == "Describe the scene.");
}

TEST_CASE("ConfigManager periodic_vision defaults to the llava endpoint and a small model",
          "[config]") {
    TempConfig cfg(R"(
llava:
  endpoint: "http://vision:8098"
periodic_vision:
  enabled: true
)");

    auto config = hms::ConfigManager::load(cfg.path);
    const auto& pv = config.periodic_vision;

    CHECK(pv.endpoint == "http://vision:8098");
    CHECK(pv.provider == "ollama");
    CHECK(pv.model == "moondream:1.8b-v2-q4_K_M");
    CHECK(pv.max_words == 20);
    CHECK(pv.timeout_seconds == 30);
    CHECK(pv.prompts.empty());
    CHECK_THAT(pv.default_prompt, Catch::Matchers::StartsWith("In 20 words or less"));
}

TEST_CASE("ConfigManager reload replaces what get() returns", "[config]") {
    {
        TempConfig first("api:\n  port: 1111\n");
        hms::ConfigManager::load(first.path);
    }
    REQUIRE(hms::ConfigManager::get().api.port == 1111);

    TempConfig second("api:\n  port: 2222\n");
    hms::ConfigManager::reload(second.path);
    REQUIRE(hms::ConfigManager::get().api.port == 2222);

    // A file that is no longer there leaves the last good config in place.
    REQUIRE_THROWS_AS(hms::ConfigManager::reload("/nonexistent/path.yaml"), std::runtime_error);
    REQUIRE(hms::ConfigManager::get().api.port == 2222);
}
