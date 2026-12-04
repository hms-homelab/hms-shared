#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "event_logger.h"
#include "pg_test_env.h"

using hms::EventLogger;
using Catch::Matchers::WithinAbs;

TEST_CASE("EventLogger records an event from start to completion", "[db][event_logger][pg]") {
    auto pool = pg_test::poolOrSkip();
    pg_test::createSchema();

    EventLogger::create_event(*pool, "ev-1", "front_door", "ev-1.mp4", "ev-1.jpg");
    auto started = pg_test::sql(
        "SELECT camera_id, camera_name, status, recording_url, snapshot_url, "
        "started_at IS NOT NULL, ended_at IS NULL FROM detection_events WHERE event_id = 'ev-1'");
    REQUIRE(started.size() == 1);
    REQUIRE(started[0][0].as<std::string>() == "front_door");
    REQUIRE(started[0][1].as<std::string>() == "front_door");   // the name starts as the id
    REQUIRE(started[0][2].as<std::string>() == "recording");
    REQUIRE(started[0][3].as<std::string>() == "ev-1.mp4");
    REQUIRE(started[0][4].as<std::string>() == "ev-1.jpg");
    REQUIRE(started[0][5].as<bool>());
    REQUIRE(started[0][6].as<bool>());

    EventLogger::complete_event(*pool, "ev-1", 12.5, 300, 7);
    auto done = pg_test::sql(
        "SELECT status, duration_seconds, total_detections, ended_at IS NOT NULL "
        "FROM detection_events WHERE event_id = 'ev-1'");
    REQUIRE(done[0][0].as<std::string>() == "completed");
    REQUIRE_THAT(done[0][1].as<double>(), WithinAbs(12.5, 1e-9));
    REQUIRE(done[0][2].as<int>() == 7);
    REQUIRE(done[0][3].as<bool>());
}

TEST_CASE("EventLogger writes every detection with its box truncated to whole pixels",
          "[db][event_logger][pg]") {
    auto pool = pg_test::poolOrSkip();
    pg_test::createSchema();
    EventLogger::create_event(*pool, "ev-2", "yard", "r.mp4", "s.jpg");

    EventLogger::log_detections(*pool, "ev-2", {
        {"person", 0.91f, 10.9f, 20.2f, 110.5f, 220.7f},
        {"dog", 0.55f, 1.0f, 2.0f, 3.0f, 4.0f},
    });
    auto rows = pg_test::sql(
        "SELECT class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, detected_at IS NOT NULL "
        "FROM detections WHERE event_id = 'ev-2' ORDER BY id");
    REQUIRE(rows.size() == 2);
    REQUIRE(rows[0][0].as<std::string>() == "person");
    REQUIRE_THAT(rows[0][1].as<double>(), WithinAbs(0.91, 1e-6));
    REQUIRE(rows[0][2].as<int>() == 10);
    REQUIRE(rows[0][3].as<int>() == 20);
    REQUIRE(rows[0][4].as<int>() == 110);
    REQUIRE(rows[0][5].as<int>() == 220);
    REQUIRE(rows[0][6].as<bool>());
    REQUIRE(rows[1][0].as<std::string>() == "dog");

    // Nothing to log: no transaction, nothing written.
    EventLogger::log_detections(*pool, "ev-2", {});
    REQUIRE(pg_test::sql("SELECT count(*) FROM detections")[0][0].as<int>() == 2);
}

TEST_CASE("EventLogger stores the AI context with its classes as a text array",
          "[db][event_logger][pg]") {
    auto pool = pg_test::poolOrSkip();
    pg_test::createSchema();

    EventLogger::AiVisionRecord rec;
    rec.context_text = "A person is carrying a box.";
    rec.detected_classes = {"person", "car"};
    rec.prompt_used = "Describe the person.";
    rec.response_time_seconds = 1.25;
    rec.is_valid = false;
    EventLogger::log_ai_context(*pool, "ev-3", "front_door", rec);

    auto rows = pg_test::sql(
        "SELECT camera_id, context_text, source_model, prompt_used, detected_classes[1], "
        "detected_classes[2], array_length(detected_classes, 1), response_time_seconds, is_valid, "
        "analyzed_at IS NOT NULL FROM ai_vision_context WHERE event_id = 'ev-3'");
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0][0].as<std::string>() == "front_door");
    REQUIRE(rows[0][1].as<std::string>() == "A person is carrying a box.");
    REQUIRE(rows[0][2].as<std::string>() == "llava:7b");   // the record's default model
    REQUIRE(rows[0][3].as<std::string>() == "Describe the person.");
    REQUIRE(rows[0][4].as<std::string>() == "person");
    REQUIRE(rows[0][5].as<std::string>() == "car");
    REQUIRE(rows[0][6].as<int>() == 2);
    REQUIRE_THAT(rows[0][7].as<double>(), WithinAbs(1.25, 1e-9));
    REQUIRE_FALSE(rows[0][8].as<bool>());
    REQUIRE(rows[0][9].as<bool>());

    // No classes: an empty array, not NULL.
    EventLogger::log_ai_context(*pool, "ev-4", "front_door", EventLogger::AiVisionRecord{});
    auto empty = pg_test::sql(
        "SELECT cardinality(detected_classes) FROM ai_vision_context WHERE event_id = 'ev-4'");
    REQUIRE(empty[0][0].as<int>() == 0);
}

TEST_CASE("EventLogger logs a database error and carries on", "[db][event_logger][pg]") {
    auto pool = pg_test::poolOrSkip();
    pg_test::dropSchema();   // every statement below fails: its table is gone

    REQUIRE_NOTHROW(EventLogger::create_event(*pool, "ev-x", "cam", "r", "s"));
    REQUIRE_NOTHROW(EventLogger::complete_event(*pool, "ev-x", 1.0, 1, 1));
    REQUIRE_NOTHROW(EventLogger::log_detections(*pool, "ev-x", {{"cat", 0.5f, 0, 0, 1, 1}}));
    REQUIRE_NOTHROW(EventLogger::log_ai_context(*pool, "ev-x", "cam", {}));

    // The pool is intact afterwards: every connection came back.
    REQUIRE(pool->stats().available_connections == pool->stats().total_connections);
}
