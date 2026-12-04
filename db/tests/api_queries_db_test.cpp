// api_queries against a real PostgreSQL: the SQL each query builds, and what
// it makes of the rows that come back. Skipped without HMS_PG_TEST_HOST.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "api_queries.h"
#include "config_manager.h"
#include "pg_test_env.h"

using namespace hms;
using Catch::Matchers::WithinAbs;

namespace {

// Two cameras over two days:
//   front_door  e1 2026-01-02 10:15  completed  person x2, car    "package" context
//   front_door  e2 2026-01-02 10:45  completed  no detections
//   back_yard   e3 2026-01-02 22:00  completed  dog                "fox" context
//   front_door  e4 2026-01-03 01:00  recording  (still open)
// and three periodic snapshots, one of them invalid.
void seed() {
    pg_test::createSchema();
    pg_test::sql(R"(
        INSERT INTO detection_events (event_id, camera_id, camera_name, started_at, ended_at,
                                      duration_seconds, total_detections, status,
                                      recording_url, snapshot_url) VALUES
        ('e1', 'front_door', 'Front Door', '2026-01-02 10:15:00', '2026-01-02 10:15:30.5',
         30.5, 3, 'completed', 'e1.mp4', 'e1.jpg'),
        ('e2', 'front_door', 'Front Door', '2026-01-02 10:45:00', '2026-01-02 10:46:00',
         60, 4, 'completed', 'e2.mp4', NULL),
        ('e3', 'back_yard', 'Back Yard', '2026-01-02 22:00:00', '2026-01-02 22:00:10',
         10, 1, 'completed', 'e3.mp4', 'e3.jpg'),
        ('e4', 'front_door', 'Front Door', '2026-01-03 01:00:00', NULL,
         NULL, NULL, 'recording', 'e4.mp4', NULL)
    )");
    pg_test::sql(R"(
        INSERT INTO detections (event_id, class_name, confidence, bbox_x1, bbox_y1, bbox_x2,
                                bbox_y2, frame_number, detected_at) VALUES
        ('e1', 'person', 0.62, 1, 2, 3, 4, 2, '2026-01-02 10:15:02'),
        ('e1', 'person', 0.88, 5, 6, 7, 8, 1, '2026-01-02 10:15:01'),
        ('e1', 'car',    0.71, 9, 9, 9, 9, 1, '2026-01-02 10:15:01'),
        ('e3', 'dog',    0.93, 0, 0, 5, 5, 0, NULL)
    )");
    const bool vec = pg_test::hasVector();
    pg_test::sql(std::string(R"(
        INSERT INTO ai_vision_context (event_id, camera_id, context_text, is_valid)" ) +
        (vec ? ", context_embedding" : "") + R"() VALUES
        ('e1', 'front_door', 'A person leaves a package at the door', true)" +
        (vec ? ", '[1,0,0]'" : "") + R"(),
        ('e3', 'back_yard', 'A fox crosses the lawn at night', true)" +
        (vec ? ", '[0,1,0]'" : "") + ")");
    pg_test::sql(std::string(R"(
        INSERT INTO periodic_snapshots (camera_id, captured_at, snapshot_filename,
                                        thumbnail_filename, context_text, source_model, is_valid)" ) +
        (vec ? ", context_embedding" : "") + R"() VALUES
        ('front_door', '2026-01-02 17:00:00', 'p1.jpg', 'p1_t.jpg', 'Snow covers the driveway at dusk', 'm', true)" +
        (vec ? ", '[0,0,1]'" : "") + R"(),
        ('front_door', '2026-01-02 18:00:00', 'p2.jpg', NULL, NULL, 'm', true)" +
        (vec ? ", NULL" : "") + R"(),
        ('front_door', '2026-01-02 19:00:00', 'p3.jpg', NULL, 'Snow again but blurred', 'm', false)" +
        (vec ? ", '[0,0,1]'" : "") + ")");
}

std::vector<std::string> ids(const json& events, const char* key = "event_id") {
    std::vector<std::string> out;
    for (const auto& e : events) out.push_back(e[key].get<std::string>());
    return out;
}

}  // namespace

// ── get_all_events ───────────────────────────────────────────────────────────

TEST_CASE("get_all_events lists events newest first with their detections folded in",
          "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    auto events = api_queries::get_all_events(*pool);
    REQUIRE(ids(events) == std::vector<std::string>{"e4", "e3", "e2", "e1"});

    const auto& e1 = events[3];
    REQUIRE(e1["camera_id"] == "front_door");
    REQUIRE(e1["camera_name"] == "Front Door");
    REQUIRE(e1["started_at"] == "2026-01-02T10:15:00");
    REQUIRE(e1["ended_at"] == "2026-01-02T10:15:30.5");
    REQUIRE_THAT(e1["duration_seconds"].get<double>(), WithinAbs(30.5, 1e-9));
    REQUIRE(e1["total_detections"] == 3);
    REQUIRE(e1["status"] == "completed");
    REQUIRE(e1["recording_url"] == "e1.mp4");
    REQUIRE(e1["detected_classes"] == "car, person");   // distinct, sorted
    REQUIRE_THAT(e1["max_confidence"].get<double>(), WithinAbs(0.88, 1e-9));
    REQUIRE(e1["ai_context"] == "A person leaves a package at the door");

    // An open event with no detections: nulls, not empty strings or zeros.
    const auto& e4 = events[0];
    REQUIRE(e4["ended_at"].is_null());
    REQUIRE(e4["duration_seconds"].is_null());
    REQUIRE(e4["total_detections"].is_null());
    REQUIRE(e4["snapshot_url"].is_null());
    REQUIRE(e4["detected_classes"].is_null());
    REQUIRE(e4["max_confidence"].is_null());
    REQUIRE(e4["ai_context"].is_null());
}

TEST_CASE("get_all_events filters by camera and date range and honours the limit",
          "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    REQUIRE(ids(api_queries::get_all_events(*pool, std::nullopt, std::nullopt, "back_yard")) ==
            std::vector<std::string>{"e3"});
    REQUIRE(ids(api_queries::get_all_events(*pool, "2026-01-02T10:30:00", "2026-01-03")) ==
            std::vector<std::string>{"e3", "e2"});
    REQUIRE(ids(api_queries::get_all_events(*pool, "2026-01-02", "2026-01-03", "front_door")) ==
            std::vector<std::string>{"e2", "e1"});
    REQUIRE(ids(api_queries::get_all_events(*pool, std::nullopt, std::nullopt, std::nullopt, 1)) ==
            std::vector<std::string>{"e4"});
    // Filter values are quoted, not pasted: a quote in one is just a character.
    REQUIRE(api_queries::get_all_events(*pool, std::nullopt, std::nullopt, "x' OR '1'='1").empty());
}

// ── get_event_detail ─────────────────────────────────────────────────────────

TEST_CASE("get_event_detail returns the event and its detections in frame order",
          "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    auto d = api_queries::get_event_detail(*pool, "e1");
    REQUIRE(d["event"]["event_id"] == "e1");
    REQUIRE(d["event"]["ai_context"] == "A person leaves a package at the door");
    REQUIRE(d["event"]["ended_at"] == "2026-01-02T10:15:30.5");
    const auto& dets = d["detections"];
    REQUIRE(dets.size() == 3);
    // Frame 1 first, highest confidence first within it.
    REQUIRE(dets[0]["class_name"] == "person");
    REQUIRE_THAT(dets[0]["confidence"].get<double>(), WithinAbs(0.88, 1e-9));
    REQUIRE(dets[1]["class_name"] == "car");
    REQUIRE(dets[2]["frame_number"] == 2);
    REQUIRE(dets[0]["bbox_x1"] == 5);
    REQUIRE(dets[0]["bbox_y2"] == 8);
    REQUIRE(dets[0]["detected_at"] == "2026-01-02T10:15:01");
    REQUIRE(dets[0]["detection_id"].is_number_integer());

    auto e3 = api_queries::get_event_detail(*pool, "e3");
    REQUIRE(e3["detections"][0]["detected_at"].is_null());

    auto e2 = api_queries::get_event_detail(*pool, "e2");
    REQUIRE(e2["detections"].empty());
    REQUIRE(e2["event"]["snapshot_url"].is_null());
    REQUIRE(e2["event"]["ai_context"].is_null());
}

TEST_CASE("get_event_detail of an unknown event is null", "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();
    REQUIRE(api_queries::get_event_detail(*pool, "nope").is_null());
}

// ── get_timeline_data ────────────────────────────────────────────────────────

TEST_CASE("get_timeline_data counts completed events per hour of the day", "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    auto t = api_queries::get_timeline_data(*pool, "front_door", "2026-01-02");
    REQUIRE(t["camera_id"] == "front_door");
    REQUIRE(t["date"] == "2026-01-02T00:00:00");
    REQUIRE(t["hours"].size() == 24);
    REQUIRE(t["hours"][10] == json{{"hour", 10}, {"event_count", 2}, {"total_detections", 7}});
    for (int h = 0; h < 24; ++h) {
        if (h == 10) continue;
        REQUIRE(t["hours"][h] == json{{"hour", h}, {"event_count", 0}, {"total_detections", 0}});
    }

    // e4 is the only front_door event on the 3rd, and it is still recording.
    auto next = api_queries::get_timeline_data(*pool, "front_door", "2026-01-03");
    REQUIRE(next["hours"][1]["event_count"] == 0);
}

TEST_CASE("get_timeline_data of a malformed date is an empty day without a query",
          "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();
    auto t = api_queries::get_timeline_data(*pool, "front_door", "yesterday");
    REQUIRE(t["date"] == "yesterday");
    REQUIRE(t["hours"].size() == 24);
    for (const auto& h : t["hours"]) REQUIRE(h["event_count"] == 0);
}

// ── cameras ──────────────────────────────────────────────────────────────────

TEST_CASE("get_camera_last_event is the newest start time, or nothing", "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();
    REQUIRE(api_queries::get_camera_last_event(*pool, "front_door") == "2026-01-03T01:00:00");
    REQUIRE(api_queries::get_camera_last_event(*pool, "back_yard") == "2026-01-02T22:00:00");
    REQUIRE_FALSE(api_queries::get_camera_last_event(*pool, "garage").has_value());
}

TEST_CASE("get_cameras_status lists the enabled configured cameras with their last event",
          "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    std::unordered_map<std::string, CameraConfig> cams;
    cams["front_door"] = CameraConfig{.id = "front_door", .name = "Porch"};
    cams["garage"] = CameraConfig{.id = "garage", .name = "Garage"};
    cams["attic"] = CameraConfig{.id = "attic", .name = "Attic", .enabled = false};

    auto status = api_queries::get_cameras_status(*pool, cams);
    REQUIRE(status.size() == 2);
    for (const auto& c : status) {
        REQUIRE(c["connected"] == true);
        REQUIRE(c["buffer_size"] == 0);
        if (c["id"] == "front_door") {
            REQUIRE(c["name"] == "Porch");
            REQUIRE(c["last_event_time"] == "2026-01-03T01:00:00");
        } else {
            REQUIRE(c["id"] == "garage");
            REQUIRE(c["last_event_time"].is_null());
        }
    }
}

TEST_CASE("get_cameras_status with no cameras configured finds them in the database",
          "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    auto status = api_queries::get_cameras_status(*pool, {});
    REQUIRE(status.size() == 2);
    REQUIRE(status[0]["id"] == "back_yard");
    REQUIRE(status[0]["name"] == "Back Yard");   // snake_case becomes Title Case
    REQUIRE(status[0]["last_event_time"] == "2026-01-02T22:00:00");
    REQUIRE(status[1]["id"] == "front_door");
    REQUIRE(status[1]["name"] == "Front Door");
}

// ── search ───────────────────────────────────────────────────────────────────

TEST_CASE("search_events_fts finds events and valid snapshots by their words", "[db][search][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    api_queries::SearchParams p;
    p.query = "package";
    auto r = api_queries::search_events_fts(*pool, p);
    REQUIRE(r["search_mode"] == "fts");
    REQUIRE(r["query"] == "package");
    REQUIRE(r["count"] == 1);
    const auto& hit = r["events"][0];
    REQUIRE(hit["type"] == "event");
    REQUIRE(hit["id"] == "e1");
    REQUIRE(hit["timestamp"] == "2026-01-02T10:15:00");
    REQUIRE(hit["detected_classes"] == "car, person");
    REQUIRE(hit["total_detections"] == 3);
    REQUIRE(hit["rank"].get<double>() > 0);

    // Only the valid snapshot matches; an invalid one never shows.
    p.query = "snow";
    r = api_queries::search_events_fts(*pool, p);
    REQUIRE(r["count"] == 1);
    REQUIRE(r["events"][0]["type"] == "snapshot");
    REQUIRE(r["events"][0]["snapshot_url"] == "p1.jpg");
    REQUIRE(r["events"][0]["recording_url"].is_null());
    REQUIRE(r["events"][0]["duration_seconds"].is_null());
    REQUIRE(r["events"][0]["timestamp"] == "2026-01-02T17:00:00");

    // Several words must all match.
    p.query = "person door";
    REQUIRE(api_queries::search_events_fts(*pool, p)["count"] == 1);
    p.query = "person lawn";
    REQUIRE(api_queries::search_events_fts(*pool, p)["count"] == 0);
}

TEST_CASE("search_events_fts applies the camera, date and class filters", "[db][search][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    api_queries::SearchParams p;
    p.query = "fox";
    REQUIRE(api_queries::search_events_fts(*pool, p)["count"] == 1);

    p.camera_id = "front_door";
    REQUIRE(api_queries::search_events_fts(*pool, p)["count"] == 0);
    p.camera_id = "back_yard";
    p.start_date = "2026-01-02";
    p.end_date = "2026-01-03";
    REQUIRE(api_queries::search_events_fts(*pool, p)["count"] == 1);
    p.end_date = "2026-01-02T12:00:00";
    REQUIRE(api_queries::search_events_fts(*pool, p)["count"] == 0);

    api_queries::SearchParams c;
    c.query = "package";
    c.class_filter = {"dog", "person"};
    REQUIRE(api_queries::search_events_fts(*pool, c)["count"] == 1);
    c.class_filter = {"dog"};
    REQUIRE(api_queries::search_events_fts(*pool, c)["count"] == 0);

    // The snapshot half takes the camera and date filters too.
    api_queries::SearchParams s;
    s.query = "snow";
    s.camera_id = "front_door";
    s.start_date = "2026-01-02T16:00:00";
    s.end_date = "2026-01-02T18:00:00";
    REQUIRE(api_queries::search_events_fts(*pool, s)["count"] == 1);
    s.start_date = "2026-01-02T17:30:00";
    REQUIRE(api_queries::search_events_fts(*pool, s)["count"] == 0);

    // The query is plain words, never tsquery syntax: "|" is not an OR, so
    // these three words must all match, and no text holds all three.
    api_queries::SearchParams ops;
    ops.query = "snow | fox | package";
    REQUIRE(api_queries::search_events_fts(*pool, ops)["count"] == 0);
}

TEST_CASE("search_events_semantic ranks events and snapshots by cosine similarity",
          "[db][search][pg]") {
    auto pool = pg_test::poolOrSkip();
    if (!pg_test::hasVector()) SKIP("pgvector is not available on the test server");
    seed();

    api_queries::SearchParams p;
    p.query = "winter";
    auto r = api_queries::search_events_semantic(*pool, p, {0.1f, 0.0f, 0.9f});
    REQUIRE(r["search_mode"] == "semantic");
    REQUIRE(r["query"] == "winter");
    // Both events and the one valid snapshot with an embedding.
    REQUIRE(r["count"] == 3);
    REQUIRE(r["events"][0]["type"] == "snapshot");
    REQUIRE(r["events"][0]["ai_context"] == "Snow covers the driveway at dusk");
    REQUIRE(r["events"][1]["id"] == "e1");
    REQUIRE(r["events"][0]["similarity"].get<double>() > r["events"][1]["similarity"].get<double>());
    REQUIRE(r["events"][2]["similarity"].get<double>() < 0.01);

    p.limit = 1;
    REQUIRE(api_queries::search_events_semantic(*pool, p, {0.0f, 1.0f, 0.0f})["events"][0]["id"] == "e3");

    api_queries::SearchParams f;
    f.camera_id = "front_door";
    f.start_date = "2026-01-02";
    f.end_date = "2026-01-02T12:00:00";
    auto filtered = api_queries::search_events_semantic(*pool, f, {0.0f, 0.0f, 1.0f});
    REQUIRE(ids(filtered["events"], "id") == std::vector<std::string>{"e1"});
}

TEST_CASE("search_events_semantic with a vector of the wrong size is an empty result",
          "[db][search][pg]") {
    auto pool = pg_test::poolOrSkip();
    if (!pg_test::hasVector()) SKIP("pgvector is not available on the test server");
    seed();
    api_queries::SearchParams p;
    p.query = "q";
    auto r = api_queries::search_events_semantic(*pool, p, {1.0f, 2.0f});
    REQUIRE(r["count"] == 0);
    REQUIRE(r["events"].empty());
    REQUIRE(r["search_mode"] == "semantic");
}

// ── periodic snapshots ───────────────────────────────────────────────────────

TEST_CASE("get_periodic_snapshots lists a day's valid snapshots newest first", "[db][search][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();

    auto s = api_queries::get_periodic_snapshots(*pool, "front_door", "2026-01-02");
    REQUIRE(s.size() == 2);
    REQUIRE(s[0]["snapshot_url"] == "p2.jpg");
    REQUIRE(s[0]["thumbnail_url"].is_null());
    REQUIRE(s[0]["ai_context"].is_null());
    REQUIRE(s[1]["type"] == "snapshot");
    REQUIRE(s[1]["snapshot_id"].is_number_integer());
    REQUIRE(s[1]["camera_id"] == "front_door");
    REQUIRE(s[1]["captured_at"] == "2026-01-02T17:00:00");
    REQUIRE(s[1]["thumbnail_url"] == "p1_t.jpg");
    REQUIRE(s[1]["is_valid"] == true);

    REQUIRE(api_queries::get_periodic_snapshots(*pool, "front_door", "2026-01-03").empty());
    REQUIRE(api_queries::get_periodic_snapshots(*pool, "front_door", "not-a-date").empty());
}

TEST_CASE("insert_periodic_snapshot stores a snapshot with or without an embedding",
          "[db][search][pg]") {
    auto pool = pg_test::poolOrSkip();
    seed();
    const bool vec = pg_test::hasVector();

    api_queries::insert_periodic_snapshot(*pool, "yard", "y1.jpg", "y1_t.jpg", "Rain on the patio",
                                          {}, "moondream", true);
    if (vec) {
        api_queries::insert_periodic_snapshot(*pool, "yard", "y2.jpg", "y2_t.jpg", "Sun",
                                              {0.5f, 0.25f, 1.0f}, "moondream", false);
    }

    auto rows = pg_test::sql(std::string(
        "SELECT snapshot_filename, thumbnail_filename, context_text, source_model, is_valid, "
        "captured_at IS NOT NULL") + (vec ? ", context_embedding::text" : "") +
        " FROM periodic_snapshots WHERE camera_id = 'yard' ORDER BY id");
    REQUIRE(rows.size() == (vec ? 2 : 1));
    REQUIRE(rows[0][0].as<std::string>() == "y1.jpg");
    REQUIRE(rows[0][1].as<std::string>() == "y1_t.jpg");
    REQUIRE(rows[0][2].as<std::string>() == "Rain on the patio");
    REQUIRE(rows[0][3].as<std::string>() == "moondream");
    REQUIRE(rows[0][4].as<bool>());
    REQUIRE(rows[0][5].as<bool>());
    if (vec) {
        REQUIRE(rows[0][6].is_null());
        REQUIRE(rows[1][6].as<std::string>() == "[0.5,0.25,1]");
        REQUIRE_FALSE(rows[1][4].as<bool>());
    }
}

// ── errors ───────────────────────────────────────────────────────────────────

TEST_CASE("Every query answers its empty shape when the database fails", "[db][queries][pg]") {
    auto pool = pg_test::poolOrSkip();
    pg_test::dropSchema();   // every statement now fails: its tables are gone

    REQUIRE(api_queries::get_all_events(*pool) == json::array());
    REQUIRE(api_queries::get_event_detail(*pool, "e1").is_null());

    auto t = api_queries::get_timeline_data(*pool, "front_door", "2026-01-02");
    REQUIRE(t["date"] == "2026-01-02");
    REQUIRE(t["hours"].size() == 24);

    REQUIRE_FALSE(api_queries::get_camera_last_event(*pool, "front_door").has_value());
    REQUIRE(api_queries::get_cameras_status(*pool, {}) == json::array());

    api_queries::SearchParams p;
    p.query = "x";
    auto fts = api_queries::search_events_fts(*pool, p);
    REQUIRE(fts == json{{"events", json::array()}, {"count", 0}, {"search_mode", "fts"}, {"query", "x"}});
    auto sem = api_queries::search_events_semantic(*pool, p, {1.0f});
    REQUIRE(sem["count"] == 0);
    REQUIRE(sem["search_mode"] == "semantic");

    REQUIRE(api_queries::get_periodic_snapshots(*pool, "front_door", "2026-01-02") == json::array());
    REQUIRE_NOTHROW(api_queries::insert_periodic_snapshot(*pool, "c", "s", "t", "x", {1.0f}, "m", true));
    REQUIRE_NOTHROW(api_queries::insert_periodic_snapshot(*pool, "c", "s", "t", "x", {}, "m", true));

    REQUIRE(pool->stats().available_connections == pool->stats().total_connections);
}
