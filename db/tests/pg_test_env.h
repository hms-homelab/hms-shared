#pragma once

// Shared setup for the tests that need a real PostgreSQL.
//
// They run only when HMS_PG_TEST_HOST is set, with HMS_PG_TEST_PORT (5432),
// HMS_PG_TEST_USER, HMS_PG_TEST_PASSWORD and HMS_PG_TEST_DATABASE beside it,
// and SKIP() otherwise. The user must be a superuser of a THROWAWAY server:
// the tests drop and recreate the tables the library uses, and the pool tests
// create a login role of their own.

#include <catch2/catch_test_macros.hpp>

#include "db_pool.h"

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>

#include <pqxx/pqxx>

namespace pg_test {

inline std::string env(const char* name, const char* fallback = "") {
    const char* v = std::getenv(name);
    return (v && *v) ? v : fallback;
}

/// The test server, or nullopt when none is configured.
inline std::optional<hms::DbPool::Config> config() {
    if (env("HMS_PG_TEST_HOST").empty()) return std::nullopt;
    hms::DbPool::Config c;
    c.host = env("HMS_PG_TEST_HOST");
    c.port = std::stoi(env("HMS_PG_TEST_PORT", "5432"));
    c.user = env("HMS_PG_TEST_USER", "postgres");
    c.password = env("HMS_PG_TEST_PASSWORD");
    c.database = env("HMS_PG_TEST_DATABASE", "postgres");
    c.pool_size = 2;
    return c;
}

inline std::string connString(const hms::DbPool::Config& c) {
    return "host=" + c.host + " port=" + std::to_string(c.port) + " user=" + c.user +
           " password=" + c.password + " dbname=" + c.database;
}

/// Runs SQL on a connection of its own, outside any pool.
inline pqxx::result sql(const std::string& statement) {
    pqxx::connection conn(connString(*config()));
    pqxx::work txn(conn);
    auto r = txn.exec(statement);
    txn.commit();
    return r;
}

/// True when the server can provide pgvector, which the semantic search and
/// embedding columns need.
inline bool hasVector() {
    return !sql("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").empty();
}

inline void dropSchema() {
    sql("DROP TABLE IF EXISTS detections, ai_vision_context, periodic_snapshots, "
        "detection_events CASCADE");
}

/// The four tables the library reads and writes, empty. The embedding
/// columns exist only when pgvector does.
inline void createSchema() {
    dropSchema();
    const bool vec = hasVector();
    if (vec) sql("CREATE EXTENSION IF NOT EXISTS vector");
    const std::string emb = vec ? ", context_embedding vector" : "";
    const std::string tsv =
        ", context_tsv tsvector GENERATED ALWAYS AS "
        "(to_tsvector('english', coalesce(context_text, ''))) STORED";
    sql(R"(
        CREATE TABLE detection_events (
            event_id TEXT PRIMARY KEY,
            camera_id TEXT NOT NULL,
            camera_name TEXT,
            started_at TIMESTAMP,
            ended_at TIMESTAMP,
            duration_seconds DOUBLE PRECISION,
            total_detections INTEGER,
            status TEXT,
            recording_url TEXT,
            snapshot_url TEXT
        ))");
    sql(R"(
        CREATE TABLE detections (
            id SERIAL PRIMARY KEY,
            event_id TEXT REFERENCES detection_events(event_id),
            class_name TEXT,
            confidence DOUBLE PRECISION,
            bbox_x1 INTEGER, bbox_y1 INTEGER, bbox_x2 INTEGER, bbox_y2 INTEGER,
            frame_number INTEGER,
            detected_at TIMESTAMP
        ))");
    sql(R"(
        CREATE TABLE ai_vision_context (
            id SERIAL PRIMARY KEY,
            event_id TEXT,
            camera_id TEXT,
            context_text TEXT,
            source_model TEXT,
            prompt_used TEXT,
            detected_classes TEXT[],
            response_time_seconds DOUBLE PRECISION,
            is_valid BOOLEAN,
            analyzed_at TIMESTAMP)" + emb + tsv + ")");
    sql(R"(
        CREATE TABLE periodic_snapshots (
            id SERIAL PRIMARY KEY,
            camera_id TEXT,
            captured_at TIMESTAMP,
            snapshot_filename TEXT,
            thumbnail_filename TEXT,
            context_text TEXT,
            source_model TEXT,
            is_valid BOOLEAN)" + emb + tsv + ")");
}

/// A pool on the test server, or SKIP() when there is none.
inline std::unique_ptr<hms::DbPool> poolOrSkip(int size = 2) {
    auto c = config();
    if (!c) SKIP("HMS_PG_TEST_HOST not set: no PostgreSQL to test against");
    c->pool_size = size;
    return std::make_unique<hms::DbPool>(*c);
}

}  // namespace pg_test
