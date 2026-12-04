#include <catch2/catch_test_macros.hpp>

#include "db_pool.h"
#include "pg_test_env.h"

#include <chrono>
#include <stdexcept>
#include <thread>

using hms::DbPool;

namespace {

// A login role of its own, so a test can cap its connections or lock it out
// without touching the user the other tests run as.
constexpr const char* kRole = "hms_shared_pool_test";
constexpr const char* kRolePassword = "pool-test-pw";

DbPool::Config limitedRoleConfig(int pool_size) {
    auto c = *pg_test::config();
    c.user = kRole;
    c.password = kRolePassword;
    c.pool_size = pool_size;
    return c;
}

void resetRole(int connection_limit) {
    pg_test::sql(std::string("DROP ROLE IF EXISTS ") + kRole);
    pg_test::sql(std::string("CREATE ROLE ") + kRole + " LOGIN PASSWORD '" + kRolePassword +
                 "' CONNECTION LIMIT " + std::to_string(connection_limit));
}

int backendPid(DbPool::ConnectionGuard& g) {
    pqxx::nontransaction ntx(*g);
    return ntx.exec("SELECT pg_backend_pid()")[0][0].as<int>();
}

void terminate(int pid) {
    // The timeout form waits until the backend has actually gone.
    pg_test::sql("SELECT pg_terminate_backend(" + std::to_string(pid) + ", 5000)");
}

}  // namespace

// ── Without a server ──────────────────────────────────────────────────────

TEST_CASE("A pool builds its libpq connection string from the config", "[db][pool]") {
    DbPool::Config c;
    c.host = "127.0.0.1";
    c.port = 1;
    c.user = "reader";
    c.password = "secret";
    c.database = "events";
    c.pool_size = 0;   // no connection is attempted
    DbPool pool(c);
    REQUIRE(pool.connection_string() ==
            "host=127.0.0.1 port=1 user=reader password=secret dbname=events");
    auto s = pool.stats();
    REQUIRE(s.total_connections == 0);
    REQUIRE(s.available_connections == 0);
    REQUIRE(s.in_use_connections == 0);
}

TEST_CASE("A pool whose server is unreachable starts empty and acquire gives up after ten seconds",
          "[db][pool][slow]") {
    DbPool::Config c;
    c.host = "127.0.0.1";
    c.port = 1;           // nothing listens here: every connect is refused at once
    c.pool_size = 2;
    DbPool pool(c);
    REQUIRE(pool.stats().total_connections == 0);

    auto start = std::chrono::steady_clock::now();
    REQUIRE_THROWS_AS(pool.acquire(), std::runtime_error);
    auto took = std::chrono::steady_clock::now() - start;
    // It kept retrying with backoff until its deadline rather than failing at once.
    REQUIRE(took >= std::chrono::seconds(9));
    REQUIRE(took < std::chrono::seconds(20));
    REQUIRE(pool.stats().total_connections == 0);
}

// ── Against PostgreSQL ────────────────────────────────────────────────────

TEST_CASE("A pool opens its connections up front and lends them out", "[db][pool][pg]") {
    auto pool = pg_test::poolOrSkip(2);
    REQUIRE(pool->stats().total_connections == 2);
    REQUIRE(pool->stats().available_connections == 2);

    {
        auto g = pool->acquire();
        REQUIRE(g->is_open());
        pqxx::nontransaction ntx(*g);
        REQUIRE(ntx.exec("SELECT 41 + 1")[0][0].as<int>() == 42);
        auto s = pool->stats();
        REQUIRE(s.available_connections == 1);
        REQUIRE(s.in_use_connections == 1);
    }
    REQUIRE(pool->stats().available_connections == 2);
    REQUIRE(pool->stats().in_use_connections == 0);
}

TEST_CASE("A moved connection guard returns its connection exactly once", "[db][pool][pg]") {
    auto pool = pg_test::poolOrSkip(1);
    {
        auto a = pool->acquire();
        DbPool::ConnectionGuard b(std::move(a));
        REQUIRE(b->is_open());
        REQUIRE(pool->stats().available_connections == 0);
    }
    auto s = pool->stats();
    REQUIRE(s.available_connections == 1);
    REQUIRE(s.total_connections == 1);
}

// Hidden ([.]): FAILS on macOS (libc++), kept as the evidence for a reported
// bug. With every connection lent out and the pool at full size, acquire()
// waits with cv_.wait_until(lock, max(now, next_retry_at_)), and
// next_retry_at_ is still {} because no backfill ever failed, so the deadline
// is "now": the wait returns at once and the loop spins a core for the full
// ten seconds. libc++ returns from a wait whose deadline has passed WITHOUT
// releasing the mutex, so the guard being returned cannot take the lock to
// hand its connection back either, and acquire() throws "pool exhausted".
// Run it with: db_tests "[bug]"
TEST_CASE("acquire on a fully lent-out pool waits for a connection to come back",
          "[.][bug][db][pool][pg]") {
    auto pool = pg_test::poolOrSkip(1);
    auto held = std::make_unique<DbPool::ConnectionGuard>(pool->acquire());

    std::thread releaser([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        held.reset();
    });
    auto start = std::chrono::steady_clock::now();
    bool got = false;
    try {
        auto g = pool->acquire();
        got = g->is_open();
    } catch (const std::exception&) {
    }
    auto waited = std::chrono::steady_clock::now() - start;
    releaser.join();

    REQUIRE(got);
    REQUIRE(waited >= std::chrono::milliseconds(200));
    REQUIRE(waited < std::chrono::seconds(5));
}

TEST_CASE("A connection the server dropped is replaced on the next acquire", "[db][pool][pg]") {
    auto pool = pg_test::poolOrSkip(1);
    int first_pid = 0;
    {
        auto g = pool->acquire();
        first_pid = backendPid(g);
    }
    terminate(first_pid);

    auto g = pool->acquire();
    REQUIRE(backendPid(g) != first_pid);
    REQUIRE(pool->stats().total_connections == 1);
}

TEST_CASE("A pool that started short backfills its missing slot once the server allows it",
          "[db][pool][pg]") {
    if (!pg_test::config()) SKIP("HMS_PG_TEST_HOST not set: no PostgreSQL to test against");
    resetRole(1);   // room for one connection of the two the pool wants

    {
        DbPool pool(limitedRoleConfig(2));
        REQUIRE(pool.stats().total_connections == 1);

        auto held = std::make_unique<DbPool::ConnectionGuard>(pool.acquire());
        // The pool is empty and short: acquire tries to backfill, the server
        // refuses, and the returned connection is what it gets instead.
        std::thread releaser([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            held.reset();
        });
        auto g = pool.acquire();
        releaser.join();
        REQUIRE(g->is_open());
        REQUIRE(pool.stats().total_connections == 1);

        // With room for a second connection the next backfill succeeds, once
        // the backoff window from the refusal above has passed.
        pg_test::sql(std::string("ALTER ROLE ") + kRole + " CONNECTION LIMIT 2");
        auto start = std::chrono::steady_clock::now();
        auto second = pool.acquire();
        REQUIRE(second->is_open());
        REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
        REQUIRE(pool.stats().total_connections == 2);
        REQUIRE(pool.stats().in_use_connections == 2);
    }
    pg_test::sql(std::string("DROP ROLE ") + kRole);
}

TEST_CASE("A dropped connection that cannot be reopened gives up its slot until the server is back",
          "[db][pool][pg]") {
    if (!pg_test::config()) SKIP("HMS_PG_TEST_HOST not set: no PostgreSQL to test against");
    resetRole(5);

    {
        DbPool pool(limitedRoleConfig(1));
        int pid = 0;
        {
            auto g = pool.acquire();
            pid = backendPid(g);
        }
        pg_test::sql(std::string("ALTER ROLE ") + kRole + " NOLOGIN");
        terminate(pid);

        REQUIRE_THROWS(pool.acquire());
        REQUIRE(pool.stats().total_connections == 0);

        pg_test::sql(std::string("ALTER ROLE ") + kRole + " LOGIN");
        auto g = pool.acquire();   // backfills the slot it gave up
        REQUIRE(backendPid(g) != pid);
        REQUIRE(pool.stats().total_connections == 1);
    }
    pg_test::sql(std::string("DROP ROLE ") + kRole);
}

// Hidden ([.]): FAILS today, kept as the evidence for a reported bug. DbPool
// writes each value into the libpq connection string unquoted, so a password
// with a space in it splits the string ("missing \"=\" after ...") and an
// empty one makes libpq take the next field, "dbname=...", as the password.
// Run it with: db_tests "[bug]"
TEST_CASE("A password with a space in it still connects", "[.][bug][db][pool][pg]") {
    if (!pg_test::config()) SKIP("HMS_PG_TEST_HOST not set: no PostgreSQL to test against");
    pg_test::sql(std::string("DROP ROLE IF EXISTS ") + kRole);
    pg_test::sql(std::string("CREATE ROLE ") + kRole + " LOGIN PASSWORD 'two words'");
    auto c = limitedRoleConfig(1);
    c.password = "two words";
    int total = 0;
    {
        DbPool pool(c);
        total = pool.stats().total_connections;
    }
    pg_test::sql(std::string("DROP ROLE ") + kRole);
    REQUIRE(total == 1);
}
