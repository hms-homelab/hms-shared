cmake_minimum_required(VERSION 3.20)
project(hms_shared VERSION 1.10.0 LANGUAGES CXX)

# C++17 on Linux, C++20 elsewhere, as hms-cpap does: the distributions build
# libpqxx as C++17, and its headers declare other symbols under C++20, so a
# C++20 build there does not link (undefined pqxx::argument_error). Homebrew's
# libpqxx is C++20 and MSVC needs 20. An explicit -DCMAKE_CXX_STANDARD wins.
if(NOT DEFINED CMAKE_CXX_STANDARD)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(CMAKE_CXX_STANDARD 17)
    else()
        set(CMAKE_CXX_STANDARD 20)
    endif()
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Dependencies (guarded for FetchContent consumption) ──────────────────────

if(NOT TARGET spdlog::spdlog)
    find_package(spdlog CONFIG REQUIRED)
endif()

if(NOT TARGET yaml-cpp::yaml-cpp)
    find_package(yaml-cpp CONFIG REQUIRED)
endif()

if(NOT TARGET nlohmann_json::nlohmann_json)
    find_package(nlohmann_json CONFIG REQUIRED)
endif()

# libpqxx: pkg-config on Linux/macOS, vcpkg CONFIG package on Windows (no pkg-config).
if(TARGET libpqxx::pqxx)
    set(HMS_PQXX_TARGET libpqxx::pqxx)
elseif(TARGET PkgConfig::pqxx)
    set(HMS_PQXX_TARGET PkgConfig::pqxx)
elseif(MSVC)
    find_package(libpqxx CONFIG REQUIRED)
    set(HMS_PQXX_TARGET libpqxx::pqxx)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(pqxx REQUIRED IMPORTED_TARGET libpqxx)
    set(HMS_PQXX_TARGET PkgConfig::pqxx)
endif()

# Paho MQTT (C + C++). Static vcpkg triplets expose -static suffixed targets.
if(NOT TARGET eclipse-paho-mqtt-c::paho-mqtt3as AND NOT TARGET eclipse-paho-mqtt-c::paho-mqtt3as-static)
    find_package(eclipse-paho-mqtt-c CONFIG REQUIRED)
endif()
if(NOT TARGET PahoMqttCpp::paho-mqttpp3 AND NOT TARGET PahoMqttCpp::paho-mqttpp3-static)
    find_package(PahoMqttCpp CONFIG REQUIRED)
endif()
if(MSVC AND VCPKG_TARGET_TRIPLET MATCHES "static")
    set(HMS_PAHO_C_TARGET   eclipse-paho-mqtt-c::paho-mqtt3as-static)
    set(HMS_PAHO_CPP_TARGET PahoMqttCpp::paho-mqttpp3-static)
else()
    set(HMS_PAHO_C_TARGET   eclipse-paho-mqtt-c::paho-mqtt3as)
    set(HMS_PAHO_CPP_TARGET PahoMqttCpp::paho-mqttpp3)
endif()

find_package(CURL REQUIRED)

# ── Static library ───────────────────────────────────────────────────────────

add_library(hms_shared STATIC
    config/src/config_manager.cpp
    common/src/time_utils.cpp
    db/src/db_pool.cpp
    db/src/api_queries.cpp
    db/src/event_logger.cpp
    mqtt/src/mqtt_client.cpp
    llm/src/llm_client.cpp
)

target_include_directories(hms_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/config/include
    ${CMAKE_CURRENT_SOURCE_DIR}/common/include
    ${CMAKE_CURRENT_SOURCE_DIR}/db/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mqtt/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llm/include
)

target_link_libraries(hms_shared PUBLIC
    spdlog::spdlog
    yaml-cpp::yaml-cpp
    nlohmann_json::nlohmann_json
    ${HMS_PQXX_TARGET}
    ${HMS_PAHO_C_TARGET}
    ${HMS_PAHO_CPP_TARGET}
    CURL::libcurl
)

# ── Lightweight LLM-only target ──────────────────────────────────────────────
# For services that only need the LLM client (no DB, MQTT, config deps)

add_library(hms_llm STATIC
    llm/src/llm_client.cpp
)

target_include_directories(hms_llm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/llm/include
)

target_link_libraries(hms_llm PUBLIC
    nlohmann_json::nlohmann_json
    CURL::libcurl
)

# ── Tests (ON when standalone, OFF when consumed) ────────────────────────────

option(HMS_SHARED_BUILD_TESTS "Build hms_shared unit tests"
       ${PROJECT_IS_TOP_LEVEL})

if(HMS_SHARED_BUILD_TESTS)
    enable_testing()

    if(NOT TARGET Catch2::Catch2WithMain)
        find_package(Catch2 3 CONFIG QUIET)
        if(NOT Catch2_FOUND)
            include(FetchContent)
            FetchContent_Declare(
                Catch2
                GIT_REPOSITORY https://github.com/catchorg/Catch2.git
                GIT_TAG v3.5.2
            )
            FetchContent_MakeAvailable(Catch2)
            list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
        endif()
    endif()

    include(CTest)
    include(Catch)

    add_executable(shared_tests
        config/tests/config_manager_test.cpp
        common/tests/time_utils_test.cpp
        db/tests/api_queries_test.cpp
    )

    target_link_libraries(shared_tests PRIVATE
        hms_shared
        Catch2::Catch2WithMain
    )

    catch_discover_tests(shared_tests)

    # LLM-specific tests (only need hms_llm, no DB/MQTT deps)
    add_executable(llm_tests
        llm/tests/llm_client_test.cpp
        llm/src/llm_client.cpp
    )

    target_include_directories(llm_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/llm/include
        ${CMAKE_CURRENT_SOURCE_DIR}/llm/src
    )

    target_link_libraries(llm_tests PRIVATE
        nlohmann_json::nlohmann_json
        CURL::libcurl
        Catch2::Catch2WithMain
    )

    # Recorded provider streams, replayed through the parsers.
    target_compile_definitions(llm_tests PRIVATE
        LLM_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/llm/tests/fixtures")

    # The client end to end against a fake server on 127.0.0.1. Its server is
    # written with POSIX sockets, so Windows builds without these tests.
    if(NOT WIN32)
        find_package(Threads REQUIRED)
        target_sources(llm_tests PRIVATE llm/tests/llm_http_test.cpp)
        target_link_libraries(llm_tests PRIVATE Threads::Threads)
    endif()

    catch_discover_tests(llm_tests)

    # Database tests. The ones that need PostgreSQL skip unless
    # HMS_PG_TEST_HOST is set (see db/tests/pg_test_env.h); they create and
    # drop their own tables, so point them at a throwaway database only.
    add_executable(db_tests
        db/tests/db_pool_test.cpp
        db/tests/api_queries_db_test.cpp
        db/tests/event_logger_test.cpp
    )

    target_link_libraries(db_tests PRIVATE
        hms_shared
        Catch2::Catch2WithMain
    )

    catch_discover_tests(db_tests PROPERTIES SKIP_RETURN_CODE 4)

    # MQTT tests talk to a real broker; they skip unless HMS_MQTT_TEST_BROKER is set
    add_executable(mqtt_tests
        mqtt/tests/mqtt_client_test.cpp
    )

    target_link_libraries(mqtt_tests PRIVATE
        hms_shared
        Catch2::Catch2WithMain
    )

    # Catch2's SKIP() exits 4. Without SKIP_RETURN_CODE CTest counts that as a
    # FAILURE, which is how a CI with no broker went red on a test that only
    # meant to stand aside.
    catch_discover_tests(mqtt_tests PROPERTIES SKIP_RETURN_CODE 4)
endif()
