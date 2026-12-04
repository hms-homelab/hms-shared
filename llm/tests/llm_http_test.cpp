// LLMClient end to end through its real curl code, against a fake server on
// 127.0.0.1 (fake_http_server.h). Each test checks both halves: what the client
// sent (path, auth header, body) and what it made of the reply. No provider is
// ever reached and no key is needed.

#include <catch2/catch_test_macros.hpp>

#include "llm_client.h"
#include "fake_http_server.h"

#include <atomic>
#include <chrono>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace hms;
using json = nlohmann::json;
using fake_http::Reply;
using fake_http::Server;

namespace {

LLMConfig configFor(LLMProvider p, const Server& s) {
    LLMConfig c;
    c.enabled = true;
    c.provider = p;
    c.endpoint = s.url();
    c.model = "m1";
    c.api_key = "k1";
    c.temperature = 0.5;
    c.max_tokens = 77;
    c.keep_alive_seconds = 30;
    c.timeout_seconds = 20;
    c.connect_timeout_seconds = 2;
    return c;
}

const std::vector<LLMProvider> kAllProviders = {
    LLMProvider::OLLAMA, LLMProvider::OPENAI, LLMProvider::GEMINI, LLMProvider::ANTHROPIC};

// A reply each provider would read as the answer "ok".
json okReply(LLMProvider p) {
    switch (p) {
        case LLMProvider::OLLAMA:    return {{"response", "ok"}};
        case LLMProvider::OPENAI:    return {{"choices", {{{"message", {{"content", "ok"}}}}}}};
        case LLMProvider::GEMINI:    return {{"candidates", {{{"content", {{"parts", {{{"text", "ok"}}}}}}}}}};
        case LLMProvider::ANTHROPIC: return {{"content", {{{"type", "text"}, {"text", "ok"}}}}};
    }
    return {};
}

// Sets the flag after `ms` on its own thread: another thread cancelling.
struct LateAbort {
    std::atomic<bool> flag{false};
    std::thread t;
    explicit LateAbort(int ms) {
        t = std::thread([this, ms] {
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            flag = true;
        });
    }
    ~LateAbort() { t.join(); }
};

std::vector<std::string> fixtureLines(const std::string& name) {
    std::ifstream in(std::string(LLM_FIXTURE_DIR) + "/" + name);
    REQUIRE(in.good());
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

const std::vector<ChatMessage> kChat = {
    {"system", "Be brief.", {}, ""},
    {"user", "How was the night?", {}, ""},
};

ToolDefinition nightTool() {
    return {"get_night", "One night of data",
            json{{"type", "object"}, {"properties", {{"date", {{"type", "string"}}}}}}};
}

}  // namespace

// ═══════════════════════════════════════════════════════════════════════════
// generate()
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("generate -Ollama posts to /api/generate and returns the response field", "[llm][http]") {
    Server s;
    s.reply(Reply::json({{"response", "A quiet night."}, {"done", true}}));
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    auto out = client.generate("Summarise");
    REQUIRE(out == "A quiet night.");

    auto req = s.only();
    REQUIRE(req.method == "POST");
    REQUIRE(req.path == "/api/generate");
    REQUIRE(req.header("authorization").empty());
    REQUIRE(req.header("content-type") == "application/json");
    auto body = req.json();
    REQUIRE(body["model"] == "m1");
    REQUIRE(body["prompt"] == "Summarise");
    REQUIRE(body["stream"] == false);
    REQUIRE(body["keep_alive"] == 30);
    REQUIRE(body["options"]["temperature"] == 0.5);
}

TEST_CASE("generate -OpenAI sends a bearer key and reads the first choice", "[llm][http]") {
    Server s;
    s.reply(Reply::json({{"choices", {{{"message", {{"content", "first"}}}},
                                      {{"message", {{"content", "second"}}}}}}}));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    REQUIRE(client.generate("Hi") == "first");

    auto req = s.only();
    REQUIRE(req.path == "/v1/chat/completions");
    REQUIRE(req.header("authorization") == "Bearer k1");
    auto body = req.json();
    REQUIRE(body["model"] == "m1");
    REQUIRE(body["messages"] == json::array({{{"role", "user"}, {"content", "Hi"}}}));
    REQUIRE(body["max_completion_tokens"] == 77);
    REQUIRE(body["temperature"] == 0.5);
}

TEST_CASE("generate -Gemini puts the model in the path and the key in the query", "[llm][http]") {
    Server s;
    s.reply(Reply::json(okReply(LLMProvider::GEMINI)));
    LLMClient client(configFor(LLMProvider::GEMINI, s));

    REQUIRE(client.generate("Hi") == "ok");

    auto req = s.only();
    REQUIRE(req.path == "/v1beta/models/m1:generateContent?key=k1");
    REQUIRE(req.header("authorization").empty());
    auto body = req.json();
    REQUIRE(body["contents"][0]["parts"][0]["text"] == "Hi");
    REQUIRE(body["generationConfig"]["maxOutputTokens"] == 77);
    REQUIRE(body["generationConfig"]["temperature"] == 0.5);
}

TEST_CASE("generate -Anthropic sends x-api-key and the API version and joins the text blocks",
          "[llm][http]") {
    Server s;
    s.reply(Reply::json({{"content", {{{"type", "thinking"}, {"thinking", "..."}},
                                      {{"type", "text"}, {"text", "Steady "}},
                                      {{"type", "text"}, {"text", "night."}}}}}));
    LLMClient client(configFor(LLMProvider::ANTHROPIC, s));

    REQUIRE(client.generate("Hi") == "Steady night.");

    auto req = s.only();
    REQUIRE(req.path == "/v1/messages");
    REQUIRE(req.header("x-api-key") == "k1");
    REQUIRE(req.header("authorization").empty());
    REQUIRE(req.header("anthropic-version") == "2023-06-01");
    auto body = req.json();
    REQUIRE(body["max_tokens"] == 77);
    REQUIRE(body["messages"][0]["content"] == "Hi");
}

TEST_CASE("generate -Anthropic with bearer auth sends Authorization and no x-api-key",
          "[llm][http]") {
    Server s;
    s.reply(Reply::json(okReply(LLMProvider::ANTHROPIC)));
    auto cfg = configFor(LLMProvider::ANTHROPIC, s);
    cfg.auth_scheme = "Bearer";
    LLMClient client(cfg);

    REQUIRE(client.generate("Hi") == "ok");
    auto req = s.only();
    REQUIRE(req.header("authorization") == "Bearer k1");
    REQUIRE(req.header("x-api-key").empty());
}

TEST_CASE("generate -an HTTP error yields nothing on every provider", "[llm][http]") {
    for (auto p : kAllProviders) {
        Server s;
        // A real answer in an error body must still not be taken as the answer.
        s.reply(Reply::json(okReply(p), 500));
        LLMClient client(configFor(p, s));
        CAPTURE(LLMClient::providerName(p));
        REQUIRE_FALSE(client.generate("Hi").has_value());
    }
}

TEST_CASE("generate -a reply that is not JSON yields nothing on every provider", "[llm][http]") {
    for (auto p : kAllProviders) {
        Server s;
        s.reply(Reply::text("<html>gateway</html>"));
        LLMClient client(configFor(p, s));
        CAPTURE(LLMClient::providerName(p));
        REQUIRE_FALSE(client.generate("Hi").has_value());
    }
}

TEST_CASE("generate -a reply without an answer yields nothing on every provider", "[llm][http]") {
    for (auto p : kAllProviders) {
        Server s;
        s.reply(Reply::json({{"choices", json::array()}, {"candidates", json::array()},
                             {"content", json::array()}}));
        LLMClient client(configFor(p, s));
        CAPTURE(LLMClient::providerName(p));
        REQUIRE_FALSE(client.generate("Hi").has_value());
    }
}

TEST_CASE("generate -nothing listening yields nothing", "[llm][http]") {
    LLMConfig cfg;
    cfg.provider = LLMProvider::OPENAI;
    cfg.endpoint = "http://127.0.0.1:1";
    cfg.connect_timeout_seconds = 2;
    LLMClient client(cfg);
    REQUIRE_FALSE(client.generate("Hi").has_value());
}

// ═══════════════════════════════════════════════════════════════════════════
// generateVision()
// ═══════════════════════════════════════════════════════════════════════════

namespace {
const std::vector<LLMImage> kImages = {{"QUJD", "image/jpeg"}, {"REVG", "image/png"}};
}

TEST_CASE("generateVision -Ollama sends the images as bare base64 strings", "[llm][http][vision]") {
    Server s;
    s.reply(Reply::json({{"response", "A cat."}}));
    s.reply(Reply::json({{"response", "Nothing."}}));
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    auto r = client.generateVision("What is it?", kImages);
    REQUIRE(r.text == "A cat.");
    REQUIRE_FALSE(r.was_aborted);
    REQUIRE(r.elapsed_seconds > 0);

    // No images: no "images" key at all.
    REQUIRE(client.generateVision("And now?", {}).text == "Nothing.");

    auto reqs = s.requests();
    REQUIRE(reqs.size() == 2);
    REQUIRE(reqs[0].path == "/api/generate");
    auto body = reqs[0].json();
    REQUIRE(body["images"] == json::array({"QUJD", "REVG"}));
    REQUIRE(body["prompt"] == "What is it?");
    REQUIRE_FALSE(reqs[1].json().contains("images"));
}

TEST_CASE("generateVision -OpenAI sends data URLs before the text part", "[llm][http][vision]") {
    Server s;
    s.reply(Reply::json(okReply(LLMProvider::OPENAI)));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    REQUIRE(client.generateVision("What is it?", kImages).text == "ok");

    auto req = s.only();
    REQUIRE(req.path == "/v1/chat/completions");
    REQUIRE(req.header("authorization") == "Bearer k1");
    auto content = req.json()["messages"][0]["content"];
    REQUIRE(content.size() == 3);
    REQUIRE(content[0]["type"] == "image_url");
    REQUIRE(content[0]["image_url"]["url"] == "data:image/jpeg;base64,QUJD");
    REQUIRE(content[1]["image_url"]["url"] == "data:image/png;base64,REVG");
    REQUIRE(content[2] == json{{"type", "text"}, {"text", "What is it?"}});
    REQUIRE(req.json()["max_tokens"] == 77);
}

TEST_CASE("generateVision -Gemini sends inline_data parts before the text", "[llm][http][vision]") {
    Server s;
    s.reply(Reply::json(okReply(LLMProvider::GEMINI)));
    LLMClient client(configFor(LLMProvider::GEMINI, s));

    REQUIRE(client.generateVision("What is it?", kImages).text == "ok");

    auto req = s.only();
    REQUIRE(req.path == "/v1beta/models/m1:generateContent?key=k1");
    auto parts = req.json()["contents"][0]["parts"];
    REQUIRE(parts.size() == 3);
    REQUIRE(parts[0]["inline_data"] == json{{"mime_type", "image/jpeg"}, {"data", "QUJD"}});
    REQUIRE(parts[2]["text"] == "What is it?");
}

TEST_CASE("generateVision -Anthropic sends base64 image blocks before the text", "[llm][http][vision]") {
    Server s;
    s.reply(Reply::json(okReply(LLMProvider::ANTHROPIC)));
    LLMClient client(configFor(LLMProvider::ANTHROPIC, s));

    REQUIRE(client.generateVision("What is it?", kImages).text == "ok");

    auto req = s.only();
    REQUIRE(req.path == "/v1/messages");
    REQUIRE(req.header("x-api-key") == "k1");
    auto content = req.json()["messages"][0]["content"];
    REQUIRE(content[1]["type"] == "image");
    REQUIRE(content[1]["source"] ==
            json{{"type", "base64"}, {"media_type", "image/png"}, {"data", "REVG"}});
    REQUIRE(content[2]["text"] == "What is it?");
}

TEST_CASE("generateVision -errors, junk and empty replies yield no text on every provider",
          "[llm][http][vision]") {
    for (auto p : kAllProviders) {
        CAPTURE(LLMClient::providerName(p));
        Server s;
        s.reply(Reply::json(okReply(p), 503));
        s.reply(Reply::text("not json"));
        s.reply(Reply::json({{"choices", json::array()}, {"candidates", json::array()}}));
        LLMClient client(configFor(p, s));
        for (int i = 0; i < 3; ++i) {
            auto r = client.generateVision("x", kImages);
            REQUIRE_FALSE(r.text.has_value());
            REQUIRE_FALSE(r.was_aborted);
        }
        REQUIRE(s.requests().size() == 3);
    }
}

TEST_CASE("generateVision -an abort flag already set returns at once and sends nothing",
          "[llm][http][vision][abort]") {
    Server s;
    LLMClient client(configFor(LLMProvider::OLLAMA, s));
    std::atomic<bool> abort{true};
    auto r = client.generateVision("x", kImages, &abort);
    REQUIRE(r.was_aborted);
    REQUIRE_FALSE(r.text.has_value());
    REQUIRE(s.requests().empty());
}

TEST_CASE("generateVision -an abort during the request ends it and says so",
          "[llm][http][vision][abort]") {
    Server s;
    Reply slow = Reply::json({{"response", "too late"}});
    slow.delay_before_ms = 8000;
    s.reply(slow);
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    LateAbort abort(200);
    auto start = std::chrono::steady_clock::now();
    auto r = client.generateVision("x", kImages, &abort.flag);
    auto took = std::chrono::steady_clock::now() - start;

    REQUIRE(r.was_aborted);
    REQUIRE_FALSE(r.text.has_value());
    REQUIRE(took < std::chrono::seconds(5));
}

// ═══════════════════════════════════════════════════════════════════════════
// generateWithTools()
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("generateWithTools -Ollama posts to /api/chat and leaves the forced tool out",
          "[llm][http][tools]") {
    Server s;
    s.reply(Reply::json({{"message", {{"content", ""},
                                      {"tool_calls", {{{"id", "c7"},
                                                       {"function", {{"name", "get_night"},
                                                                     {"arguments", {{"date", "2026-01-02"}}}}}}}}}},
                         {"prompt_eval_count", 12}, {"eval_count", 3}}));
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    auto r = client.generateWithTools(kChat, {nightTool()}, nullptr, "get_night");
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].id == "c7");
    REQUIRE(r.tool_calls[0].arguments["date"] == "2026-01-02");
    REQUIRE(r.stop_reason == "tool_calls");
    REQUIRE_FALSE(r.text.has_value());
    REQUIRE(r.usage.reported);
    REQUIRE(r.usage.input_tokens == 12);
    REQUIRE(r.elapsed_seconds > 0);

    auto body = s.only().json();
    REQUIRE(s.only().path == "/api/chat");
    REQUIRE(body["stream"] == false);
    REQUIRE(body["keep_alive"] == 30);
    REQUIRE(body["messages"].size() == 2);
    REQUIRE(body["tools"][0]["function"]["name"] == "get_night");
    REQUIRE_FALSE(body.contains("tool_choice"));
}

TEST_CASE("generateWithTools -OpenAI forces the tool and parses the call", "[llm][http][tools]") {
    Server s;
    s.reply(Reply::json({{"choices", {{{"finish_reason", "tool_calls"},
                                       {"message", {{"content", nullptr},
                                                    {"tool_calls", {{{"id", "call_1"},
                                                                     {"function", {{"name", "get_night"},
                                                                                   {"arguments", "{\"date\":\"2026-01-02\"}"}}}}}}}}}}},
                         {"usage", {{"prompt_tokens", 40}, {"completion_tokens", 5}}}}));
    LLMClient client(configFor(LLMProvider::OPENAI, s));
    REQUIRE(client.supportsForcedTool());

    auto r = client.generateWithTools(kChat, {nightTool()}, nullptr, "get_night");
    REQUIRE(r.stop_reason == "tool_calls");
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].id == "call_1");
    REQUIRE(r.usage.output_tokens == 5);

    auto req = s.only();
    REQUIRE(req.header("authorization") == "Bearer k1");
    auto body = req.json();
    REQUIRE(body["tool_choice"]["function"]["name"] == "get_night");
    REQUIRE(body["messages"][0]["role"] == "system");
    REQUIRE(body["max_completion_tokens"] == 77);
}

TEST_CASE("generateWithTools -Anthropic lifts the system prompt and asks for the cache",
          "[llm][http][tools]") {
    Server s;
    json content = {{{"type", "thinking"}, {"thinking", "..."}, {"signature", "sig"}},
                    {{"type", "text"}, {"text", "Checking."}},
                    {{"type", "tool_use"}, {"id", "tu_1"}, {"name", "get_night"},
                     {"input", {{"date", "2026-01-02"}}}}};
    s.reply(Reply::json({{"stop_reason", "tool_use"}, {"content", content},
                         {"usage", {{"input_tokens", 10}, {"cache_read_input_tokens", 90},
                                    {"output_tokens", 4}}}}));
    auto cfg = configFor(LLMProvider::ANTHROPIC, s);
    cfg.prompt_cache = true;
    LLMClient client(cfg);

    auto r = client.generateWithTools(kChat, {nightTool()}, nullptr, "get_night");
    REQUIRE(r.stop_reason == "tool_use");
    REQUIRE(r.text == "Checking.");
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.provider_content == content);
    REQUIRE(r.usage.cache_read_tokens == 90);

    auto req = s.only();
    REQUIRE(req.header("x-api-key") == "k1");
    REQUIRE(req.header("anthropic-version") == "2023-06-01");
    auto body = req.json();
    REQUIRE(body["system"] == "Be brief.");
    REQUIRE(body["messages"].size() == 1);
    REQUIRE(body["tools"][0]["input_schema"]["type"] == "object");
    REQUIRE(body["tool_choice"] == json{{"type", "tool"}, {"name", "get_night"}});
    REQUIRE(body["cache_control"] == json{{"type", "ephemeral"}});
}

TEST_CASE("generateWithTools -Anthropic without a system message sends no system field",
          "[llm][http][tools]") {
    Server s;
    s.reply(Reply::json({{"stop_reason", "end_turn"}, {"content", {{{"type", "text"}, {"text", "Hi."}}}}}));
    LLMClient client(configFor(LLMProvider::ANTHROPIC, s));

    auto r = client.generateWithTools({{"user", "Hello", {}, ""}}, {});
    REQUIRE(r.text == "Hi.");
    auto body = s.only().json();
    REQUIRE_FALSE(body.contains("system"));
    REQUIRE_FALSE(body.contains("tool_choice"));
    REQUIRE_FALSE(body.contains("cache_control"));
}

TEST_CASE("generateWithTools -Gemini nests the forced tool under toolConfig", "[llm][http][tools]") {
    Server s;
    s.reply(Reply::text(R"({
        "candidates": [{"finishReason": "STOP",
                        "content": {"parts": [{"functionCall": {"name": "get_night",
                                                                "args": {"date": "d"}}}]}}],
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 2}})"));
    LLMClient client(configFor(LLMProvider::GEMINI, s));

    auto r = client.generateWithTools(kChat, {nightTool()}, nullptr, "get_night");
    REQUIRE(r.stop_reason == "STOP");
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].name == "get_night");
    REQUIRE(r.usage.input_tokens == 20);

    auto req = s.only();
    REQUIRE(req.path == "/v1beta/models/m1:generateContent?key=k1");
    auto body = req.json();
    REQUIRE(body["contents"].size() == 1);   // the system message is not a turn
    REQUIRE(body["tools"][0]["functionDeclarations"][0]["name"] == "get_night");
    REQUIRE(body["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"] ==
            json::array({"get_night"}));
    REQUIRE(body["generationConfig"]["maxOutputTokens"] == 77);
}

TEST_CASE("generateWithTools -an error or an unreadable reply gives an empty result with timing",
          "[llm][http][tools]") {
    for (auto p : kAllProviders) {
        CAPTURE(LLMClient::providerName(p));
        Server s;
        s.reply(Reply::text("upstream down", 502));
        s.reply(Reply::text("{not json"));
        LLMClient client(configFor(p, s));
        for (int i = 0; i < 2; ++i) {
            auto r = client.generateWithTools(kChat, {nightTool()});
            REQUIRE_FALSE(r.text.has_value());
            REQUIRE(r.tool_calls.empty());
            REQUIRE_FALSE(r.was_aborted);
            REQUIRE(r.elapsed_seconds > 0);
        }
    }
}

TEST_CASE("generateWithTools -an abort flag already set returns at once and sends nothing",
          "[llm][http][tools][abort]") {
    Server s;
    LLMClient client(configFor(LLMProvider::OPENAI, s));
    std::atomic<bool> abort{true};
    auto r = client.generateWithTools(kChat, {nightTool()}, &abort);
    REQUIRE(r.was_aborted);
    REQUIRE(s.requests().empty());
}

TEST_CASE("generateWithTools -an abort during the request ends it and says so",
          "[llm][http][tools][abort]") {
    Server s;
    Reply slow = Reply::json(okReply(LLMProvider::OPENAI));
    slow.delay_before_ms = 8000;
    s.reply(slow);
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    LateAbort abort(200);
    auto r = client.generateWithTools(kChat, {nightTool()}, &abort.flag);
    REQUIRE(r.was_aborted);
    REQUIRE_FALSE(r.text.has_value());
    REQUIRE(r.elapsed_seconds < 5);
}

// ═══════════════════════════════════════════════════════════════════════════
// generateStream()
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("generateStream -Ollama reads NDJSON across chunk boundaries and a last line with no newline",
          "[llm][http][stream]") {
    Server s;
    Reply r;
    r.chunks = {
        "{\"message\":{\"content\":\"Hel\"},\"done\":false}\n",
        "{\"message\":{\"con",                      // a line split over two writes
        "tent\":\"lo\"},\"done\":false}\r\n",        // and ended with CRLF
        "{\"message\":{\"content\":\"\"},\"done\":true,\"prompt_eval_count\":9,\"eval_count\":2}",
    };
    r.delay_between_ms = 20;
    s.reply(r);
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    std::vector<std::string> deltas;
    auto out = client.generateStream(kChat, [&](const std::string& d) {
        deltas.push_back(d);
        return true;
    });
    REQUIRE(deltas == std::vector<std::string>{"Hel", "lo"});
    REQUIRE(out.text == "Hello");
    REQUIRE_FALSE(out.was_aborted);
    // The usage rode on the unterminated last line: proof it was read.
    REQUIRE(out.usage.reported);
    REQUIRE(out.usage.input_tokens == 9);
    REQUIRE(out.usage.output_tokens == 2);

    auto req = s.only();
    REQUIRE(req.path == "/api/chat");
    auto body = req.json();
    REQUIRE(body["stream"] == true);
    REQUIRE(body["keep_alive"] == 30);
    REQUIRE_FALSE(body.contains("tools"));
}

TEST_CASE("generateStream -OpenAI asks for usage and reads SSE deltas up to [DONE]",
          "[llm][http][stream]") {
    Server s;
    s.reply(Reply::lines({
        R"(data: {"choices":[{"delta":{"role":"assistant"}}]})", "",
        R"(data: {"choices":[{"delta":{"content":"Good "}}]})", "",
        R"(data: {"choices":[{"delta":{"content":"night."}}]})", "",
        R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})", "",
        R"(data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":10}}})", "",
        "data: [DONE]", "",
    }));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    std::string seen;
    auto out = client.generateStream(kChat, [&](const std::string& d) { seen += d; return true; });
    REQUIRE(seen == "Good night.");
    REQUIRE(out.text == "Good night.");
    REQUIRE(out.usage.input_tokens == 20);
    REQUIRE(out.usage.cache_read_tokens == 10);

    auto req = s.only();
    REQUIRE(req.path == "/v1/chat/completions");
    REQUIRE(req.header("authorization") == "Bearer k1");
    auto body = req.json();
    REQUIRE(body["stream"] == true);
    REQUIRE(body["stream_options"]["include_usage"] == true);
}

TEST_CASE("generateStream -Anthropic reads only text deltas and folds the usage events",
          "[llm][http][stream]") {
    Server s;
    s.reply(Reply::lines({
        "event: message_start",
        R"(data: {"type":"message_start","message":{"usage":{"input_tokens":11,"cache_creation_input_tokens":50,"output_tokens":1}}})",
        "",
        "event: content_block_delta",
        R"(data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hmm"}})",
        R"(data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Fine."}})",
        R"(data: {"type":"message_delta","usage":{"output_tokens":6}})",
        R"(data: {"type":"message_stop"})",
    }));
    LLMClient client(configFor(LLMProvider::ANTHROPIC, s));

    std::string seen;
    auto out = client.generateStream(kChat, [&](const std::string& d) { seen += d; return true; });
    REQUIRE(seen == "Fine.");
    REQUIRE(out.usage.input_tokens == 11);
    REQUIRE(out.usage.cache_write_tokens == 50);
    REQUIRE(out.usage.output_tokens == 6);

    auto req = s.only();
    REQUIRE(req.header("x-api-key") == "k1");
    auto body = req.json();
    REQUIRE(body["stream"] == true);
    REQUIRE(body["system"] == "Be brief.");
    REQUIRE(body["max_tokens"] == 77);
}

TEST_CASE("generateStream -Anthropic without a system message sends no system field",
          "[llm][http][stream]") {
    Server s;
    s.reply(Reply::lines({R"(data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"x"}})"}));
    LLMClient client(configFor(LLMProvider::ANTHROPIC, s));
    auto out = client.generateStream({{"user", "Hi", {}, ""}}, [](const std::string&) { return true; });
    REQUIRE(out.text == "x");
    REQUIRE_FALSE(s.only().json().contains("system"));
}

TEST_CASE("generateStream -Gemini streams SSE with alt=sse and the last usage wins",
          "[llm][http][stream]") {
    Server s;
    s.reply(Reply::lines({
        R"(data: {"candidates":[{"content":{"parts":[{"text":"One "}]}}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":1}})",
        "",
        R"(data: {"candidates":[{"content":{"parts":[{"text":"two."}]}}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2,"thoughtsTokenCount":4}})",
        "",
    }));
    LLMClient client(configFor(LLMProvider::GEMINI, s));

    std::string seen;
    auto out = client.generateStream(kChat, [&](const std::string& d) { seen += d; return true; });
    REQUIRE(seen == "One two.");
    REQUIRE(out.usage.input_tokens == 5);
    REQUIRE(out.usage.output_tokens == 6);

    auto req = s.only();
    REQUIRE(req.path == "/v1beta/models/m1:streamGenerateContent?alt=sse&key=k1");
    REQUIRE(req.json()["contents"].size() == 1);
}

TEST_CASE("generateStream -the consumer's stop ends the transfer and keeps what arrived",
          "[llm][http][stream]") {
    Server s;
    s.reply(Reply::lines({
        R"(data: {"choices":[{"delta":{"content":"First"}}]})",
        R"(data: {"choices":[{"delta":{"content":" second"}}]})",
        R"(data: {"choices":[{"delta":{"content":" third"}}]})",
    }, 50));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    int calls = 0;
    auto out = client.generateStream(kChat, [&](const std::string&) { return ++calls < 1; });
    REQUIRE(calls == 1);
    REQUIRE(out.text == "First");
    REQUIRE_FALSE(out.was_aborted);
}

TEST_CASE("generateStream -an HTTP error with nothing streamed yields no text", "[llm][http][stream]") {
    Server s;
    s.reply(Reply::text(R"({"error":{"message":"bad key"}})", 401));
    LLMClient client(configFor(LLMProvider::OPENAI, s));
    int calls = 0;
    auto out = client.generateStream(kChat, [&](const std::string&) { ++calls; return true; });
    REQUIRE_FALSE(out.text.has_value());
    REQUIRE(calls == 0);
    REQUIRE_FALSE(out.was_aborted);
}

TEST_CASE("generateStream -nothing listening yields no text", "[llm][http][stream]") {
    LLMConfig cfg;
    cfg.provider = LLMProvider::ANTHROPIC;
    cfg.endpoint = "http://127.0.0.1:1";
    cfg.connect_timeout_seconds = 2;
    LLMClient client(cfg);
    auto out = client.generateStream(kChat, [](const std::string&) { return true; });
    REQUIRE_FALSE(out.text.has_value());
    REQUIRE_FALSE(out.was_aborted);
}

TEST_CASE("generateStream -an abort mid-stream keeps the text already seen and says so",
          "[llm][http][stream][abort]") {
    Server s;
    s.reply(Reply::lines({
        R"({"message":{"content":"Partial"},"done":false})",
        R"({"message":{"content":" never"},"done":false})",
    }, 8000));
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    std::atomic<bool> abort{false};
    auto start = std::chrono::steady_clock::now();
    auto out = client.generateStream(kChat, [&](const std::string&) {
        abort = true;   // another thread would do this; the effect is the same
        return true;
    }, &abort);
    REQUIRE(out.was_aborted);
    REQUIRE(out.text == "Partial");
    REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
}

TEST_CASE("generateStream -an abort flag already set returns at once and sends nothing",
          "[llm][http][stream][abort]") {
    Server s;
    LLMClient client(configFor(LLMProvider::GEMINI, s));
    std::atomic<bool> abort{true};
    auto out = client.generateStream(kChat, [](const std::string&) { return true; }, &abort);
    REQUIRE(out.was_aborted);
    REQUIRE_FALSE(out.text.has_value());
    REQUIRE(s.requests().empty());
}

// ═══════════════════════════════════════════════════════════════════════════
// generateStreamWithTools()
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("generateStreamWithTools -OpenAI assembles a recorded tool call and forces the tool",
          "[llm][http][stream][tools]") {
    Server s;
    s.reply(Reply::lines(fixtureLines("openai_stream_tool_call.sse")));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    int deltas = 0;
    auto r = client.generateStreamWithTools(kChat, {nightTool()},
                                            [&](const std::string&) { ++deltas; return true; },
                                            nullptr, "get_night");
    REQUIRE(deltas == 0);
    REQUIRE(r.text == "");
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].name == "get_night");
    REQUIRE(r.tool_calls[0].arguments["date"] == "2026-09-30");
    REQUIRE(r.stop_reason == "tool_calls");
    REQUIRE_FALSE(r.stopped_by_consumer);

    auto req = s.only();
    REQUIRE(req.path == "/v1/chat/completions");
    REQUIRE(req.header("authorization") == "Bearer k1");
    auto body = req.json();
    REQUIRE(body["stream"] == true);
    REQUIRE(body["stream_options"]["include_usage"] == true);
    REQUIRE(body["tools"][0]["function"]["name"] == "get_night");
    REQUIRE(body["tool_choice"]["function"]["name"] == "get_night");
}

TEST_CASE("generateStreamWithTools -OpenAI streams a recorded answer as it arrives",
          "[llm][http][stream][tools]") {
    Server s;
    s.reply(Reply::lines(fixtureLines("openai_stream_text_after_tool.sse")));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    std::string streamed;
    int deltas = 0;
    auto r = client.generateStreamWithTools(kChat, {nightTool()}, [&](const std::string& d) {
        streamed += d;
        ++deltas;
        return true;
    });
    REQUIRE(deltas > 10);
    REQUIRE(r.text == streamed);
    REQUIRE(streamed.find("1.49") != std::string::npos);
    REQUIRE(r.tool_calls.empty());
    REQUIRE(r.stop_reason == "length");
}

TEST_CASE("generateStreamWithTools -a consumer stop hands back no half-made calls",
          "[llm][http][stream][tools]") {
    Server s;
    s.reply(Reply::lines({
        R"(data: {"choices":[{"delta":{"content":"Let me look."}}]})",
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"get_night","arguments":"{\"da"}}]}}]})",
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"te\":\"x\"}"}}]}}]})",
        R"(data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]})",
    }, 30));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    auto r = client.generateStreamWithTools(kChat, {nightTool()},
                                            [](const std::string&) { return false; });
    REQUIRE(r.stopped_by_consumer);
    REQUIRE(r.text == "Let me look.");
    REQUIRE(r.tool_calls.empty());
    REQUIRE_FALSE(r.was_aborted);
}

TEST_CASE("generateStreamWithTools -an abort flag set before or during the stream is reported",
          "[llm][http][stream][tools][abort]") {
    Server s;
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    std::atomic<bool> early{true};
    auto r1 = client.generateStreamWithTools(kChat, {nightTool()},
                                             [](const std::string&) { return true; }, &early);
    REQUIRE(r1.was_aborted);
    REQUIRE(s.requests().empty());

    s.reply(Reply::lines({
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"get_night","arguments":"{}"}}]}}]})",
        R"(data: {"choices":[{"delta":{"content":"late"}}]})",
    }, 8000));
    LateAbort late(200);
    auto r2 = client.generateStreamWithTools(kChat, {nightTool()},
                                             [](const std::string&) { return true; }, &late.flag);
    REQUIRE(r2.was_aborted);
    REQUIRE(r2.tool_calls.empty());   // a call cut off mid-stream is never handed back
    REQUIRE_FALSE(r2.text.has_value());
}

TEST_CASE("generateStreamWithTools -a provider that cannot stream hands the text over in one piece",
          "[llm][http][stream][tools]") {
    Server s;
    s.reply(Reply::json({{"stop_reason", "end_turn"}, {"content", {{{"type", "text"}, {"text", "All of it."}}}}}));
    s.reply(Reply::json({{"stop_reason", "end_turn"}, {"content", {{{"type", "text"}, {"text", "Again."}}}}}));
    LLMClient client(configFor(LLMProvider::ANTHROPIC, s));
    REQUIRE_FALSE(client.supportsStreamingTools());

    std::vector<std::string> deltas;
    auto r = client.generateStreamWithTools(kChat, {nightTool()}, [&](const std::string& d) {
        deltas.push_back(d);
        return true;
    });
    REQUIRE(deltas == std::vector<std::string>{"All of it."});
    REQUIRE(r.text == "All of it.");
    REQUIRE_FALSE(r.stopped_by_consumer);

    // Refusing that one piece still counts as the consumer stopping.
    auto r2 = client.generateStreamWithTools(kChat, {nightTool()},
                                             [](const std::string&) { return false; });
    REQUIRE(r2.stopped_by_consumer);
    REQUIRE(r2.text == "Again.");
    REQUIRE_FALSE(s.requests()[0].json().contains("stream"));
}

// ═══════════════════════════════════════════════════════════════════════════
// embed() and forceUnloadModel()
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("embed -Ollama posts the prompt to /api/embeddings with the configured or given model",
          "[llm][http][embed]") {
    Server s;
    s.reply(Reply::json({{"embedding", {0.25, -1.5, 3.0}}}));
    s.reply(Reply::json({{"embedding", {1.0}}}));
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    REQUIRE(client.embed("hello") == std::vector<float>{0.25f, -1.5f, 3.0f});
    REQUIRE(client.embed("hello", "nomic-embed-text") == std::vector<float>{1.0f});

    auto reqs = s.requests();
    REQUIRE(reqs[0].path == "/api/embeddings");
    REQUIRE(reqs[0].json() == json{{"model", "m1"}, {"prompt", "hello"}});
    REQUIRE(reqs[1].json()["model"] == "nomic-embed-text");
}

TEST_CASE("embed -OpenAI posts the input to /v1/embeddings with a bearer key", "[llm][http][embed]") {
    Server s;
    s.reply(Reply::json({{"data", {{{"embedding", {0.5, 0.75}}}}}}));
    LLMClient client(configFor(LLMProvider::OPENAI, s));

    REQUIRE(client.embed("hello", "text-embedding-3-small") == std::vector<float>{0.5f, 0.75f});
    auto req = s.only();
    REQUIRE(req.path == "/v1/embeddings");
    REQUIRE(req.header("authorization") == "Bearer k1");
    REQUIRE(req.json() == json{{"model", "text-embedding-3-small"}, {"input", "hello"}});
}

TEST_CASE("embed -Anthropic and Gemini refuse without sending anything", "[llm][http][embed]") {
    for (auto p : {LLMProvider::ANTHROPIC, LLMProvider::GEMINI}) {
        Server s;
        LLMClient client(configFor(p, s));
        REQUIRE_THROWS_AS(client.embed("hello"), std::runtime_error);
        REQUIRE(s.requests().empty());
    }
}

TEST_CASE("embed -an HTTP error or a malformed reply throws", "[llm][http][embed]") {
    Server s;
    s.reply(Reply::text("model not found", 404));
    s.reply(Reply::text("{\"embedding\": [1, "));
    s.reply(Reply::json({{"embedding", {"not", "numbers"}}}));
    LLMClient client(configFor(LLMProvider::OLLAMA, s));

    REQUIRE_THROWS_AS(client.embed("a"), std::runtime_error);
    REQUIRE_THROWS_AS(client.embed("b"), std::runtime_error);
    REQUIRE_THROWS_AS(client.embed("c"), std::runtime_error);
    REQUIRE(s.requests().size() == 3);
}

TEST_CASE("forceUnloadModel -asks Ollama to keep the model for zero seconds", "[llm][http]") {
    Server s;
    s.reply(Reply::json({{"done", true}}));
    LLMClient::forceUnloadModel(s.url(), "llava:7b");
    auto req = s.only();
    REQUIRE(req.path == "/api/generate");
    REQUIRE(req.json() == json{{"model", "llava:7b"}, {"keep_alive", 0}});
}

TEST_CASE("forceUnloadModel -nothing listening is logged, not thrown", "[llm][http]") {
    REQUIRE_NOTHROW(LLMClient::forceUnloadModel("http://127.0.0.1:1", "llava:7b"));
}
