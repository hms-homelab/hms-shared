#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "llm_client.h"
#include "../src/llm_tool_format.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace hms;
using namespace hms::tool_format;
using json = nlohmann::json;

// ═══════════════════════════════════════════════════════════════════════════
// toVectorLiteral
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("anthropicAuthHeader -defaults to Anthropic's own x-api-key", "[llm][auth]") {
    LLMConfig c;
    c.api_key = "k1";
    REQUIRE(c.auth_scheme == "x-api-key");
    REQUIRE(LLMClient::anthropicAuthHeader(c) == "x-api-key: k1");
}

TEST_CASE("anthropicText -a thinking block first, then text", "[llm][anthropic]") {
    // Claude Sonnet 5.5's reply shape: the thinking block has no "text", and
    // reading content[0]["text"] threw type_error.302 (cpapdash-ai, 2026-12-01).
    const auto reply = json::parse(R"({"content":[
        {"type":"thinking","thinking":"...","signature":"s"},
        {"type":"text","text":"Your night ","citations":null},
        {"type":"text","text":"was steady."}],"stop_reason":"end_turn"})");
    REQUIRE(LLMClient::anthropicText(reply) == "Your night was steady.");
}

TEST_CASE("anthropicText -no text block, nulls and junk read as empty", "[llm][anthropic]") {
    REQUIRE(LLMClient::anthropicText(json::parse(R"({"content":[{"type":"redacted_thinking","data":"x"}]})")).empty());
    REQUIRE(LLMClient::anthropicText(json::parse(R"({"content":[{"type":"text","text":null}]})")).empty());
    REQUIRE(LLMClient::anthropicText(json::parse(R"({"content":null})")).empty());
    REQUIRE(LLMClient::anthropicText(json::parse(R"({"type":"error"})")).empty());
    REQUIRE(LLMClient::anthropicText(json::parse(R"({"content":["x",1]})")).empty());
}

TEST_CASE("anthropicAuthHeader -bearer sends Authorization and no x-api-key", "[llm][auth]") {
    LLMConfig c;
    c.api_key = "k2";
    c.auth_scheme = "bearer";
    const auto h = LLMClient::anthropicAuthHeader(c);
    REQUIRE(h == "Authorization: Bearer k2");
    REQUIRE(h.find("x-api-key") == std::string::npos);
    c.auth_scheme = "Bearer";
    REQUIRE(LLMClient::anthropicAuthHeader(c) == "Authorization: Bearer k2");
}

TEST_CASE("anthropicAuthHeader -an unknown scheme falls back to x-api-key", "[llm][auth]") {
    LLMConfig c;
    c.api_key = "k3";
    c.auth_scheme = "basic";
    REQUIRE(LLMClient::anthropicAuthHeader(c) == "x-api-key: k3");
}

TEST_CASE("toVectorLiteral -empty vector", "[llm][embed]") {
    REQUIRE(LLMClient::toVectorLiteral({}) == "[]");
}

TEST_CASE("toVectorLiteral -single element", "[llm][embed]") {
    auto s = LLMClient::toVectorLiteral({0.5f});
    REQUIRE(s.front() == '[');
    REQUIRE(s.back() == ']');
    REQUIRE(s.find(',') == std::string::npos);
}

TEST_CASE("toVectorLiteral -multiple elements", "[llm][embed]") {
    auto s = LLMClient::toVectorLiteral({0.1f, 0.2f, 0.3f});
    REQUIRE(s.front() == '[');
    REQUIRE(s.back() == ']');
    // Should have exactly 2 commas
    REQUIRE(std::count(s.begin(), s.end(), ',') == 2);
}

// ═══════════════════════════════════════════════════════════════════════════
// Tool serialization
// ═══════════════════════════════════════════════════════════════════════════

static ToolDefinition sampleTool() {
    return {"get_weather", "Get current weather", json({
        {"type", "object"},
        {"properties", {{"city", {{"type", "string"}}}}},
        {"required", json::array({"city"})}
    })};
}

TEST_CASE("buildOllamaTools -OpenAI-compatible format", "[llm][tools]") {
    auto arr = buildOllamaTools({sampleTool()});
    REQUIRE(arr.size() == 1);
    REQUIRE(arr[0]["type"] == "function");
    REQUIRE(arr[0]["function"]["name"] == "get_weather");
    REQUIRE(arr[0]["function"]["description"] == "Get current weather");
    REQUIRE(arr[0]["function"]["parameters"]["type"] == "object");
}

TEST_CASE("buildOpenAITools -same as Ollama", "[llm][tools]") {
    auto ollama = buildOllamaTools({sampleTool()});
    auto openai = buildOpenAITools({sampleTool()});
    REQUIRE(ollama == openai);
}

TEST_CASE("buildAnthropicTools -uses input_schema", "[llm][tools]") {
    auto arr = buildAnthropicTools({sampleTool()});
    REQUIRE(arr.size() == 1);
    REQUIRE(arr[0].contains("input_schema"));
    REQUIRE(!arr[0].contains("parameters"));
    REQUIRE(arr[0]["name"] == "get_weather");
}

TEST_CASE("buildGeminiTools -wrapped in functionDeclarations", "[llm][tools]") {
    auto arr = buildGeminiTools({sampleTool()});
    REQUIRE(arr.size() == 1);
    REQUIRE(arr[0].contains("functionDeclarations"));
    auto decls = arr[0]["functionDeclarations"];
    REQUIRE(decls.size() == 1);
    REQUIRE(decls[0]["name"] == "get_weather");
}

// ═══════════════════════════════════════════════════════════════════════════
// Forced tool choice
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("applyToolChoice -OpenAI names the function", "[llm][tools][force]") {
    json req;
    applyToolChoice(req, LLMProvider::OPENAI, "explain_leak");
    REQUIRE(req["tool_choice"]["type"] == "function");
    REQUIRE(req["tool_choice"]["function"]["name"] == "explain_leak");
}

TEST_CASE("applyToolChoice -Anthropic sends auto, never tool or any", "[llm][tools][force]") {
    // Claude Sonnet 5.5 answered {"type":"tool"} with HTTP 400 "tool_choice:
    // type \"tool\" and \"any\" are not supported for this model." (2026-12-01).
    json req;
    applyToolChoice(req, LLMProvider::ANTHROPIC, "explain_leak");
    REQUIRE(req["tool_choice"] == json{{"type", "auto"}});
    REQUIRE_FALSE(req["tool_choice"].contains("name"));
}

TEST_CASE("supportsForcedTool -false for Anthropic and Ollama", "[llm][tools][force]") {
    LLMConfig c;
    c.provider = LLMProvider::ANTHROPIC;
    REQUIRE_FALSE(LLMClient(c).supportsForcedTool());
    c.provider = LLMProvider::OLLAMA;
    REQUIRE_FALSE(LLMClient(c).supportsForcedTool());
    c.provider = LLMProvider::OPENAI;
    REQUIRE(LLMClient(c).supportsForcedTool());
}

TEST_CASE("applyPromptCache -Anthropic only, and only when asked", "[llm][cache]") {
    json req;
    applyPromptCache(req, LLMProvider::ANTHROPIC, true);
    REQUIRE(req["cache_control"]["type"] == "ephemeral");

    json off;
    applyPromptCache(off, LLMProvider::ANTHROPIC, false);
    REQUIRE_FALSE(off.contains("cache_control"));

    json other;
    applyPromptCache(other, LLMProvider::OPENAI, true);
    REQUIRE_FALSE(other.contains("cache_control"));
}

TEST_CASE("applyToolChoice -Gemini needs BOTH mode and the allow-list",
          "[llm][tools][force]") {
    json req;
    applyToolChoice(req, LLMProvider::GEMINI, "explain_leak");
    auto cfg = req["toolConfig"]["functionCallingConfig"];
    // mode ANY on its own only means "call something", which would let it pick
    // any tool on the list rather than this one.
    REQUIRE(cfg["mode"] == "ANY");
    REQUIRE(cfg["allowedFunctionNames"].size() == 1);
    REQUIRE(cfg["allowedFunctionNames"][0] == "explain_leak");
}

TEST_CASE("applyToolChoice -Ollama cannot force, and does not pretend to",
          "[llm][tools][force]") {
    json req;
    applyToolChoice(req, LLMProvider::OLLAMA, "explain_leak");
    // /api/chat has no tool_choice. The request must come out untouched rather
    // than carrying a field the server ignores, so the only thing that answers
    // "will this force" is supportsForcedTool().
    REQUIRE(req.empty());
}

TEST_CASE("applyToolChoice -an empty name is a no-op everywhere",
          "[llm][tools][force]") {
    for (auto p : {LLMProvider::OPENAI, LLMProvider::ANTHROPIC,
                   LLMProvider::GEMINI, LLMProvider::OLLAMA}) {
        json req;
        applyToolChoice(req, p, "");
        REQUIRE(req.empty());
    }
}

TEST_CASE("applyToolChoice -leaves the rest of the request alone",
          "[llm][tools][force]") {
    json req = {{"model", "gpt-4.1"}, {"messages", json::array()}};
    applyToolChoice(req, LLMProvider::OPENAI, "explain_leak");
    REQUIRE(req["model"] == "gpt-4.1");
    REQUIRE(req["messages"].is_array());
}

// ═══════════════════════════════════════════════════════════════════════════
// Message serialization
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("buildOllamaMessages -basic roles", "[llm][messages]") {
    std::vector<ChatMessage> msgs = {
        {"system", "You are helpful.", {}, ""},
        {"user", "Hello", {}, ""},
    };
    auto arr = buildOllamaMessages(msgs);
    REQUIRE(arr.size() == 2);
    REQUIRE(arr[0]["role"] == "system");
    REQUIRE(arr[1]["role"] == "user");
    REQUIRE(arr[1]["content"] == "Hello");
}

TEST_CASE("buildOllamaMessages -tool_calls arguments stay an OBJECT", "[llm][messages]") {
    // Ollama rejects the whole request when `arguments` is a JSON string, with
    // an error that reads like a malformed body rather than a type mismatch:
    //   {"error":"Value looks like object, but can't find closing '}' symbol"}
    // The first round never carries tool_calls, so this only breaks on the
    // SECOND round, which is why it went unnoticed until an agent loop ran.
    ChatMessage assistant;
    assistant.role = "assistant";
    assistant.content = "";
    assistant.tool_calls = {{"call_1", "get_night", json({{"date", "2026-08-14"}})}};

    auto arr = buildOllamaMessages({assistant});
    REQUIRE(arr.size() == 1);
    const auto& args = arr[0]["tool_calls"][0]["function"]["arguments"];
    REQUIRE(args.is_object());
    REQUIRE_FALSE(args.is_string());
    REQUIRE(args["date"] == "2026-08-14");
}

TEST_CASE("buildOpenAIMessages -tool_calls arguments stay a STRING", "[llm][messages]") {
    // The mirror of the case above: OpenAI wants the opposite, so the two
    // builders must NOT be collapsed back into one.
    ChatMessage assistant;
    assistant.role = "assistant";
    assistant.tool_calls = {{"call_1", "get_night", json({{"date", "2026-08-14"}})}};

    auto arr = buildOpenAIMessages({assistant});
    const auto& args = arr[0]["tool_calls"][0]["function"]["arguments"];
    REQUIRE(args.is_string());
    REQUIRE(args.get<std::string>().find("2026-08-14") != std::string::npos);
}

TEST_CASE("buildOpenAIMessages -tool result includes tool_call_id", "[llm][messages]") {
    std::vector<ChatMessage> msgs = {
        {"tool", "{\"temp\": 72}", {}, "call_123"},
    };
    auto arr = buildOpenAIMessages(msgs);
    REQUIRE(arr[0]["tool_call_id"] == "call_123");
    REQUIRE(arr[0]["role"] == "tool");
}

TEST_CASE("buildAnthropicMessages -system extracted", "[llm][messages]") {
    std::vector<ChatMessage> msgs = {
        {"system", "Be concise.", {}, ""},
        {"user", "Hi", {}, ""},
    };
    auto result = buildAnthropicMessages(msgs);
    REQUIRE(result.system_prompt == "Be concise.");
    REQUIRE(result.messages.size() == 1);
    REQUIRE(result.messages[0]["role"] == "user");
}

TEST_CASE("buildAnthropicMessages -tool result as user content block", "[llm][messages]") {
    std::vector<ChatMessage> msgs = {
        {"tool", "72 degrees", {}, "toolu_abc"},
    };
    auto result = buildAnthropicMessages(msgs);
    REQUIRE(result.messages.size() == 1);
    REQUIRE(result.messages[0]["role"] == "user");
    auto content = result.messages[0]["content"];
    REQUIRE(content[0]["type"] == "tool_result");
    REQUIRE(content[0]["tool_use_id"] == "toolu_abc");
}

TEST_CASE("buildAnthropicMessages -assistant with tool_calls", "[llm][messages]") {
    ToolCall tc;
    tc.id = "toolu_123";
    tc.name = "get_weather";
    tc.arguments = {{"city", "NYC"}};
    std::vector<ChatMessage> msgs = {
        {"assistant", "", {tc}, ""},
    };
    auto result = buildAnthropicMessages(msgs);
    auto content = result.messages[0]["content"];
    REQUIRE(content.size() == 1);
    REQUIRE(content[0]["type"] == "tool_use");
    REQUIRE(content[0]["id"] == "toolu_123");
    REQUIRE(content[0]["name"] == "get_weather");
    REQUIRE(content[0]["input"]["city"] == "NYC");
}

TEST_CASE("buildGeminiMessages -role mapping", "[llm][messages]") {
    std::vector<ChatMessage> msgs = {
        {"user", "Hi", {}, ""},
        {"assistant", "Hello!", {}, ""},
    };
    auto arr = buildGeminiMessages(msgs);
    REQUIRE(arr[0]["role"] == "user");
    REQUIRE(arr[1]["role"] == "model");
    REQUIRE(arr[1]["parts"][0]["text"] == "Hello!");
}

TEST_CASE("buildGeminiMessages -system messages skipped", "[llm][messages]") {
    std::vector<ChatMessage> msgs = {
        {"system", "Ignored", {}, ""},
        {"user", "Hi", {}, ""},
    };
    auto arr = buildGeminiMessages(msgs);
    REQUIRE(arr.size() == 1);
    REQUIRE(arr[0]["role"] == "user");
}

TEST_CASE("buildGeminiMessages -tool result as functionResponse", "[llm][messages]") {
    std::vector<ChatMessage> msgs = {
        {"tool", "{\"temp\": 72}", {}, "get_weather"},
    };
    auto arr = buildGeminiMessages(msgs);
    REQUIRE(arr[0]["role"] == "function");
    REQUIRE(arr[0]["parts"][0]["functionResponse"]["name"] == "get_weather");
    REQUIRE(arr[0]["parts"][0]["functionResponse"]["response"]["temp"] == 72);
}

// ═══════════════════════════════════════════════════════════════════════════
// Response parsing
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("parseOllamaToolResponse -text only", "[llm][parse]") {
    json j = {{"message", {{"role", "assistant"}, {"content", "Hello!"}}}};
    auto r = parseOllamaToolResponse(j);
    REQUIRE(r.text == "Hello!");
    REQUIRE(r.tool_calls.empty());
    REQUIRE(r.stop_reason == "stop");
}

TEST_CASE("parseOllamaToolResponse -tool call", "[llm][parse]") {
    json j = {{"message", {
        {"role", "assistant"},
        {"content", ""},
        {"tool_calls", json::array({
            {{"function", {{"name", "get_weather"}, {"arguments", {{"city", "NYC"}}}}}}
        })}
    }}};
    auto r = parseOllamaToolResponse(j);
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].name == "get_weather");
    REQUIRE(r.tool_calls[0].arguments["city"] == "NYC");
    REQUIRE(r.stop_reason == "tool_calls");
}

TEST_CASE("parseOpenAIToolResponse -tool call with string arguments", "[llm][parse]") {
    json j = {{"choices", json::array({
        {{"finish_reason", "tool_calls"},
         {"message", {
            {"role", "assistant"},
            {"content", nullptr},
            {"tool_calls", json::array({
                {{"id", "call_abc"}, {"type", "function"},
                 {"function", {{"name", "get_weather"}, {"arguments", "{\"city\":\"NYC\"}"}}}}
            })}
         }}}
    })}};
    auto r = parseOpenAIToolResponse(j);
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].id == "call_abc");
    REQUIRE(r.tool_calls[0].name == "get_weather");
    REQUIRE(r.tool_calls[0].arguments["city"] == "NYC");
    REQUIRE(r.stop_reason == "tool_calls");
}

TEST_CASE("parseOpenAIToolResponse -text response", "[llm][parse]") {
    json j = {{"choices", json::array({
        {{"finish_reason", "stop"},
         {"message", {{"role", "assistant"}, {"content", "The weather is 72F."}}}}
    })}};
    auto r = parseOpenAIToolResponse(j);
    REQUIRE(r.text == "The weather is 72F.");
    REQUIRE(r.tool_calls.empty());
    REQUIRE(r.stop_reason == "stop");
}

TEST_CASE("parseAnthropicToolResponse -tool_use block", "[llm][parse]") {
    json j = {
        {"stop_reason", "tool_use"},
        {"content", json::array({
            {{"type", "text"}, {"text", "Let me check the weather."}},
            {{"type", "tool_use"}, {"id", "toolu_abc"}, {"name", "get_weather"},
             {"input", {{"city", "NYC"}}}}
        })}
    };
    auto r = parseAnthropicToolResponse(j);
    REQUIRE(r.text == "Let me check the weather.");
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].id == "toolu_abc");
    REQUIRE(r.tool_calls[0].name == "get_weather");
    REQUIRE(r.stop_reason == "tool_use");
}

TEST_CASE("parseAnthropicToolResponse -end_turn text only", "[llm][parse]") {
    json j = {
        {"stop_reason", "end_turn"},
        {"content", json::array({
            {{"type", "text"}, {"text", "The weather is 72F."}}
        })}
    };
    auto r = parseAnthropicToolResponse(j);
    REQUIRE(r.text == "The weather is 72F.");
    REQUIRE(r.tool_calls.empty());
    REQUIRE(r.stop_reason == "end_turn");
}

TEST_CASE("parseAnthropicToolResponse -keeps the content blocks as returned", "[llm][parse]") {
    json content = json::array({
        {{"type", "thinking"}, {"thinking", ""}, {"signature", "sig-abc"}},
        {{"type", "tool_use"}, {"id", "toolu_1"}, {"name", "disk_usage"},
         {"input", {{"mount", "/mnt/data"}}}}
    });
    auto r = parseAnthropicToolResponse({{"stop_reason", "tool_use"}, {"content", content}});
    REQUIRE(r.provider_content == content);
    REQUIRE(r.tool_calls.size() == 1);
}

// ─── Claude Sonnet 5.5 response shapes (fixtures are synthetic, no user data) ──

static json anthropicFixture(const std::string& name) {
    std::ifstream f(std::string(LLM_FIXTURE_DIR) + "/" + name);
    REQUIRE(f.good());
    return json::parse(f);
}

TEST_CASE("anthropicResponseText -thinking block first, text after", "[llm][parse][anthropic]") {
    // The summary failure of 2026-12-01: content[0] is a thinking block, so
    // content[0]["text"] was null and threw type_error.302.
    std::string problem;
    auto t = anthropicResponseText(anthropicFixture("anthropic_thinking_then_text.json"), problem);
    REQUIRE(t);
    REQUIRE(*t == "Your night looked steady. Leak stayed low.");
    REQUIRE(problem.empty());
}

TEST_CASE("anthropicResponseText -redacted thinking, fallback and null fields tolerated",
          "[llm][parse][anthropic]") {
    std::string problem;
    auto t = anthropicResponseText(anthropicFixture("anthropic_odd_blocks_nulls.json"), problem);
    REQUIRE(t);
    REQUIRE(*t == "First part. Second part.");
}

TEST_CASE("anthropicResponseText -max_tokens spent on thinking is no text, and says so",
          "[llm][parse][anthropic]") {
    std::string problem;
    auto t = anthropicResponseText(anthropicFixture("anthropic_max_tokens_thinking_only.json"), problem);
    REQUIRE_FALSE(t);
    REQUIRE(problem.find("max_tokens") != std::string::npos);
}

TEST_CASE("anthropicResponseText -max_tokens with text returns the text", "[llm][parse][anthropic]") {
    std::string problem;
    json j = {{"stop_reason", "max_tokens"},
              {"content", json::array({{{"type", "thinking"}, {"thinking", ""}, {"signature", "s"}},
                                       {{"type", "text"}, {"text", "Cut"}}})}};
    auto t = anthropicResponseText(j, problem);
    REQUIRE(t);
    REQUIRE(*t == "Cut");
    REQUIRE(problem.find("cut short") != std::string::npos);
}

TEST_CASE("anthropicResponseText -refusal with a null category", "[llm][parse][anthropic]") {
    std::string problem;
    auto t = anthropicResponseText(anthropicFixture("anthropic_refusal_null_category.json"), problem);
    REQUIRE_FALSE(t);
    REQUIRE(problem == "refusal");
}

TEST_CASE("anthropicResponseText -an error body is its message", "[llm][parse][anthropic]") {
    std::string problem;
    auto t = anthropicResponseText(anthropicFixture("anthropic_error_tool_choice.json"), problem);
    REQUIRE_FALSE(t);
    REQUIRE(problem.find("tool_choice") != std::string::npos);
}

TEST_CASE("anthropicResponseText -not an object never throws", "[llm][parse][anthropic]") {
    std::string problem;
    REQUIRE_FALSE(anthropicResponseText(json(nullptr), problem));
    REQUIRE_FALSE(anthropicResponseText(json::array(), problem));
    REQUIRE_FALSE(anthropicResponseText(json{{"content", nullptr}, {"stop_reason", nullptr}}, problem));
}

TEST_CASE("parseAnthropicToolResponse -thinking, text in two blocks, tool_use, nulls",
          "[llm][parse][anthropic]") {
    auto j = anthropicFixture("anthropic_tool_use_with_thinking.json");
    LLMToolResponse r;
    REQUIRE_NOTHROW(r = parseAnthropicToolResponse(j));
    REQUIRE(r.text == "Checking. Your nights first.");
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].name == "get_nights");
    REQUIRE(r.tool_calls[0].arguments == json{{"days", 30}});
    REQUIRE(r.stop_reason == "tool_use");
    REQUIRE(r.provider_content == j["content"]);
}

TEST_CASE("parseAnthropicToolResponse -null stop_reason and null fields never throw",
          "[llm][parse][anthropic]") {
    json j = {{"stop_reason", nullptr},
              {"content", json::array({{{"type", "text"}, {"text", nullptr}},
                                       {{"type", "tool_use"}, {"id", nullptr}, {"name", "x"},
                                        {"input", nullptr}},
                                       nullptr})}};
    LLMToolResponse r;
    REQUIRE_NOTHROW(r = parseAnthropicToolResponse(j));
    REQUIRE(r.stop_reason.empty());
    REQUIRE_FALSE(r.text);
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].arguments == json::object());
}

TEST_CASE("buildAnthropicMessages -assistant provider_content is sent back unchanged", "[llm][messages]") {
    json content = json::array({
        {{"type", "thinking"}, {"thinking", ""}, {"signature", "sig-abc"}},
        {{"type", "tool_use"}, {"id", "toolu_1"}, {"name", "disk_usage"},
         {"input", {{"mount", "/mnt/data"}}}}
    });
    ToolCall tc;
    tc.id = "toolu_1";
    tc.name = "disk_usage";
    tc.arguments = {{"mount", "/mnt/data"}};
    ChatMessage m{"assistant", "", {tc}, ""};
    m.provider_content = content;
    auto result = buildAnthropicMessages({m});
    REQUIRE(result.messages.size() == 1);
    REQUIRE(result.messages[0]["role"] == "assistant");
    REQUIRE(result.messages[0]["content"] == content);
}

TEST_CASE("parseGeminiToolResponse -functionCall", "[llm][parse]") {
    json j = {{"candidates", json::array({
        {{"finishReason", "STOP"},
         {"content", {{"parts", json::array({
            {{"functionCall", {{"name", "get_weather"}, {"args", {{"city", "NYC"}}}}}}
         })}}}}
    })}};
    auto r = parseGeminiToolResponse(j);
    REQUIRE(r.tool_calls.size() == 1);
    REQUIRE(r.tool_calls[0].name == "get_weather");
    REQUIRE(r.tool_calls[0].arguments["city"] == "NYC");
}

TEST_CASE("parseGeminiToolResponse -text", "[llm][parse]") {
    json j = {{"candidates", json::array({
        {{"finishReason", "STOP"},
         {"content", {{"parts", json::array({
            {{"text", "72 degrees"}}
         })}}}}
    })}};
    auto r = parseGeminiToolResponse(j);
    REQUIRE(r.text == "72 degrees");
    REQUIRE(r.tool_calls.empty());
}

// ═══════════════════════════════════════════════════════════════════════════
// Embedding response parsing
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("parseOllamaEmbedding -extracts float vector", "[llm][embed]") {
    json j = {{"embedding", json::array({0.1, 0.2, 0.3})}};
    auto vec = parseOllamaEmbedding(j);
    REQUIRE(vec.size() == 3);
    REQUIRE_THAT(vec[0], Catch::Matchers::WithinAbs(0.1, 0.001));
    REQUIRE_THAT(vec[2], Catch::Matchers::WithinAbs(0.3, 0.001));
}

TEST_CASE("parseOllamaEmbedding -empty when no embedding key", "[llm][embed]") {
    json j = {{"error", "model not found"}};
    auto vec = parseOllamaEmbedding(j);
    REQUIRE(vec.empty());
}

TEST_CASE("parseOpenAIEmbedding -extracts from data[0].embedding", "[llm][embed]") {
    json j = {{"data", json::array({
        {{"embedding", json::array({0.4, 0.5, 0.6})}, {"index", 0}}
    })}};
    auto vec = parseOpenAIEmbedding(j);
    REQUIRE(vec.size() == 3);
    REQUIRE_THAT(vec[1], Catch::Matchers::WithinAbs(0.5, 0.001));
}

TEST_CASE("parseOpenAIEmbedding -empty when no data", "[llm][embed]") {
    json j = {{"error", {{"message", "invalid"}}}};
    auto vec = parseOpenAIEmbedding(j);
    REQUIRE(vec.empty());
}

// ═══════════════════════════════════════════════════════════════════════════
// Stream parsing
//
// Frames below are shaped as the providers actually send them. The cases that
// matter most are the ones that must NOT yield text: a stream carries far more
// framing than prose, and anything mistaken for prose ends up on a user's
// screen.
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("parseStreamLine -Ollama content frame", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::OLLAMA,
        R"({"model":"gpt-oss:120b-cloud","message":{"role":"assistant","content":"Your AHI"},"done":false})");
    REQUIRE(d.has_value());
    REQUIRE(*d == "Your AHI");
}

TEST_CASE("parseStreamLine -Ollama final done frame carries no text", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::OLLAMA,
        R"({"model":"m","message":{"role":"assistant","content":""},"done":true,"total_duration":51})");
    REQUIRE_FALSE(d.has_value());
}

TEST_CASE("parseStreamLine -Ollama thinking field is NOT answer text", "[llm][stream]") {
    // Captured from gpt-oss:120b on the relay 2026-08-14. Reasoning models on
    // Ollama emit `thinking` alongside an EMPTY `content` for the whole
    // reasoning phase (119 such frames in one measured turn). Emitting it would
    // put the model's private planning in front of the user.
    auto d = parseStreamLine(LLMProvider::OLLAMA,
        R"({"model":"gpt-oss:120b","message":{"role":"assistant","content":"","thinking":"We just need to respond"},"done":false})");
    REQUIRE_FALSE(d.has_value());
}

TEST_CASE("parseStreamLine -Ollama takes no SSE framing", "[llm][stream]") {
    // Ollama is NDJSON. A data: prefix would mean we pointed the wrong parser
    // at the stream, and it must not silently half-work.
    auto d = parseStreamLine(LLMProvider::OLLAMA,
        R"(data: {"message":{"content":"hi"}})");
    REQUIRE_FALSE(d.has_value());
}

TEST_CASE("parseStreamLine -OpenAI delta", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::OPENAI,
        R"(data: {"choices":[{"index":0,"delta":{"content":"was 4.1"},"finish_reason":null}]})");
    REQUIRE(d.has_value());
    REQUIRE(*d == "was 4.1");
}

TEST_CASE("parseStreamLine -OpenAI role-only opening frame", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::OPENAI,
        R"(data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]})");
    REQUIRE_FALSE(d.has_value());
}

TEST_CASE("parseStreamLine -OpenAI [DONE] sentinel is not JSON", "[llm][stream]") {
    REQUIRE_FALSE(parseStreamLine(LLMProvider::OPENAI, "data: [DONE]").has_value());
}

TEST_CASE("parseStreamLine -OpenAI finish frame", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::OPENAI,
        R"(data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})");
    REQUIRE_FALSE(d.has_value());
}

TEST_CASE("parseStreamLine -Anthropic text_delta", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::ANTHROPIC,
        R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"last night"}})");
    REQUIRE(d.has_value());
    REQUIRE(*d == "last night");
}

TEST_CASE("parseStreamLine -Anthropic thinking_delta is NOT answer text", "[llm][stream]") {
    // Rides the same channel as prose. Emitting it would put the model's
    // reasoning in front of the user.
    auto d = parseStreamLine(LLMProvider::ANTHROPIC,
        R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}})");
    REQUIRE_FALSE(d.has_value());
}

TEST_CASE("parseStreamLine -Anthropic input_json_delta is NOT answer text", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::ANTHROPIC,
        R"(data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"a\":"}})");
    REQUIRE_FALSE(d.has_value());
}

TEST_CASE("parseStreamLine -Anthropic non-delta events", "[llm][stream]") {
    REQUIRE_FALSE(parseStreamLine(LLMProvider::ANTHROPIC,
        R"(data: {"type":"message_start","message":{"id":"msg_1"}})").has_value());
    REQUIRE_FALSE(parseStreamLine(LLMProvider::ANTHROPIC,
        R"(data: {"type":"message_stop"})").has_value());
    REQUIRE_FALSE(parseStreamLine(LLMProvider::ANTHROPIC, "event: content_block_delta").has_value());
}

TEST_CASE("parseStreamLine -Gemini single part", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::GEMINI,
        R"(data: {"candidates":[{"content":{"parts":[{"text":"Tuesday"}],"role":"model"}}]})");
    REQUIRE(d.has_value());
    REQUIRE(*d == "Tuesday");
}

TEST_CASE("parseStreamLine -Gemini concatenates multiple parts in order", "[llm][stream]") {
    auto d = parseStreamLine(LLMProvider::GEMINI,
        R"(data: {"candidates":[{"content":{"parts":[{"text":"Tues"},{"text":"day"}]}}]})");
    REQUIRE(d.has_value());
    REQUIRE(*d == "Tuesday");
}

TEST_CASE("parseStreamLine -SSE noise yields nothing", "[llm][stream]") {
    for (auto provider : {LLMProvider::OPENAI, LLMProvider::ANTHROPIC, LLMProvider::GEMINI}) {
        REQUIRE_FALSE(parseStreamLine(provider, "").has_value());          // separator
        REQUIRE_FALSE(parseStreamLine(provider, ": keep-alive").has_value());  // comment
        REQUIRE_FALSE(parseStreamLine(provider, "id: 42").has_value());    // unused field
        REQUIRE_FALSE(parseStreamLine(provider, "data:").has_value());     // empty payload
    }
}

TEST_CASE("parseStreamLine -data: with no space after the colon", "[llm][stream]") {
    // The space is optional in the SSE spec even though every provider sends it.
    auto d = parseStreamLine(LLMProvider::OPENAI,
        R"(data:{"choices":[{"delta":{"content":"x"}}]})");
    REQUIRE(d.has_value());
    REQUIRE(*d == "x");
}

TEST_CASE("parseStreamLine -malformed JSON does not throw", "[llm][stream]") {
    // A truncated frame must cost one fragment, never the whole answer.
    REQUIRE_FALSE(parseStreamLine(LLMProvider::OPENAI, R"(data: {"choices":[{"del)").has_value());
    REQUIRE_FALSE(parseStreamLine(LLMProvider::OLLAMA, "{not json at all").has_value());
}

TEST_CASE("parseStreamLine -empty content string is not a delta", "[llm][stream]") {
    // Emitting these would fire the consumer's callback for nothing.
    REQUIRE_FALSE(parseStreamLine(LLMProvider::OPENAI,
        R"(data: {"choices":[{"delta":{"content":""}}]})").has_value());
    REQUIRE_FALSE(parseStreamLine(LLMProvider::OLLAMA,
        R"({"message":{"content":""},"done":false})").has_value());
}

TEST_CASE("parseStreamLine -whitespace-only content IS a delta", "[llm][stream]") {
    // The space between two words arrives as its own frame. Dropping it would
    // run the answer together.
    auto d = parseStreamLine(LLMProvider::OPENAI,
        R"(data: {"choices":[{"delta":{"content":" "}}]})");
    REQUIRE(d.has_value());
    REQUIRE(*d == " ");
}

// ═══════════════════════════════════════════════════════════════════════════
// OpenAIToolStream (generateStreamWithTools)
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("OpenAIToolStream -a tool call assembled from its fragments", "[llm][stream][tools]") {
    OpenAIToolStream s;
    REQUIRE_FALSE(s.feed(R"(data: {"choices":[{"delta":{"role":"assistant","content":null}}]})"));
    REQUIRE_FALSE(s.feed(R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_night","arguments":""}}]}}]})"));
    REQUIRE_FALSE(s.feed(R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"da"}}]}}]})"));
    REQUIRE_FALSE(s.feed(R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"te\":\"2026-09-30\"}"}}]}}]})"));
    REQUIRE_FALSE(s.feed(R"(data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]})"));
    REQUIRE_FALSE(s.feed("data: [DONE]"));

    auto calls = s.toolCalls();
    REQUIRE(calls.size() == 1);
    REQUIRE(calls[0].id == "call_1");
    REQUIRE(calls[0].name == "get_night");
    REQUIRE(calls[0].arguments["date"] == "2026-09-30");
    REQUIRE(s.finishReason() == "tool_calls");
}

TEST_CASE("OpenAIToolStream -an answer streams as text with no calls", "[llm][stream][tools]") {
    OpenAIToolStream s;
    std::string text;
    for (const char* line : {
             R"(data: {"choices":[{"delta":{"role":"assistant","content":""}}]})",
             R"(data: {"choices":[{"delta":{"content":"Your AHI"}}]})",
             "",
             R"(data: {"choices":[{"delta":{"content":" was 1.5."}}]})",
             R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})"}) {
        if (auto d = s.feed(line)) text += *d;
    }
    REQUIRE(text == "Your AHI was 1.5.");
    REQUIRE(s.toolCalls().empty());
    REQUIRE(s.finishReason() == "stop");
}

TEST_CASE("OpenAIToolStream -parallel calls keep their order by index", "[llm][stream][tools]") {
    OpenAIToolStream s;
    s.feed(R"(data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"b","function":{"name":"two","arguments":"{}"}}]}}]})");
    s.feed(R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"one","arguments":"{\"x\":1}"}}]}}]})");
    auto calls = s.toolCalls();
    REQUIRE(calls.size() == 2);
    REQUIRE(calls[0].name == "one");
    REQUIRE(calls[0].arguments["x"] == 1);
    REQUIRE(calls[1].name == "two");
}

TEST_CASE("OpenAIToolStream -unparseable arguments keep the call, empty", "[llm][stream][tools]") {
    OpenAIToolStream s;
    s.feed(R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"one","arguments":"{\"x\":"}}]}}]})");
    s.feed("data: {not json");
    auto calls = s.toolCalls();
    REQUIRE(calls.size() == 1);
    REQUIRE(calls[0].arguments.is_object());
    REQUIRE(calls[0].arguments.empty());
}

// Real gpt-4.1 streams, recorded 2026-10-02 against the chat completions API
// with one tool offered: the round that calls the tool, and the round that
// answers from its result (cut off by max_completion_tokens).
namespace {
std::vector<std::string> fixtureLines(const std::string& name) {
    std::ifstream in(std::string(LLM_FIXTURE_DIR) + "/" + name);
    REQUIRE(in.good());
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}
}  // namespace

TEST_CASE("OpenAIToolStream -a recorded tool-call round", "[llm][stream][tools]") {
    OpenAIToolStream s;
    std::string text;
    for (const auto& line : fixtureLines("openai_stream_tool_call.sse")) {
        if (auto d = s.feed(line)) text += *d;
    }
    REQUIRE(text.empty());
    auto calls = s.toolCalls();
    REQUIRE(calls.size() == 1);
    REQUIRE(calls[0].name == "get_night");
    REQUIRE(calls[0].id.rfind("call_", 0) == 0);
    REQUIRE(calls[0].arguments["date"] == "2026-09-30");
    REQUIRE(s.finishReason() == "tool_calls");
}

TEST_CASE("OpenAIToolStream -a recorded answer round", "[llm][stream][tools]") {
    OpenAIToolStream s;
    std::string text;
    int deltas = 0;
    for (const auto& line : fixtureLines("openai_stream_text_after_tool.sse")) {
        if (auto d = s.feed(line)) { text += *d; ++deltas; }
    }
    REQUIRE(text.rfind("On", 0) == 0);
    REQUIRE(text.find("1.49") != std::string::npos);
    REQUIRE(deltas > 10);
    REQUIRE(s.toolCalls().empty());
    REQUIRE(s.finishReason() == "length");
}

// Against the real API, and only when OPENAI_API_KEY is set: a tool round,
// then the answer round streamed. Skipped everywhere else.
TEST_CASE("generateStreamWithTools -live OpenAI, a tool round then a streamed answer",
          "[llm][stream][tools][live]") {
    const char* key = std::getenv("OPENAI_API_KEY");
    if (!key || !*key) {
        SUCCEED("OPENAI_API_KEY not set: skipped");
        return;
    }
    LLMConfig cfg;
    cfg.provider = LLMProvider::OPENAI;
    cfg.endpoint = "https://api.openai.com";
    cfg.model = "gpt-4.1";
    cfg.api_key = key;
    cfg.max_tokens = 120;
    LLMClient client(cfg);

    ToolDefinition night{"get_night", "One night of CPAP data",
                         json{{"type", "object"},
                              {"properties", {{"date", {{"type", "string"}}}}},
                              {"required", {"date"}}}};
    std::vector<ChatMessage> messages{{"user", "How was my night of 2026-09-30?", {}, ""}};

    int deltas = 0;
    auto first = client.generateStreamWithTools(messages, {night},
                                                [&](const std::string&) { ++deltas; return true; });
    REQUIRE(first.tool_calls.size() == 1);
    REQUIRE(first.tool_calls[0].name == "get_night");
    REQUIRE(first.tool_calls[0].arguments["date"] == "2026-09-30");

    messages.push_back({"assistant", "", first.tool_calls, ""});
    messages.push_back({"tool", R"({"ahi":"1.49","hours":"4.03"})", {}, first.tool_calls[0].id});
    std::string streamed;
    auto second = client.generateStreamWithTools(
        messages, {night}, [&](const std::string& d) { streamed += d; ++deltas; return true; });
    REQUIRE(second.tool_calls.empty());
    REQUIRE(deltas > 3);
    REQUIRE(second.text.has_value());
    REQUIRE(*second.text == streamed);
    REQUIRE(streamed.find("1.49") != std::string::npos);

    // The consumer's stop button ends the transfer and says so.
    int seen = 0;
    auto stopped = client.generateStreamWithTools(
        messages, {night}, [&](const std::string&) { return ++seen < 2; });
    REQUIRE(stopped.stopped_by_consumer);
    REQUIRE(stopped.tool_calls.empty());
}

TEST_CASE("generateStreamWithTools -a provider without streaming reports nothing on failure",
          "[llm][stream][tools]") {
    LLMConfig cfg;
    cfg.provider = LLMProvider::OLLAMA;
    cfg.endpoint = "http://127.0.0.1:1";   // nothing listens: the buffered path fails fast
    cfg.connect_timeout_seconds = 1;
    LLMClient client(cfg);
    REQUIRE_FALSE(client.supportsStreamingTools());
    int deltas = 0;
    auto r = client.generateStreamWithTools({{"user", "hi", {}, ""}}, {},
                                            [&](const std::string&) { ++deltas; return true; });
    REQUIRE_FALSE(r.text.has_value());
    REQUIRE(r.tool_calls.empty());
    REQUIRE(deltas == 0);

    LLMConfig oa;
    oa.provider = LLMProvider::OPENAI;
    REQUIRE(LLMClient(oa).supportsStreamingTools());
}

// ═══════════════════════════════════════════════════════════════════════════
// Usage: what one call was billed for (v1.8.0)
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("parseUsage -Anthropic keeps cache write and cache read apart", "[llm][usage]") {
    auto j = json::parse(R"({"usage":{"input_tokens":812,"cache_creation_input_tokens":1030120,
        "cache_read_input_tokens":0,"output_tokens":312}})");
    auto u = parseUsage(LLMProvider::ANTHROPIC, j);
    REQUIRE(u.reported);
    REQUIRE(u.input_tokens == 812);
    REQUIRE(u.cache_write_tokens == 1030120);
    REQUIRE(u.cache_read_tokens == 0);
    REQUIRE(u.output_tokens == 312);
}

TEST_CASE("parseUsage -OpenAI subtracts cached tokens from the prompt", "[llm][usage]") {
    auto j = json::parse(R"({"usage":{"prompt_tokens":1000,"completion_tokens":50,
        "prompt_tokens_details":{"cached_tokens":600}}})");
    auto u = parseUsage(LLMProvider::OPENAI, j);
    REQUIRE(u.reported);
    REQUIRE(u.input_tokens == 400);
    REQUIRE(u.cache_read_tokens == 600);
    REQUIRE(u.cache_write_tokens == 0);
    REQUIRE(u.output_tokens == 50);
}

TEST_CASE("parseUsage -Ollama native counts, no cache", "[llm][usage]") {
    auto j = json::parse(R"({"message":{"content":"hi"},"done":true,
        "prompt_eval_count":277,"eval_count":501})");
    auto u = parseUsage(LLMProvider::OLLAMA, j);
    REQUIRE(u.reported);
    REQUIRE(u.input_tokens == 277);
    REQUIRE(u.output_tokens == 501);
    REQUIRE(u.cache_read_tokens == 0);
    REQUIRE(u.cache_write_tokens == 0);
}

TEST_CASE("parseUsage -Gemini adds thinking to output and subtracts the cache", "[llm][usage]") {
    auto j = json::parse(R"({"usageMetadata":{"promptTokenCount":900,"cachedContentTokenCount":100,
        "candidatesTokenCount":40,"thoughtsTokenCount":60}})");
    auto u = parseUsage(LLMProvider::GEMINI, j);
    REQUIRE(u.input_tokens == 800);
    REQUIRE(u.cache_read_tokens == 100);
    REQUIRE(u.output_tokens == 100);
}

TEST_CASE("parseUsage -a body with no usage is not reported, not free", "[llm][usage]") {
    for (auto p : {LLMProvider::OLLAMA, LLMProvider::OPENAI, LLMProvider::ANTHROPIC,
                   LLMProvider::GEMINI}) {
        auto u = parseUsage(p, json::parse(R"({"choices":[],"content":[]})"));
        REQUIRE_FALSE(u.reported);
        REQUIRE(u.input_tokens == 0);
    }
}

TEST_CASE("tool response parsers carry the usage", "[llm][usage][tools]") {
    auto a = parseAnthropicToolResponse(json::parse(
        R"({"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",
            "usage":{"input_tokens":10,"cache_read_input_tokens":20,"output_tokens":3}})"));
    REQUIRE(a.usage.reported);
    REQUIRE(a.usage.cache_read_tokens == 20);
    auto o = parseOpenAIToolResponse(json::parse(
        R"({"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":7,"completion_tokens":2}})"));
    REQUIRE(o.usage.input_tokens == 7);
    REQUIRE(o.usage.output_tokens == 2);
    auto l = parseOllamaToolResponse(json::parse(
        R"({"message":{"content":"ok"},"prompt_eval_count":5,"eval_count":4})"));
    REQUIRE(l.usage.input_tokens == 5);
    REQUIRE(l.usage.output_tokens == 4);
}

TEST_CASE("feedStreamUsage -Anthropic message_start then message_delta", "[llm][usage][stream]") {
    LLMUsage u;
    feedStreamUsage(LLMProvider::ANTHROPIC, "event: message_start", u);
    REQUIRE_FALSE(u.reported);
    feedStreamUsage(LLMProvider::ANTHROPIC,
        R"(data: {"type":"message_start","message":{"usage":{"input_tokens":12,"cache_creation_input_tokens":3000,"cache_read_input_tokens":15000,"output_tokens":1}}})", u);
    feedStreamUsage(LLMProvider::ANTHROPIC,
        R"(data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}})", u);
    feedStreamUsage(LLMProvider::ANTHROPIC,
        R"(data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":87}})", u);
    REQUIRE(u.reported);
    REQUIRE(u.input_tokens == 12);
    REQUIRE(u.cache_write_tokens == 3000);
    REQUIRE(u.cache_read_tokens == 15000);
    REQUIRE(u.output_tokens == 87);
}

TEST_CASE("feedStreamUsage -OpenAI usage chunk, nulls on the others", "[llm][usage][stream]") {
    LLMUsage u;
    feedStreamUsage(LLMProvider::OPENAI,
        R"(data: {"choices":[{"delta":{"content":"Hi"}}],"usage":null})", u);
    REQUIRE_FALSE(u.reported);
    feedStreamUsage(LLMProvider::OPENAI,
        R"(data: {"choices":[],"usage":{"prompt_tokens":300,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":100}}})", u);
    feedStreamUsage(LLMProvider::OPENAI, "data: [DONE]", u);
    REQUIRE(u.reported);
    REQUIRE(u.input_tokens == 200);
    REQUIRE(u.cache_read_tokens == 100);
    REQUIRE(u.output_tokens == 20);
}

TEST_CASE("feedStreamUsage -Ollama only the done frame counts", "[llm][usage][stream]") {
    LLMUsage u;
    feedStreamUsage(LLMProvider::OLLAMA, R"({"message":{"content":"Hi"},"done":false})", u);
    REQUIRE_FALSE(u.reported);
    feedStreamUsage(LLMProvider::OLLAMA,
        R"({"message":{"content":""},"done":true,"prompt_eval_count":40,"eval_count":9})", u);
    REQUIRE(u.input_tokens == 40);
    REQUIRE(u.output_tokens == 9);
}

TEST_CASE("feedStreamUsage -a malformed line changes nothing", "[llm][usage][stream]") {
    LLMUsage u;
    u.input_tokens = 5;
    u.reported = true;
    feedStreamUsage(LLMProvider::ANTHROPIC, "data: {not json", u);
    feedStreamUsage(LLMProvider::OLLAMA, "", u);
    REQUIRE(u.input_tokens == 5);
}

TEST_CASE("feedStreamUsage -Gemini takes the usageMetadata of the latest chunk", "[llm][usage][stream]") {
    LLMUsage u;
    feedStreamUsage(LLMProvider::GEMINI,
                    R"(data: {"usageMetadata":{"promptTokenCount":50,"cachedContentTokenCount":20,"candidatesTokenCount":3}})",
                    u);
    REQUIRE(u.reported);
    REQUIRE(u.input_tokens == 30);
    REQUIRE(u.cache_read_tokens == 20);
    REQUIRE(u.output_tokens == 3);

    feedStreamUsage(LLMProvider::GEMINI,
                    R"(data: {"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":8}})", u);
    REQUIRE(u.output_tokens == 8);
    REQUIRE(u.cache_read_tokens == 0);

    // A chunk without counts leaves the last ones alone.
    feedStreamUsage(LLMProvider::GEMINI, R"(data: {"candidates":[]})", u);
    feedStreamUsage(LLMProvider::GEMINI, R"(data: {"usageMetadata":{}})", u);
    REQUIRE(u.output_tokens == 8);
}

// ═══════════════════════════════════════════════════════════════════════════
// Message shapes not covered above
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("buildAnthropicMessages -assistant text goes before its tool_use blocks", "[llm][messages]") {
    ToolCall tc{"toolu_9", "get_night", {{"date", "d"}}};
    auto result = buildAnthropicMessages({{"assistant", "Let me check.", {tc}, ""}});
    auto content = result.messages[0]["content"];
    REQUIRE(content.size() == 2);
    REQUIRE(content[0] == json{{"type", "text"}, {"text", "Let me check."}});
    REQUIRE(content[1]["type"] == "tool_use");
    REQUIRE(result.system_prompt.empty());
}

TEST_CASE("buildGeminiMessages -a tool result that is not JSON is wrapped as a result", "[llm][messages]") {
    auto arr = buildGeminiMessages({{"tool", "72 degrees", {}, "get_weather"}});
    REQUIRE(arr[0]["parts"][0]["functionResponse"]["response"] == json{{"result", "72 degrees"}});
}

TEST_CASE("buildGeminiMessages -assistant tool calls become functionCall parts after the text",
          "[llm][messages]") {
    ToolCall a{"", "get_night", {{"date", "d1"}}};
    ToolCall b{"", "get_week", json::object()};
    auto arr = buildGeminiMessages({{"assistant", "Looking.", {a, b}, ""}});
    REQUIRE(arr[0]["role"] == "model");
    const auto& parts = arr[0]["parts"];
    REQUIRE(parts.size() == 3);
    REQUIRE(parts[0]["text"] == "Looking.");
    REQUIRE(parts[1]["functionCall"] == json{{"name", "get_night"}, {"args", {{"date", "d1"}}}});
    REQUIRE(parts[2]["functionCall"]["name"] == "get_week");

    // Without text, only the calls.
    auto bare = buildGeminiMessages({{"assistant", "", {a}, ""}});
    REQUIRE(bare[0]["parts"].size() == 1);
}

// ═══════════════════════════════════════════════════════════════════════════
// Static helpers
// ═══════════════════════════════════════════════════════════════════════════

TEST_CASE("base64Encode -pads one and two leftover bytes", "[llm][base64]") {
    auto enc = [](const std::string& s) {
        return LLMClient::base64Encode(std::vector<unsigned char>(s.begin(), s.end()));
    };
    REQUIRE(enc("") == "");
    REQUIRE(enc("f") == "Zg==");
    REQUIRE(enc("fo") == "Zm8=");
    REQUIRE(enc("foo") == "Zm9v");
    REQUIRE(enc("foobar") == "Zm9vYmFy");
    REQUIRE(LLMClient::base64Encode({0xff, 0xfe, 0x00, 0x10}) == "//4AEA==");
}

TEST_CASE("parseProvider -accepts the aliases in any case, Ollama otherwise", "[llm][provider]") {
    REQUIRE(LLMClient::parseProvider("OpenAI") == LLMProvider::OPENAI);
    REQUIRE(LLMClient::parseProvider("chatgpt") == LLMProvider::OPENAI);
    REQUIRE(LLMClient::parseProvider("Gemini") == LLMProvider::GEMINI);
    REQUIRE(LLMClient::parseProvider("google") == LLMProvider::GEMINI);
    REQUIRE(LLMClient::parseProvider("ANTHROPIC") == LLMProvider::ANTHROPIC);
    REQUIRE(LLMClient::parseProvider("claude") == LLMProvider::ANTHROPIC);
    REQUIRE(LLMClient::parseProvider("ollama") == LLMProvider::OLLAMA);
    REQUIRE(LLMClient::parseProvider("something-else") == LLMProvider::OLLAMA);
    REQUIRE(LLMClient::parseProvider("") == LLMProvider::OLLAMA);
}

TEST_CASE("providerName -round-trips through parseProvider", "[llm][provider]") {
    for (auto p : {LLMProvider::OLLAMA, LLMProvider::OPENAI, LLMProvider::GEMINI,
                   LLMProvider::ANTHROPIC}) {
        REQUIRE(LLMClient::parseProvider(LLMClient::providerName(p)) == p);
    }
    REQUIRE(LLMClient::providerName(LLMProvider::GEMINI) == "gemini");
}

TEST_CASE("substituteTemplate -replaces every occurrence and leaves unknown keys", "[llm][template]") {
    auto out = LLMClient::substituteTemplate(
        "A {class} near the {place}; the {class} moved. {unknown}",
        {{"class", "cat"}, {"place", "door"}});
    REQUIRE(out == "A cat near the door; the cat moved. {unknown}");
    // A value that contains its own placeholder is not expanded again.
    REQUIRE(LLMClient::substituteTemplate("{x}", {{"x", "{x}{x}"}}) == "{x}{x}");
}

TEST_CASE("loadPromptFile -reads a whole file, or empty when it cannot", "[llm][template]") {
    // .string(): on Windows a path converts to a WIDE string only.
    const std::string path =
        (std::filesystem::temp_directory_path() / "hms_llm_prompt_test.txt").string();
    {
        std::ofstream out(path, std::ios::binary);
        out << "Line one {x}\nLine two\n";
    }
    REQUIRE(LLMClient::loadPromptFile(path) == "Line one {x}\nLine two\n");
    std::filesystem::remove(path);
    REQUIRE(LLMClient::loadPromptFile(path).empty());
}

TEST_CASE("LLMClient -keeps the configuration it was given", "[llm]") {
    LLMConfig cfg;
    REQUIRE_FALSE(LLMClient(cfg).isEnabled());
    cfg.enabled = true;
    cfg.model = "m";
    LLMClient client(cfg);
    REQUIRE(client.isEnabled());
    REQUIRE(client.config().model == "m");
    REQUIRE_FALSE(client.supportsForcedTool());   // Ollama by default
}
