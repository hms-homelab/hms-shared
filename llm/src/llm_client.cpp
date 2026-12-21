#include "llm_client.h"
#include "llm_tool_format.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

#include <nlohmann/json.hpp>

namespace hms {

// ─── Abort progress callback ────────────────────────────────────────────────

static int abortProgressCallback(void* clientp, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    auto* flag = static_cast<const std::atomic<bool>*>(clientp);
    return (flag && flag->load(std::memory_order_acquire)) ? 1 : 0;
}

// ─── Construction ────────────────────────────────────────────────────────────

LLMClient::LLMClient(const LLMConfig& config) : config_(config) {}

// ─── Static helpers ──────────────────────────────────────────────────────────

size_t LLMClient::WriteCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    auto* str = static_cast<std::string*>(userp);
    str->append(static_cast<char*>(contents), size * nmemb);
    return size * nmemb;
}

// The text of an Anthropic Messages reply. A reply is a list of blocks, and the
// first one is not always text: a model that thinks (Claude Sonnet 5.5, Opus
// 5.5) puts a "thinking" block first, whose "text" is absent. Every "text"
// block is joined in order; anything else is skipped. Empty when there is none.
std::string LLMClient::anthropicText(const nlohmann::json& reply) {
    std::string out;
    auto c = reply.find("content");
    if (c == reply.end() || !c->is_array()) return out;
    for (const auto& block : *c) {
        if (!block.is_object()) continue;
        auto type = block.find("type");
        auto text = block.find("text");
        if (type == block.end() || !type->is_string() || *type != "text") continue;
        if (text == block.end() || !text->is_string()) continue;
        out += text->get<std::string>();
    }
    return out;
}

LLMProvider LLMClient::parseProvider(const std::string& provider_str) {
    std::string lower = provider_str;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    if (lower == "openai" || lower == "chatgpt") return LLMProvider::OPENAI;
    if (lower == "gemini" || lower == "google")   return LLMProvider::GEMINI;
    if (lower == "anthropic" || lower == "claude") return LLMProvider::ANTHROPIC;
    return LLMProvider::OLLAMA;
}

std::string LLMClient::providerName(LLMProvider provider) {
    switch (provider) {
        case LLMProvider::OLLAMA:    return "ollama";
        case LLMProvider::OPENAI:    return "openai";
        case LLMProvider::GEMINI:    return "gemini";
        case LLMProvider::ANTHROPIC: return "anthropic";
    }
    return "unknown";
}

std::string LLMClient::anthropicAuthHeader(const LLMConfig& config) {
    std::string lower = config.auth_scheme;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    if (lower == "bearer") return "Authorization: Bearer " + config.api_key;
    return "x-api-key: " + config.api_key;
}

std::string LLMClient::loadPromptFile(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "LLM: Cannot open prompt file: " << filepath << std::endl;
        return {};
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

std::string LLMClient::substituteTemplate(
    const std::string& tmpl,
    const std::vector<std::pair<std::string, std::string>>& values) {

    std::string result = tmpl;
    for (const auto& [key, value] : values) {
        std::string placeholder = "{" + key + "}";
        size_t pos = 0;
        while ((pos = result.find(placeholder, pos)) != std::string::npos) {
            result.replace(pos, placeholder.size(), value);
            pos += value.size();
        }
    }
    return result;
}

// ─── Generate (dispatch) ────────────────────────────────────────────────────

std::optional<std::string> LLMClient::generate(const std::string& prompt) {
    switch (config_.provider) {
        case LLMProvider::OLLAMA:    return generateOllama(prompt);
        case LLMProvider::OPENAI:    return generateOpenAI(prompt);
        case LLMProvider::GEMINI:    return generateGemini(prompt);
        case LLMProvider::ANTHROPIC: return generateAnthropic(prompt);
    }
    return std::nullopt;
}

// ─── Generate Vision (dispatch with timing and abort) ───────────────────────

LLMResponse LLMClient::generateVision(const std::string& prompt,
                                        const std::vector<LLMImage>& images,
                                        const std::atomic<bool>* abort_flag) {
    LLMResponse result;
    auto start = std::chrono::steady_clock::now();

    // Check abort before starting
    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        result.was_aborted = true;
        return result;
    }

    bool was_aborted = false;
    std::optional<std::string> text;

    switch (config_.provider) {
        case LLMProvider::OLLAMA:    text = generateOllamaVision(prompt, images, abort_flag); break;
        case LLMProvider::OPENAI:    text = generateOpenAIVision(prompt, images, abort_flag); break;
        case LLMProvider::GEMINI:    text = generateGeminiVision(prompt, images, abort_flag); break;
        case LLMProvider::ANTHROPIC: text = generateAnthropicVision(prompt, images, abort_flag); break;
    }

    auto end = std::chrono::steady_clock::now();
    result.elapsed_seconds = std::chrono::duration<double>(end - start).count();
    result.text = text;

    // Check if we were aborted
    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        result.was_aborted = true;
    }

    return result;
}

// ─── HTTP POST ──────────────────────────────────────────────────────────────

std::optional<std::string> LLMClient::httpPost(const std::string& url,
                                                const std::string& body,
                                                struct curl_slist* headers,
                                                const std::atomic<bool>* abort_flag,
                                                bool* was_aborted) {
    if (was_aborted) *was_aborted = false;

    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "LLM: curl_easy_init() failed" << std::endl;
        return std::nullopt;
    }

    std::string response;

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, config_.timeout_seconds);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, config_.connect_timeout_seconds);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    if (abort_flag) {
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, abortProgressCallback);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, abort_flag);
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    }

    CURLcode res = curl_easy_perform(curl);

    if (res == CURLE_ABORTED_BY_CALLBACK) {
        std::cerr << "LLM: request aborted by callback" << std::endl;
        if (was_aborted) *was_aborted = true;
        curl_easy_cleanup(curl);
        return std::nullopt;
    }

    if (res != CURLE_OK) {
        std::cerr << "LLM: HTTP request failed: " << curl_easy_strerror(res) << std::endl;
        curl_easy_cleanup(curl);
        return std::nullopt;
    }

    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_easy_cleanup(curl);

    if (http_code != 200) {
        std::cerr << "LLM: HTTP " << http_code << " from " << providerName(config_.provider) << std::endl;
        if (!response.empty()) {
            std::cerr << "LLM: " << response.substr(0, 500) << std::endl;
        }
        return std::nullopt;
    }

    return response;
}

// ─── HTTP POST, streamed ────────────────────────────────────────────────────

namespace {

struct StreamContext {
    std::string pending;                                    // partial trailing line
    const std::function<bool(const std::string&)>* on_line = nullptr;
    std::string head;                                       // first bytes, for error reporting
    bool stopped_by_callback = false;
};

// curl hands us arbitrary byte boundaries, not lines, so a fragment of a line
// can and does span two calls. `pending` is what makes that harmless.
size_t streamWriteCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    auto* ctx = static_cast<StreamContext*>(userp);
    const size_t n = size * nmemb;

    if (ctx->head.size() < 500) {
        ctx->head.append(static_cast<char*>(contents),
                         // Parenthesised: windows.h (through curl) defines a
                         // min() macro that eats a bare std::min.
                         (std::min)(n, size_t{500} - ctx->head.size()));
    }

    ctx->pending.append(static_cast<char*>(contents), n);

    size_t pos;
    while ((pos = ctx->pending.find('\n')) != std::string::npos) {
        std::string line = ctx->pending.substr(0, pos);
        ctx->pending.erase(0, pos + 1);
        if (!line.empty() && line.back() == '\r') line.pop_back();

        if (!(*ctx->on_line)(line)) {
            ctx->stopped_by_callback = true;
            return 0;   // short write: curl ends the transfer with CURLE_WRITE_ERROR
        }
    }
    return n;
}

} // namespace

bool LLMClient::httpPostStream(const std::string& url,
                                const std::string& body,
                                struct curl_slist* headers,
                                const std::function<bool(const std::string& line)>& on_line,
                                const std::atomic<bool>* abort_flag,
                                bool* was_aborted) {
    if (was_aborted) *was_aborted = false;

    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "LLM: curl_easy_init() failed" << std::endl;
        return false;
    }

    StreamContext ctx;
    ctx.on_line = &on_line;

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, streamWriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, config_.timeout_seconds);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, config_.connect_timeout_seconds);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    if (abort_flag) {
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, abortProgressCallback);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, abort_flag);
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    }

    CURLcode res = curl_easy_perform(curl);

    // A trailing line with no newline after it still carries a frame. Ollama
    // ends its last NDJSON object this way often enough to matter.
    if (res == CURLE_OK && !ctx.pending.empty() && !ctx.stopped_by_callback) {
        std::string last = ctx.pending;
        if (!last.empty() && last.back() == '\r') last.pop_back();
        on_line(last);
    }

    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_easy_cleanup(curl);

    if (ctx.stopped_by_callback) {
        // The consumer asked to stop. Not an error, and not an abort either.
        return true;
    }

    if (res == CURLE_ABORTED_BY_CALLBACK) {
        std::cerr << "LLM: stream aborted by callback" << std::endl;
        if (was_aborted) *was_aborted = true;
        return false;
    }

    if (res != CURLE_OK) {
        std::cerr << "LLM: stream request failed: " << curl_easy_strerror(res) << std::endl;
        return false;
    }

    if (http_code != 200) {
        std::cerr << "LLM: HTTP " << http_code << " from "
                  << providerName(config_.provider) << std::endl;
        if (!ctx.head.empty()) std::cerr << "LLM: " << ctx.head << std::endl;
        return false;
    }

    return true;
}

// ─── OLLAMA ─────────────────────────────────────────────────────────────────
// POST /api/generate {"model":"…","prompt":"…","stream":false}
// Response: {"response":"…"}

std::optional<std::string> LLMClient::generateOllama(const std::string& prompt) {
    std::string url = config_.endpoint + "/api/generate";

    nlohmann::json req = {
        {"model", config_.model},
        {"prompt", prompt},
        {"stream", false},
        {"keep_alive", config_.keep_alive_seconds},
        {"options", {{"temperature", config_.temperature}}}
    };

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    std::string body = req.dump();
    auto response = httpPost(url, body, headers);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    try {
        auto j = nlohmann::json::parse(response.value());
        if (j.contains("response")) return j["response"].get<std::string>();
    } catch (const std::exception& e) {
        std::cerr << "LLM: Failed to parse Ollama response: " << e.what() << std::endl;
    }
    return std::nullopt;
}

// ─── OPENAI ─────────────────────────────────────────────────────────────────
// POST /v1/chat/completions
// {"model":"…","messages":[{"role":"user","content":"…"}],"temperature":0.3}
// Response: {"choices":[{"message":{"content":"…"}}]}

std::optional<std::string> LLMClient::generateOpenAI(const std::string& prompt) {
    std::string url = config_.endpoint + "/v1/chat/completions";

    nlohmann::json req = {
        {"model", config_.model},
        {"messages", {{{"role", "user"}, {"content", prompt}}}},
        {"temperature", config_.temperature},
        {"max_completion_tokens", config_.max_tokens}
    };

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    std::string auth = "Authorization: Bearer " + config_.api_key;
    headers = curl_slist_append(headers, auth.c_str());

    std::string body = req.dump();
    auto response = httpPost(url, body, headers);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    try {
        auto j = nlohmann::json::parse(response.value());
        if (j.contains("choices") && !j["choices"].empty()) {
            return j["choices"][0]["message"]["content"].get<std::string>();
        }
    } catch (const std::exception& e) {
        std::cerr << "LLM: Failed to parse OpenAI response: " << e.what() << std::endl;
    }
    return std::nullopt;
}

// ─── GEMINI ─────────────────────────────────────────────────────────────────
// POST /v1beta/models/{model}:generateContent?key={api_key}
// {"contents":[{"parts":[{"text":"…"}]}],"generationConfig":{"temperature":…}}
// Response: {"candidates":[{"content":{"parts":[{"text":"…"}]}}]}

std::optional<std::string> LLMClient::generateGemini(const std::string& prompt) {
    std::string url = config_.endpoint + "/v1beta/models/" + config_.model +
                      ":generateContent?key=" + config_.api_key;

    nlohmann::json req = {
        {"contents", {{{"parts", {{{"text", prompt}}}}}}},
        {"generationConfig", {
            {"temperature", config_.temperature},
            {"maxOutputTokens", config_.max_tokens}
        }}
    };

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    std::string body = req.dump();
    auto response = httpPost(url, body, headers);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    try {
        auto j = nlohmann::json::parse(response.value());
        if (j.contains("candidates") && !j["candidates"].empty()) {
            return j["candidates"][0]["content"]["parts"][0]["text"].get<std::string>();
        }
    } catch (const std::exception& e) {
        std::cerr << "LLM: Failed to parse Gemini response: " << e.what() << std::endl;
    }
    return std::nullopt;
}

// ─── ANTHROPIC ──────────────────────────────────────────────────────────────
// POST /v1/messages
// {"model":"…","max_tokens":1024,"messages":[{"role":"user","content":"…"}]}
// Headers: x-api-key (or Authorization: Bearer, LLMConfig::auth_scheme), anthropic-version
// Response: {"content":[{"text":"…"}]}

std::optional<std::string> LLMClient::generateAnthropic(const std::string& prompt) {
    std::string url = config_.endpoint + "/v1/messages";

    nlohmann::json req = {
        {"model", config_.model},
        {"max_tokens", config_.max_tokens},
        {"messages", {{{"role", "user"}, {"content", prompt}}}}
    };

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    std::string api_header = anthropicAuthHeader(config_);
    headers = curl_slist_append(headers, api_header.c_str());
    headers = curl_slist_append(headers, "anthropic-version: 2023-06-01");

    std::string body = req.dump();
    auto response = httpPost(url, body, headers);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    auto j = nlohmann::json::parse(response.value(), nullptr, false);
    if (j.is_discarded()) {
        std::cerr << "LLM: Failed to parse Anthropic response: not JSON" << std::endl;
        return std::nullopt;
    }
    std::string problem;
    auto text = tool_format::anthropicResponseText(j, problem);
    if (!problem.empty())
        std::cerr << "LLM: Anthropic response: " << problem << std::endl;
    return text;
}

// ─── OLLAMA VISION ──────────────────────────────────────────────────────────
// POST /api/generate with "images" array of base64 strings

std::optional<std::string> LLMClient::generateOllamaVision(const std::string& prompt,
                                                             const std::vector<LLMImage>& images,
                                                             const std::atomic<bool>* abort_flag) {
    std::string url = config_.endpoint + "/api/generate";

    nlohmann::json req = {
        {"model", config_.model},
        {"prompt", prompt},
        {"stream", false},
        {"keep_alive", config_.keep_alive_seconds},
        {"options", {{"temperature", config_.temperature}}}
    };

    if (!images.empty()) {
        nlohmann::json img_array = nlohmann::json::array();
        for (const auto& img : images) {
            img_array.push_back(img.base64_data);
        }
        req["images"] = img_array;
    }

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    std::string body = req.dump();
    auto response = httpPost(url, body, headers, abort_flag);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    try {
        auto j = nlohmann::json::parse(response.value());
        if (j.contains("response")) return j["response"].get<std::string>();
    } catch (const std::exception& e) {
        std::cerr << "LLM: Failed to parse Ollama vision response: " << e.what() << std::endl;
    }
    return std::nullopt;
}

// ─── OPENAI VISION ──────────────────────────────────────────────────────────
// POST /v1/chat/completions with image_url content parts

std::optional<std::string> LLMClient::generateOpenAIVision(const std::string& prompt,
                                                             const std::vector<LLMImage>& images,
                                                             const std::atomic<bool>* abort_flag) {
    std::string url = config_.endpoint + "/v1/chat/completions";

    nlohmann::json content = nlohmann::json::array();
    for (const auto& img : images) {
        content.push_back({
            {"type", "image_url"},
            {"image_url", {{"url", "data:" + img.mime_type + ";base64," + img.base64_data}}}
        });
    }
    content.push_back({{"type", "text"}, {"text", prompt}});

    nlohmann::json req = {
        {"model", config_.model},
        {"messages", {{{"role", "user"}, {"content", content}}}},
        {"temperature", config_.temperature},
        {"max_tokens", config_.max_tokens}
    };

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    std::string auth = "Authorization: Bearer " + config_.api_key;
    headers = curl_slist_append(headers, auth.c_str());

    std::string body = req.dump();
    auto response = httpPost(url, body, headers, abort_flag);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    try {
        auto j = nlohmann::json::parse(response.value());
        if (j.contains("choices") && !j["choices"].empty()) {
            return j["choices"][0]["message"]["content"].get<std::string>();
        }
    } catch (const std::exception& e) {
        std::cerr << "LLM: Failed to parse OpenAI vision response: " << e.what() << std::endl;
    }
    return std::nullopt;
}

// ─── GEMINI VISION ──────────────────────────────────────────────────────────
// POST with inline_data parts for images

std::optional<std::string> LLMClient::generateGeminiVision(const std::string& prompt,
                                                             const std::vector<LLMImage>& images,
                                                             const std::atomic<bool>* abort_flag) {
    std::string url = config_.endpoint + "/v1beta/models/" + config_.model +
                      ":generateContent?key=" + config_.api_key;

    nlohmann::json parts = nlohmann::json::array();
    for (const auto& img : images) {
        parts.push_back({{"inline_data", {{"mime_type", img.mime_type}, {"data", img.base64_data}}}});
    }
    parts.push_back({{"text", prompt}});

    nlohmann::json req = {
        {"contents", {{{"parts", parts}}}},
        {"generationConfig", {{"temperature", config_.temperature}, {"maxOutputTokens", config_.max_tokens}}}
    };

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    std::string body = req.dump();
    auto response = httpPost(url, body, headers, abort_flag);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    try {
        auto j = nlohmann::json::parse(response.value());
        if (j.contains("candidates") && !j["candidates"].empty()) {
            return j["candidates"][0]["content"]["parts"][0]["text"].get<std::string>();
        }
    } catch (const std::exception& e) {
        std::cerr << "LLM: Failed to parse Gemini vision response: " << e.what() << std::endl;
    }
    return std::nullopt;
}

// ─── ANTHROPIC VISION ───────────────────────────────────────────────────────
// POST /v1/messages with image content blocks

std::optional<std::string> LLMClient::generateAnthropicVision(const std::string& prompt,
                                                                const std::vector<LLMImage>& images,
                                                                const std::atomic<bool>* abort_flag) {
    std::string url = config_.endpoint + "/v1/messages";

    nlohmann::json content = nlohmann::json::array();
    for (const auto& img : images) {
        content.push_back({
            {"type", "image"},
            {"source", {{"type", "base64"}, {"media_type", img.mime_type}, {"data", img.base64_data}}}
        });
    }
    content.push_back({{"type", "text"}, {"text", prompt}});

    nlohmann::json req = {
        {"model", config_.model},
        {"max_tokens", config_.max_tokens},
        {"messages", {{{"role", "user"}, {"content", content}}}}
    };

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    std::string api_header = anthropicAuthHeader(config_);
    headers = curl_slist_append(headers, api_header.c_str());
    headers = curl_slist_append(headers, "anthropic-version: 2023-06-01");

    std::string body = req.dump();
    auto response = httpPost(url, body, headers, abort_flag);
    curl_slist_free_all(headers);

    if (!response) return std::nullopt;

    auto j = nlohmann::json::parse(response.value(), nullptr, false);
    if (j.is_discarded()) {
        std::cerr << "LLM: Failed to parse Anthropic vision response: not JSON" << std::endl;
        return std::nullopt;
    }
    std::string problem;
    auto text = tool_format::anthropicResponseText(j, problem);
    if (!problem.empty())
        std::cerr << "LLM: Anthropic vision response: " << problem << std::endl;
    return text;
}

// ─── Base64 Encode ──────────────────────────────────────────────────────────

std::string LLMClient::base64Encode(const std::vector<unsigned char>& data) {
    static constexpr char table[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    std::string encoded;
    encoded.reserve(((data.size() + 2) / 3) * 4);

    size_t i = 0;
    for (; i + 2 < data.size(); i += 3) {
        uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                      static_cast<uint32_t>(data[i + 2]);
        encoded += table[(n >> 18) & 0x3F];
        encoded += table[(n >> 12) & 0x3F];
        encoded += table[(n >> 6)  & 0x3F];
        encoded += table[n & 0x3F];
    }

    if (i + 1 == data.size()) {
        uint32_t n = static_cast<uint32_t>(data[i]) << 16;
        encoded += table[(n >> 18) & 0x3F];
        encoded += table[(n >> 12) & 0x3F];
        encoded += '=';
        encoded += '=';
    } else if (i + 2 == data.size()) {
        uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8);
        encoded += table[(n >> 18) & 0x3F];
        encoded += table[(n >> 12) & 0x3F];
        encoded += table[(n >> 6)  & 0x3F];
        encoded += '=';
    }

    return encoded;
}

// ─── generateWithTools (dispatch with timing and abort) ─────────────────────

bool LLMClient::supportsForcedTool() const {
    // Ollama's /api/chat accepts `tools` but has no tool_choice equivalent.
    // Current Claude models refuse a forced tool_choice, so it goes as "auto"
    // (applyToolChoice) and this client cannot promise the call.
    return config_.provider != LLMProvider::OLLAMA &&
           config_.provider != LLMProvider::ANTHROPIC;
}

LLMToolResponse LLMClient::generateWithTools(
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolDefinition>& tools,
    const std::atomic<bool>* abort_flag,
    const std::string& force_tool) {

    LLMToolResponse result;
    auto start = std::chrono::steady_clock::now();

    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        result.was_aborted = true;
        return result;
    }

    nlohmann::json req;
    std::string url;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    switch (config_.provider) {
        case LLMProvider::OLLAMA: {
            url = config_.endpoint + "/api/chat";
            req["model"] = config_.model;
            req["stream"] = false;
            req["messages"] = tool_format::buildOllamaMessages(messages);
            req["tools"] = tool_format::buildOllamaTools(tools);
            req["options"] = {{"temperature", config_.temperature}};
            req["keep_alive"] = config_.keep_alive_seconds;
            break;
        }
        case LLMProvider::OPENAI: {
            url = config_.endpoint + "/v1/chat/completions";
            req["model"] = config_.model;
            req["messages"] = tool_format::buildOpenAIMessages(messages);
            req["tools"] = tool_format::buildOpenAITools(tools);
            req["temperature"] = config_.temperature;
            req["max_completion_tokens"] = config_.max_tokens;
            std::string auth = "Authorization: Bearer " + config_.api_key;
            headers = curl_slist_append(headers, auth.c_str());
            break;
        }
        case LLMProvider::ANTHROPIC: {
            url = config_.endpoint + "/v1/messages";
            auto am = tool_format::buildAnthropicMessages(messages);
            req["model"] = config_.model;
            req["max_tokens"] = config_.max_tokens;
            req["messages"] = am.messages;
            req["tools"] = tool_format::buildAnthropicTools(tools);
            if (!am.system_prompt.empty()) {
                req["system"] = am.system_prompt;
            }
            std::string api_header = anthropicAuthHeader(config_);
            headers = curl_slist_append(headers, api_header.c_str());
            headers = curl_slist_append(headers, "anthropic-version: 2023-06-01");
            break;
        }
        case LLMProvider::GEMINI: {
            url = config_.endpoint + "/v1beta/models/" + config_.model +
                  ":generateContent?key=" + config_.api_key;
            req["contents"] = tool_format::buildGeminiMessages(messages);
            req["tools"] = tool_format::buildGeminiTools(tools);
            req["generationConfig"] = {
                {"temperature", config_.temperature},
                {"maxOutputTokens", config_.max_tokens}
            };
            break;
        }
    }

    // One place, after the switch, so a provider added later cannot be given
    // tools and quietly miss its forcing field.
    tool_format::applyToolChoice(req, config_.provider, force_tool);
    tool_format::applyPromptCache(req, config_.provider, config_.prompt_cache);

    std::string body = req.dump();
    auto response = httpPost(url, body, headers, abort_flag);
    curl_slist_free_all(headers);

    auto end = std::chrono::steady_clock::now();
    result.elapsed_seconds = std::chrono::duration<double>(end - start).count();

    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        result.was_aborted = true;
        return result;
    }

    if (!response) return result;

    try {
        auto j = nlohmann::json::parse(response.value());
        switch (config_.provider) {
            case LLMProvider::OLLAMA:    result = tool_format::parseOllamaToolResponse(j); break;
            case LLMProvider::OPENAI:    result = tool_format::parseOpenAIToolResponse(j); break;
            case LLMProvider::ANTHROPIC: result = tool_format::parseAnthropicToolResponse(j); break;
            case LLMProvider::GEMINI:    result = tool_format::parseGeminiToolResponse(j); break;
        }
    } catch (const std::exception& e) {
        std::cerr << "LLM: Failed to parse tool response from "
                  << providerName(config_.provider) << ": " << e.what() << std::endl;
    }

    // Restore timing (parsing functions don't set it)
    result.elapsed_seconds = std::chrono::duration<double>(end - start).count();
    return result;
}

// ─── generateStream (dispatch with timing and abort) ────────────────────────

LLMResponse LLMClient::generateStream(const std::vector<ChatMessage>& messages,
                                        const StreamCallback& on_delta,
                                        const std::atomic<bool>* abort_flag) {
    LLMResponse result;
    auto start = std::chrono::steady_clock::now();

    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        result.was_aborted = true;
        return result;
    }

    nlohmann::json req;
    std::string url;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    switch (config_.provider) {
        case LLMProvider::OLLAMA: {
            url = config_.endpoint + "/api/chat";
            req["model"] = config_.model;
            req["stream"] = true;
            req["messages"] = tool_format::buildOllamaMessages(messages);
            req["options"] = {{"temperature", config_.temperature}};
            req["keep_alive"] = config_.keep_alive_seconds;
            break;
        }
        case LLMProvider::OPENAI: {
            url = config_.endpoint + "/v1/chat/completions";
            req["model"] = config_.model;
            req["stream"] = true;
            req["messages"] = tool_format::buildOpenAIMessages(messages);
            req["temperature"] = config_.temperature;
            req["max_completion_tokens"] = config_.max_tokens;
            // Without it an OpenAI-compatible stream reports no usage at all.
            req["stream_options"] = {{"include_usage", true}};
            std::string auth = "Authorization: Bearer " + config_.api_key;
            headers = curl_slist_append(headers, auth.c_str());
            break;
        }
        case LLMProvider::ANTHROPIC: {
            url = config_.endpoint + "/v1/messages";
            auto am = tool_format::buildAnthropicMessages(messages);
            req["model"] = config_.model;
            req["stream"] = true;
            req["max_tokens"] = config_.max_tokens;
            req["messages"] = am.messages;
            if (!am.system_prompt.empty()) {
                req["system"] = am.system_prompt;
            }
            std::string api_header = anthropicAuthHeader(config_);
            headers = curl_slist_append(headers, api_header.c_str());
            headers = curl_slist_append(headers, "anthropic-version: 2023-06-01");
            break;
        }
        case LLMProvider::GEMINI: {
            // alt=sse matters: without it this endpoint streams a JSON ARRAY
            // rather than server-sent events, and nothing here would parse it.
            url = config_.endpoint + "/v1beta/models/" + config_.model +
                  ":streamGenerateContent?alt=sse&key=" + config_.api_key;
            req["contents"] = tool_format::buildGeminiMessages(messages);
            req["generationConfig"] = {
                {"temperature", config_.temperature},
                {"maxOutputTokens", config_.max_tokens}
            };
            break;
        }
    }

    std::string full;
    bool consumer_stopped = false;

    auto on_line = [&](const std::string& line) -> bool {
        tool_format::feedStreamUsage(config_.provider, line, result.usage);
        auto delta = tool_format::parseStreamLine(config_.provider, line);
        if (!delta) return true;
        full += *delta;
        if (!on_delta(*delta)) {
            consumer_stopped = true;
            return false;
        }
        return true;
    };

    bool was_aborted = false;
    bool ok = httpPostStream(url, req.dump(), headers, on_line, abort_flag, &was_aborted);
    curl_slist_free_all(headers);

    auto end = std::chrono::steady_clock::now();
    result.elapsed_seconds = std::chrono::duration<double>(end - start).count();

    if (was_aborted || (abort_flag && abort_flag->load(std::memory_order_acquire))) {
        result.was_aborted = true;
    }

    // Whatever arrived before a stop or an abort is still real text the caller
    // has already seen, so it is returned rather than thrown away. Only a
    // transport failure that produced nothing at all yields nullopt.
    if (ok || consumer_stopped || !full.empty()) {
        result.text = full;
    }

    return result;
}

// ─── generateStreamWithTools ────────────────────────────────────────────────

bool LLMClient::supportsStreamingTools() const {
    return config_.provider == LLMProvider::OPENAI;
}

LLMToolResponse LLMClient::generateStreamWithTools(const std::vector<ChatMessage>& messages,
                                                   const std::vector<ToolDefinition>& tools,
                                                   const StreamCallback& on_delta,
                                                   const std::atomic<bool>* abort_flag,
                                                   const std::string& force_tool) {
    if (!supportsStreamingTools()) {
        // Buffered, then handed over in one piece: the same contract, without
        // the speed. Kept so a caller never needs a second code path.
        auto r = generateWithTools(messages, tools, abort_flag, force_tool);
        if (r.text && !r.text->empty() && !r.was_aborted && !on_delta(*r.text)) {
            r.stopped_by_consumer = true;
        }
        return r;
    }

    LLMToolResponse result;
    auto start = std::chrono::steady_clock::now();

    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        result.was_aborted = true;
        return result;
    }

    nlohmann::json req;
    req["model"] = config_.model;
    req["stream"] = true;
    req["messages"] = tool_format::buildOpenAIMessages(messages);
    req["tools"] = tool_format::buildOpenAITools(tools);
    req["temperature"] = config_.temperature;
    req["max_completion_tokens"] = config_.max_tokens;
    req["stream_options"] = {{"include_usage", true}};
    tool_format::applyToolChoice(req, config_.provider, force_tool);

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    std::string auth = "Authorization: Bearer " + config_.api_key;
    headers = curl_slist_append(headers, auth.c_str());

    tool_format::OpenAIToolStream parser;
    std::string full;
    bool consumer_stopped = false;

    auto on_line = [&](const std::string& line) -> bool {
        tool_format::feedStreamUsage(config_.provider, line, result.usage);
        auto delta = parser.feed(line);
        if (!delta) return true;
        full += *delta;
        if (!on_delta(*delta)) {
            consumer_stopped = true;
            return false;
        }
        return true;
    };

    bool was_aborted = false;
    bool ok = httpPostStream(config_.endpoint + "/v1/chat/completions", req.dump(), headers,
                             on_line, abort_flag, &was_aborted);
    curl_slist_free_all(headers);

    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.stopped_by_consumer = consumer_stopped;
    if (was_aborted || (abort_flag && abort_flag->load(std::memory_order_acquire))) {
        result.was_aborted = true;
    }

    // As generateStream: text that arrived is real and the caller has seen it.
    if (ok || consumer_stopped || !full.empty()) {
        result.text = full;
    }
    // A stopped or failed transfer can hold half a call; only a finished one
    // hands its calls back.
    if (ok && !consumer_stopped && !result.was_aborted) {
        result.tool_calls = parser.toolCalls();
    }
    result.stop_reason = parser.finishReason();
    return result;
}

// ─── embed ──────────────────────────────────────────────────────────────────

std::vector<float> LLMClient::embed(const std::string& text) {
    return embed(text, config_.model);
}

std::vector<float> LLMClient::embed(const std::string& text, const std::string& model) {
    nlohmann::json req;
    std::string url;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    switch (config_.provider) {
        case LLMProvider::OLLAMA: {
            url = config_.endpoint + "/api/embeddings";
            req["model"] = model;
            req["prompt"] = text;
            break;
        }
        case LLMProvider::OPENAI: {
            url = config_.endpoint + "/v1/embeddings";
            req["model"] = model;
            req["input"] = text;
            std::string auth = "Authorization: Bearer " + config_.api_key;
            headers = curl_slist_append(headers, auth.c_str());
            break;
        }
        case LLMProvider::ANTHROPIC:
        case LLMProvider::GEMINI:
            curl_slist_free_all(headers);
            throw std::runtime_error(
                "LLM: embed() not supported for " + providerName(config_.provider) +
                ". Use a separate Ollama or OpenAI-backed LLMClient for embeddings.");
    }

    std::string body = req.dump();
    auto response = httpPost(url, body, headers);
    curl_slist_free_all(headers);

    if (!response) {
        throw std::runtime_error("LLM: embed() HTTP request failed");
    }

    try {
        auto j = nlohmann::json::parse(response.value());
        switch (config_.provider) {
            case LLMProvider::OLLAMA:  return tool_format::parseOllamaEmbedding(j);
            case LLMProvider::OPENAI:  return tool_format::parseOpenAIEmbedding(j);
            default: break;
        }
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(std::string("LLM: embed() parse error: ") + e.what());
    }

    return {};
}

// ─── toVectorLiteral ────────────────────────────────────────────────────────

std::string LLMClient::toVectorLiteral(const std::vector<float>& vec) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) oss << ",";
        oss << vec[i];
    }
    oss << "]";
    return oss.str();
}

// ─── Force Unload Model ─────────────────────────────────────────────────────

void LLMClient::forceUnloadModel(const std::string& ollama_endpoint,
                                  const std::string& model_name) {
    nlohmann::json body = {
        {"model", model_name},
        {"keep_alive", 0}
    };
    std::string body_str = body.dump();
    std::string url = ollama_endpoint + "/api/generate";
    std::string response_body;

    CURL* curl = curl_easy_init();
    if (!curl) return;

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body_str.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body_str.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_body);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 5L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 3L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    auto res = curl_easy_perform(curl);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res == CURLE_OK) {
        std::cerr << "LLM: force-unloaded " << model_name << " from Ollama" << std::endl;
    } else {
        std::cerr << "LLM: failed to force-unload " << model_name << ": "
                  << curl_easy_strerror(res) << std::endl;
    }
}

} // namespace hms

// ═══════════════════════════════════════════════════════════════════════════
// tool_format — serialization and parsing helpers (testable via llm_tool_format.h)
// ═══════════════════════════════════════════════════════════════════════════

namespace hms::tool_format {

using json = nlohmann::json;

// ─── Tool serialization ────────────────────────────────────────────────────

json buildOllamaTools(const std::vector<ToolDefinition>& tools) {
    json arr = json::array();
    for (const auto& t : tools) {
        arr.push_back({
            {"type", "function"},
            {"function", {
                {"name", t.name},
                {"description", t.description},
                {"parameters", t.parameters}
            }}
        });
    }
    return arr;
}

json buildOpenAITools(const std::vector<ToolDefinition>& tools) {
    // Same format as Ollama (OpenAI-compatible)
    return buildOllamaTools(tools);
}

void applyToolChoice(json& req, LLMProvider provider, const std::string& tool) {
    if (tool.empty()) return;

    switch (provider) {
        case LLMProvider::OLLAMA:
            // No tool_choice in /api/chat. Deliberately nothing: a fake would
            // move the failure from "unsupported" to "looked supported and
            // quietly did not happen".
            break;
        case LLMProvider::OPENAI:
            req["tool_choice"] = {{"type", "function"},
                                  {"function", {{"name", tool}}}};
            break;
        case LLMProvider::ANTHROPIC:
            // Claude Sonnet 5.5, Opus 5.5 and Fable 5.1+ answer tool_choice
            // "tool" or "any" with a 400 ("type \"tool\" and \"any\" are not
            // supported for this model"), which killed every forced round.
            // "auto" is what every Claude model accepts; the force is then the
            // caller's to check (supportsForcedTool() is false here), as for
            // Ollama.
            req["tool_choice"] = {{"type", "auto"}};
            break;
        case LLMProvider::GEMINI:
            // Gemini nests this under its own top-level key, and BOTH halves
            // are required: mode ANY alone means "call something", which would
            // let it pick any tool on the list rather than this one.
            req["toolConfig"]["functionCallingConfig"] = {
                {"mode", "ANY"},
                {"allowedFunctionNames", json::array({tool})}
            };
            break;
    }
}

void applyPromptCache(json& req, LLMProvider provider, bool enabled) {
    if (!enabled || provider != LLMProvider::ANTHROPIC) return;
    req["cache_control"] = {{"type", "ephemeral"}};
}

json buildAnthropicTools(const std::vector<ToolDefinition>& tools) {
    json arr = json::array();
    for (const auto& t : tools) {
        arr.push_back({
            {"name", t.name},
            {"description", t.description},
            {"input_schema", t.parameters}
        });
    }
    return arr;
}

json buildGeminiTools(const std::vector<ToolDefinition>& tools) {
    json decls = json::array();
    for (const auto& t : tools) {
        decls.push_back({
            {"name", t.name},
            {"description", t.description},
            {"parameters", t.parameters}
        });
    }
    return json::array({{{"functionDeclarations", decls}}});
}

// ─── Message serialization ─────────────────────────────────────────────────

static json serializeToolCalls_OpenAI(const std::vector<ToolCall>& calls) {
    json arr = json::array();
    for (const auto& tc : calls) {
        arr.push_back({
            {"id", tc.id},
            {"type", "function"},
            {"function", {
                {"name", tc.name},
                {"arguments", tc.arguments.dump()}
            }}
        });
    }
    return arr;
}

// Ollama wants `arguments` as a JSON OBJECT. OpenAI wants it as a STRING
// containing JSON. They are otherwise identical, which is exactly why this was
// wrong for so long: the first round works either way, because it carries no
// tool_calls. The break only appears on the SECOND round, when the assistant's
// own tool call is echoed back, and Ollama answers:
//
//   {"error":"Value looks like object, but can't find closing '}' symbol"}
//
// which reads like a malformed body rather than a type mismatch in one field.
static json serializeToolCalls_Ollama(const std::vector<ToolCall>& calls) {
    json arr = json::array();
    for (const auto& tc : calls) {
        arr.push_back({
            {"id", tc.id},
            {"type", "function"},
            {"function", {
                {"name", tc.name},
                {"arguments", tc.arguments}   // object, NOT .dump()
            }}
        });
    }
    return arr;
}

json buildOllamaMessages(const std::vector<ChatMessage>& messages) {
    json arr = json::array();
    for (const auto& m : messages) {
        json msg = {{"role", m.role}, {"content", m.content}};
        if (!m.tool_calls.empty()) {
            msg["tool_calls"] = serializeToolCalls_Ollama(m.tool_calls);
        }
        arr.push_back(msg);
    }
    return arr;
}

json buildOpenAIMessages(const std::vector<ChatMessage>& messages) {
    json arr = json::array();
    for (const auto& m : messages) {
        json msg = {{"role", m.role}, {"content", m.content}};
        if (!m.tool_calls.empty()) {
            msg["tool_calls"] = serializeToolCalls_OpenAI(m.tool_calls);
        }
        if (!m.tool_call_id.empty()) {
            msg["tool_call_id"] = m.tool_call_id;
        }
        arr.push_back(msg);
    }
    return arr;
}

AnthropicMessageResult buildAnthropicMessages(const std::vector<ChatMessage>& messages) {
    AnthropicMessageResult result;
    result.messages = json::array();

    for (const auto& m : messages) {
        if (m.role == "system") {
            result.system_prompt = m.content;
            continue;
        }

        if (m.role == "assistant" && m.provider_content.is_array() && !m.provider_content.empty()) {
            // The blocks as the model returned them: a thinking block rebuilt
            // or dropped is one the API will not accept back.
            result.messages.push_back({{"role", "assistant"}, {"content", m.provider_content}});
        } else if (m.role == "assistant" && !m.tool_calls.empty()) {
            json content = json::array();
            if (!m.content.empty()) {
                content.push_back({{"type", "text"}, {"text", m.content}});
            }
            for (const auto& tc : m.tool_calls) {
                content.push_back({
                    {"type", "tool_use"},
                    {"id", tc.id},
                    {"name", tc.name},
                    {"input", tc.arguments}
                });
            }
            result.messages.push_back({{"role", "assistant"}, {"content", content}});
        } else if (m.role == "tool") {
            // Anthropic: tool results go as user messages with content blocks
            json content = json::array();
            content.push_back({
                {"type", "tool_result"},
                {"tool_use_id", m.tool_call_id},
                {"content", m.content}
            });
            result.messages.push_back({{"role", "user"}, {"content", content}});
        } else {
            result.messages.push_back({{"role", m.role}, {"content", m.content}});
        }
    }
    return result;
}

json buildGeminiMessages(const std::vector<ChatMessage>& messages) {
    json arr = json::array();
    for (const auto& m : messages) {
        if (m.role == "system") continue;  // Gemini uses systemInstruction, handled separately

        std::string role = (m.role == "assistant") ? "model" : m.role;

        if (m.role == "tool") {
            // Gemini: tool results are function role with functionResponse parts
            json parts = json::array();
            json response_content;
            try {
                response_content = json::parse(m.content);
            } catch (...) {
                response_content = {{"result", m.content}};
            }
            parts.push_back({
                {"functionResponse", {
                    {"name", m.tool_call_id},  // tool_call_id stores function name for Gemini
                    {"response", response_content}
                }}
            });
            arr.push_back({{"role", "function"}, {"parts", parts}});
        } else if (m.role == "assistant" && !m.tool_calls.empty()) {
            json parts = json::array();
            if (!m.content.empty()) {
                parts.push_back({{"text", m.content}});
            }
            for (const auto& tc : m.tool_calls) {
                parts.push_back({
                    {"functionCall", {
                        {"name", tc.name},
                        {"args", tc.arguments}
                    }}
                });
            }
            arr.push_back({{"role", "model"}, {"parts", parts}});
        } else {
            arr.push_back({
                {"role", role},
                {"parts", json::array({{{"text", m.content}}})}
            });
        }
    }
    return arr;
}

// ─── Response parsing ──────────────────────────────────────────────────────

LLMToolResponse parseOllamaToolResponse(const json& j) {
    LLMToolResponse result;

    if (j.contains("message")) {
        const auto& msg = j["message"];
        if (msg.contains("content") && !msg["content"].get<std::string>().empty()) {
            result.text = msg["content"].get<std::string>();
        }
        if (msg.contains("tool_calls")) {
            for (const auto& tc : msg["tool_calls"]) {
                ToolCall call;
                call.name = tc["function"]["name"].get<std::string>();
                call.arguments = tc["function"]["arguments"];
                if (tc.contains("id")) {
                    call.id = tc["id"].get<std::string>();
                }
                result.tool_calls.push_back(std::move(call));
            }
        }
    }
    result.stop_reason = result.tool_calls.empty() ? "stop" : "tool_calls";
    result.usage = parseUsage(LLMProvider::OLLAMA, j);
    return result;
}

LLMToolResponse parseOpenAIToolResponse(const json& j) {
    LLMToolResponse result;

    if (j.contains("choices") && !j["choices"].empty()) {
        const auto& choice = j["choices"][0];
        if (choice.contains("finish_reason")) {
            result.stop_reason = choice["finish_reason"].get<std::string>();
        }
        if (choice.contains("message")) {
            const auto& msg = choice["message"];
            if (msg.contains("content") && !msg["content"].is_null()) {
                result.text = msg["content"].get<std::string>();
            }
            if (msg.contains("tool_calls")) {
                for (const auto& tc : msg["tool_calls"]) {
                    ToolCall call;
                    call.id = tc["id"].get<std::string>();
                    call.name = tc["function"]["name"].get<std::string>();
                    // OpenAI returns arguments as a string
                    std::string args_str = tc["function"]["arguments"].get<std::string>();
                    call.arguments = json::parse(args_str);
                    result.tool_calls.push_back(std::move(call));
                }
            }
        }
    }
    result.usage = parseUsage(LLMProvider::OPENAI, j);
    return result;
}

namespace {

// A string field, or "" when it is missing, null or not a string. Every
// Anthropic field is read through this: json::value() throws on a key that is
// present but null, and the API does send nulls (stop_reason mid-stream,
// stop_details.category).
std::string anthropicStr(const json& o, const char* key) {
    if (!o.is_object()) return {};
    auto it = o.find(key);
    return it != o.end() && it->is_string() ? it->get<std::string>() : std::string();
}

}  // namespace

LLMToolResponse parseAnthropicToolResponse(const json& j) {
    LLMToolResponse result;
    if (!j.is_object()) return result;

    result.stop_reason = anthropicStr(j, "stop_reason");
    auto c = j.find("content");
    if (c != j.end() && c->is_array()) {
        result.provider_content = *c;
        std::string text;
        bool has_text = false;
        for (const auto& block : *c) {
            if (!block.is_object()) continue;
            const auto type = anthropicStr(block, "type");
            if (type == "text") {
                // Every text block, in order: an answer can come in several.
                text += anthropicStr(block, "text");
                has_text = true;
            } else if (type == "tool_use") {
                ToolCall call;
                call.id = anthropicStr(block, "id");
                call.name = anthropicStr(block, "name");
                auto in = block.find("input");
                call.arguments = in != block.end() && in->is_object() ? *in : json::object();
                result.tool_calls.push_back(std::move(call));
            }
            // thinking, redacted_thinking, fallback, server-tool blocks: kept in
            // provider_content for the replay, never read as answer text.
        }
        if (has_text && !text.empty()) result.text = text;
    }
    result.usage = parseUsage(LLMProvider::ANTHROPIC, j);
    return result;
}

std::optional<std::string> anthropicResponseText(const json& j, std::string& problem) {
    problem.clear();
    if (!j.is_object()) {
        problem = "the response was not a JSON object";
        return std::nullopt;
    }
    if (anthropicStr(j, "type") == "error" || j.contains("error")) {
        auto e = j.find("error");
        const auto msg = e != j.end() ? anthropicStr(*e, "message") : std::string();
        problem = "error: " + (msg.empty() ? std::string("no message") : msg);
        return std::nullopt;
    }
    const auto stop = anthropicStr(j, "stop_reason");
    if (stop == "refusal") {
        std::string category;
        if (auto d = j.find("stop_details"); d != j.end()) category = anthropicStr(*d, "category");
        problem = "refusal" + (category.empty() ? std::string() : " (" + category + ")");
        return std::nullopt;
    }

    std::string text;
    auto c = j.find("content");
    if (c != j.end() && c->is_array())
        for (const auto& block : *c)
            if (block.is_object() && anthropicStr(block, "type") == "text")
                text += anthropicStr(block, "text");

    if (text.empty()) {
        problem = stop == "max_tokens" ? "max_tokens reached before any text (thinking used it)"
                                       : "no text block (stop_reason " +
                                             (stop.empty() ? std::string("none") : stop) + ")";
        return std::nullopt;
    }
    if (stop == "max_tokens") problem = "text cut short at max_tokens";
    return text;
}

LLMToolResponse parseGeminiToolResponse(const json& j) {
    LLMToolResponse result;

    if (j.contains("candidates") && !j["candidates"].empty()) {
        const auto& candidate = j["candidates"][0];
        if (candidate.contains("finishReason")) {
            result.stop_reason = candidate["finishReason"].get<std::string>();
        }
        if (candidate.contains("content") && candidate["content"].contains("parts")) {
            for (const auto& part : candidate["content"]["parts"]) {
                if (part.contains("text")) {
                    result.text = part["text"].get<std::string>();
                } else if (part.contains("functionCall")) {
                    ToolCall call;
                    call.name = part["functionCall"]["name"].get<std::string>();
                    call.arguments = part["functionCall"]["args"];
                    result.tool_calls.push_back(std::move(call));
                }
            }
        }
    }
    result.usage = parseUsage(LLMProvider::GEMINI, j);
    return result;
}

// ─── Embedding response parsing ────────────────────────────────────────────

std::vector<float> parseOllamaEmbedding(const json& j) {
    std::vector<float> result;
    if (j.contains("embedding")) {
        const auto& emb = j["embedding"];
        result.reserve(emb.size());
        for (const auto& v : emb) {
            result.push_back(v.get<float>());
        }
    }
    return result;
}

std::vector<float> parseOpenAIEmbedding(const json& j) {
    std::vector<float> result;
    if (j.contains("data") && !j["data"].empty()) {
        const auto& emb = j["data"][0]["embedding"];
        result.reserve(emb.size());
        for (const auto& v : emb) {
            result.push_back(v.get<float>());
        }
    }
    return result;
}

// ─── Stream parsing ────────────────────────────────────────────────────────

// Strips the "data:" prefix from an SSE line. Returns nullopt for lines that
// carry no payload at all: blanks, comments, and `event:` lines, which SSE uses
// for framing and which every provider here duplicates inside the JSON anyway.
static std::optional<std::string> ssePayload(const std::string& line) {
    if (line.empty()) return std::nullopt;
    if (line[0] == ':') return std::nullopt;                    // SSE comment
    if (line.rfind("event:", 0) == 0) return std::nullopt;      // framing only
    if (line.rfind("data:", 0) != 0) return std::nullopt;

    std::string payload = line.substr(5);
    // The space after "data:" is optional in the spec and present in practice.
    if (!payload.empty() && payload[0] == ' ') payload.erase(0, 1);
    if (payload.empty()) return std::nullopt;
    return payload;
}

std::optional<std::string> parseStreamLine(LLMProvider provider, const std::string& line) {
    std::string payload;

    if (provider == LLMProvider::OLLAMA) {
        // NDJSON: the line IS the object, no SSE framing.
        if (line.empty()) return std::nullopt;
        payload = line;
    } else {
        auto p = ssePayload(line);
        if (!p) return std::nullopt;
        // OpenAI's end sentinel is not JSON, so it has to be caught before parsing.
        if (*p == "[DONE]") return std::nullopt;
        payload = *p;
    }

    json j;
    try {
        j = json::parse(payload);
    } catch (const std::exception&) {
        // A malformed frame is not worth failing a whole answer over. The
        // transfer continues and the fragment is simply not emitted.
        return std::nullopt;
    }

    std::string text;

    switch (provider) {
        case LLMProvider::OLLAMA:
            // {"message":{"content":"..."},"done":false}; the final done:true
            // frame carries timings and an empty content.
            if (j.contains("message") && j["message"].contains("content") &&
                j["message"]["content"].is_string()) {
                text = j["message"]["content"].get<std::string>();
            }
            break;

        case LLMProvider::OPENAI:
            // {"choices":[{"delta":{"content":"..."}}]}; the first frame carries
            // only a role, and the last carries only a finish_reason.
            if (j.contains("choices") && !j["choices"].empty()) {
                const auto& d = j["choices"][0];
                if (d.contains("delta") && d["delta"].contains("content") &&
                    d["delta"]["content"].is_string()) {
                    text = d["delta"]["content"].get<std::string>();
                }
            }
            break;

        case LLMProvider::ANTHROPIC:
            // Many event types share the stream; only content_block_delta with a
            // text_delta carries prose. thinking_delta and input_json_delta ride
            // the same channel and must NOT be treated as answer text.
            if (j.value("type", "") == "content_block_delta" &&
                j.contains("delta") &&
                j["delta"].value("type", "") == "text_delta" &&
                j["delta"].contains("text") && j["delta"]["text"].is_string()) {
                text = j["delta"]["text"].get<std::string>();
            }
            break;

        case LLMProvider::GEMINI:
            // {"candidates":[{"content":{"parts":[{"text":"..."}]}}]}; a frame
            // can carry more than one part, so they are concatenated in order.
            if (j.contains("candidates") && !j["candidates"].empty()) {
                const auto& c = j["candidates"][0];
                if (c.contains("content") && c["content"].contains("parts")) {
                    for (const auto& part : c["content"]["parts"]) {
                        if (part.contains("text") && part["text"].is_string()) {
                            text += part["text"].get<std::string>();
                        }
                    }
                }
            }
            break;
    }

    if (text.empty()) return std::nullopt;
    return text;
}

// ─── Usage parsing ─────────────────────────────────────────────────────────

namespace {

long long count(const json& obj, const char* key) {
    if (!obj.is_object()) return 0;
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) return 0;
    return it->get<long long>();
}

bool has(const json& obj, const char* key) {
    return obj.is_object() && obj.contains(key) && obj[key].is_number();
}

// OpenAI's usage object, from a whole body or the last stream chunk.
LLMUsage openAIUsage(const json& u) {
    LLMUsage out;
    if (!u.is_object()) return out;
    long long cached = 0;
    if (auto d = u.find("prompt_tokens_details"); d != u.end()) cached = count(*d, "cached_tokens");
    const long long prompt = count(u, "prompt_tokens");
    out.cache_read_tokens = cached;
    out.input_tokens      = prompt > cached ? prompt - cached : 0;
    out.output_tokens     = count(u, "completion_tokens");
    out.reported          = has(u, "prompt_tokens") || has(u, "completion_tokens");
    return out;
}

LLMUsage geminiUsage(const json& m) {
    LLMUsage out;
    if (!m.is_object()) return out;
    const long long cached = count(m, "cachedContentTokenCount");
    const long long prompt = count(m, "promptTokenCount");
    out.cache_read_tokens = cached;
    out.input_tokens      = prompt > cached ? prompt - cached : 0;
    out.output_tokens     = count(m, "candidatesTokenCount") + count(m, "thoughtsTokenCount");
    out.reported          = has(m, "promptTokenCount") || has(m, "candidatesTokenCount");
    return out;
}

// Anthropic: every count it states overwrites ours. message_delta restates the
// output count cumulatively and sometimes the input counts too.
void anthropicFold(const json& u, LLMUsage& into) {
    if (!u.is_object()) return;
    bool any = false;
    if (has(u, "input_tokens"))                { into.input_tokens       = count(u, "input_tokens"); any = true; }
    if (has(u, "cache_creation_input_tokens")) { into.cache_write_tokens = count(u, "cache_creation_input_tokens"); any = true; }
    if (has(u, "cache_read_input_tokens"))     { into.cache_read_tokens  = count(u, "cache_read_input_tokens"); any = true; }
    if (has(u, "output_tokens"))               { into.output_tokens      = count(u, "output_tokens"); any = true; }
    if (any) into.reported = true;
}

}  // namespace

LLMUsage parseUsage(LLMProvider provider, const json& j) {
    LLMUsage out;
    if (!j.is_object()) return out;
    switch (provider) {
        case LLMProvider::OLLAMA:
            out.input_tokens  = count(j, "prompt_eval_count");
            out.output_tokens = count(j, "eval_count");
            out.reported      = has(j, "prompt_eval_count") || has(j, "eval_count");
            break;
        case LLMProvider::OPENAI:
            if (j.contains("usage")) out = openAIUsage(j["usage"]);
            break;
        case LLMProvider::ANTHROPIC:
            if (j.contains("usage")) anthropicFold(j["usage"], out);
            break;
        case LLMProvider::GEMINI:
            if (j.contains("usageMetadata")) out = geminiUsage(j["usageMetadata"]);
            break;
    }
    return out;
}

void feedStreamUsage(LLMProvider provider, const std::string& line, LLMUsage& into) {
    std::string payload;
    if (provider == LLMProvider::OLLAMA) {
        if (line.empty()) return;
        payload = line;
    } else {
        auto p = ssePayload(line);
        if (!p || *p == "[DONE]") return;
        payload = *p;
    }
    json j;
    try {
        j = json::parse(payload);
    } catch (const std::exception&) {
        return;
    }
    if (!j.is_object()) return;

    switch (provider) {
        case LLMProvider::OLLAMA:
            // Only the final frame carries counts.
            if (j.value("done", false)) {
                auto u = parseUsage(provider, j);
                if (u.reported) into = u;
            }
            break;
        case LLMProvider::OPENAI:
            // The usage chunk has empty choices; every other chunk has
            // "usage": null or no usage at all.
            if (j.contains("usage") && j["usage"].is_object()) {
                auto u = openAIUsage(j["usage"]);
                if (u.reported) into = u;
            }
            break;
        case LLMProvider::ANTHROPIC: {
            const std::string type = j.value("type", "");
            if (type == "message_start" && j.contains("message")) {
                const auto& m = j["message"];
                if (m.is_object() && m.contains("usage")) anthropicFold(m["usage"], into);
            } else if (type == "message_delta" && j.contains("usage")) {
                anthropicFold(j["usage"], into);
            }
            break;
        }
        case LLMProvider::GEMINI:
            if (j.contains("usageMetadata")) {
                auto u = geminiUsage(j["usageMetadata"]);
                if (u.reported) into = u;
            }
            break;
    }
}

std::optional<std::string> OpenAIToolStream::feed(const std::string& line) {
    auto p = ssePayload(line);
    if (!p || *p == "[DONE]") return std::nullopt;

    json j;
    try {
        j = json::parse(*p);
    } catch (const std::exception&) {
        return std::nullopt;   // as parseStreamLine: one bad frame is not an answer lost
    }
    if (!j.contains("choices") || j["choices"].empty()) return std::nullopt;
    const auto& choice = j["choices"][0];

    if (choice.contains("finish_reason") && choice["finish_reason"].is_string()) {
        finish_reason_ = choice["finish_reason"].get<std::string>();
    }
    if (!choice.contains("delta")) return std::nullopt;
    const auto& d = choice["delta"];

    if (d.contains("tool_calls") && d["tool_calls"].is_array()) {
        for (const auto& tc : d["tool_calls"]) {
            Partial& c = calls_[tc.value("index", 0)];
            if (tc.contains("id") && tc["id"].is_string()) c.id = tc["id"].get<std::string>();
            if (tc.contains("function")) {
                const auto& f = tc["function"];
                if (f.contains("name") && f["name"].is_string()) {
                    c.name += f["name"].get<std::string>();
                }
                if (f.contains("arguments") && f["arguments"].is_string()) {
                    c.arguments += f["arguments"].get<std::string>();
                }
            }
        }
    }

    if (d.contains("content") && d["content"].is_string()) {
        std::string text = d["content"].get<std::string>();
        if (!text.empty()) return text;
    }
    return std::nullopt;
}

std::vector<ToolCall> OpenAIToolStream::toolCalls() const {
    std::vector<ToolCall> out;
    for (const auto& [index, c] : calls_) {
        ToolCall call;
        call.id = c.id;
        call.name = c.name;
        try {
            call.arguments = c.arguments.empty() ? json::object() : json::parse(c.arguments);
        } catch (const std::exception&) {
            call.arguments = json::object();
        }
        out.push_back(std::move(call));
    }
    return out;
}

} // namespace hms::tool_format
