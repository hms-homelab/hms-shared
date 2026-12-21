#pragma once

// Internal header — exposes tool/message serialization and response parsing
// so that llm_client_test.cpp can unit-test them without live HTTP calls.

#include "llm_client.h"

#include <nlohmann/json.hpp>

#include <map>

namespace hms::tool_format {

// ─── Tool serialization ────────────────────────────────────────────────────

nlohmann::json buildOllamaTools(const std::vector<ToolDefinition>& tools);
nlohmann::json buildOpenAITools(const std::vector<ToolDefinition>& tools);
nlohmann::json buildAnthropicTools(const std::vector<ToolDefinition>& tools);
nlohmann::json buildGeminiTools(const std::vector<ToolDefinition>& tools);

/**
 * Set the provider's "you must call this tool" field on an outgoing request.
 *
 * Every provider spells it differently and Gemini nests it under a different
 * top-level key entirely, so the shape lives here with the other provider
 * differences rather than inline in generateWithTools -- which cannot be tested
 * without a live HTTP call, and this is exactly the kind of per-provider detail
 * that is wrong silently.
 *
 * A no-op when `tool` is empty, and A NO-OP FOR OLLAMA, whose /api/chat has no
 * equivalent. Anthropic gets tool_choice "auto": Claude Sonnet 5.5, Opus 5.5
 * and Fable 5.1+ answer "tool"/"any" with a 400. The caller cannot tell these
 * apart from the request body, so LLMClient::supportsForcedTool() is what
 * answers "will this actually force".
 */
void applyToolChoice(nlohmann::json& req, LLMProvider provider,
                     const std::string& tool);

/// Anthropic with LLMConfig::prompt_cache: a top-level cache_control, which the
/// API places on the last cacheable block. A no-op for every other provider.
void applyPromptCache(nlohmann::json& req, LLMProvider provider, bool enabled);

// ─── Message serialization ─────────────────────────────────────────────────

nlohmann::json buildOllamaMessages(const std::vector<ChatMessage>& messages);
nlohmann::json buildOpenAIMessages(const std::vector<ChatMessage>& messages);

// Returns {system, messages} pair — system prompt extracted from messages
struct AnthropicMessageResult {
    std::string system_prompt;
    nlohmann::json messages;
};
AnthropicMessageResult buildAnthropicMessages(const std::vector<ChatMessage>& messages);

nlohmann::json buildGeminiMessages(const std::vector<ChatMessage>& messages);

// ─── Response parsing ──────────────────────────────────────────────────────

LLMToolResponse parseOllamaToolResponse(const nlohmann::json& j);
LLMToolResponse parseOpenAIToolResponse(const nlohmann::json& j);
LLMToolResponse parseAnthropicToolResponse(const nlohmann::json& j);

/**
 * The answer text of a whole Messages API body (generate, generateVision).
 *
 * The text is every `type == "text"` block joined, in order. A thinking,
 * redacted_thinking, tool_use, fallback or any other block is skipped, and a
 * null or missing field is never an exception: Claude Sonnet 5.5 and later
 * put a thinking block FIRST, which is where `content[0]["text"]` threw
 * "type must be string, but is null".
 *
 * nullopt when there is no text to give, with `problem` saying why: an error
 * body (its message), a refusal (its category), max_tokens spent before any
 * text, or no text block at all. Text cut short by max_tokens is still
 * returned, and `problem` says it was cut.
 */
std::optional<std::string> anthropicResponseText(const nlohmann::json& j, std::string& problem);
LLMToolResponse parseGeminiToolResponse(const nlohmann::json& j);

// ─── Stream parsing ────────────────────────────────────────────────────────

/**
 * Extract the text delta carried by ONE raw line of a streaming response.
 *
 * Every provider here is line-oriented: Ollama sends NDJSON, the other three
 * send SSE. This function owns the differences between them, which is what
 * makes streaming testable against captured lines with no HTTP involved.
 *
 * Returns nullopt for every line that carries no text, and there are a lot of
 * those: blank separators, SSE comments, `event:` lines, OpenAI's `[DONE]`
 * sentinel, Ollama's final `done:true` frame, Anthropic's non-text events, and
 * anything that fails to parse. A caller can therefore treat nullopt as
 * "nothing to emit" and never has to know why.
 */
std::optional<std::string> parseStreamLine(LLMProvider provider, const std::string& line);

// ─── Usage parsing ─────────────────────────────────────────────────────────

/**
 * The usage a whole (non-streamed) response body reports. `reported` is false
 * when the body carries none.
 *
 *   OLLAMA     prompt_eval_count, eval_count (no cache)
 *   OPENAI     usage.prompt_tokens (cached tokens subtracted),
 *              usage.prompt_tokens_details.cached_tokens, usage.completion_tokens
 *   ANTHROPIC  usage.input_tokens, cache_creation_input_tokens,
 *              cache_read_input_tokens, output_tokens
 *   GEMINI     usageMetadata.promptTokenCount (cached subtracted),
 *              cachedContentTokenCount, candidatesTokenCount + thoughtsTokenCount
 */
LLMUsage parseUsage(LLMProvider provider, const nlohmann::json& j);

/**
 * Fold whatever usage ONE raw stream line carries into `into`.
 *
 *   OLLAMA     the final done:true frame
 *   OPENAI     the last chunk, sent when the request asks stream_options.include_usage
 *   ANTHROPIC  message_start (input and cache counts) and message_delta
 *              (the output count, cumulative; any count it restates wins)
 *   GEMINI     usageMetadata on any chunk, the last one wins
 *
 * Lines with no usage leave `into` untouched.
 */
void feedStreamUsage(LLMProvider provider, const std::string& line, LLMUsage& into);

/**
 * One OpenAI chat-completions stream WITH tools, fed line by line.
 *
 * Text arrives as `delta.content`; a tool call arrives in pieces under
 * `delta.tool_calls[]`, keyed by `index`: the first piece carries the id and
 * the function name, the rest carry slices of the arguments STRING, which is
 * only JSON once it is whole. So text is handed back per line and tool calls
 * only at the end, from toolCalls().
 */
class OpenAIToolStream {
public:
    /// The text delta this line carries, or nullopt.
    std::optional<std::string> feed(const std::string& line);
    /// The assembled calls, in index order. A call whose arguments do not
    /// parse is returned with empty-object arguments rather than dropped, so
    /// the caller's tool reports the error instead of the call vanishing.
    std::vector<ToolCall> toolCalls() const;
    const std::string& finishReason() const { return finish_reason_; }

private:
    struct Partial {
        std::string id;
        std::string name;
        std::string arguments;
    };
    std::map<int, Partial> calls_;
    std::string finish_reason_;
};

// ─── Embedding response parsing ────────────────────────────────────────────

std::vector<float> parseOllamaEmbedding(const nlohmann::json& j);
std::vector<float> parseOpenAIEmbedding(const nlohmann::json& j);

} // namespace hms::tool_format
