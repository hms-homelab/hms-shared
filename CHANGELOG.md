# Changelog

## 1.10.0 - 2026-12-16

### Added
- **`MqttConfig::clean_session = false` keeps a session on the broker.** With a
  fixed `client_id`, its subscriptions survive a disconnect and the QoS 1 and 2
  messages sent while it was away arrive on the next connect. Such a client
  connects as MQTT 5 with clean start off and a session expiry of
  `session_expiry_s` (default one day): with MQTT 5, clean start off alone
  still ends the session at the disconnect. Subscribe before `connect()` so
  the replayed messages find their callback.
- **`MqttConfig::publish_exact_qos = true` sends a non-retained publish at the
  QoS asked for.** By default it still goes at QoS 0, which a broker does not
  keep for an absent session.
- Both default to the old behaviour; nothing changes for an existing client.

## 1.9.2 - 2026-12-06

### Fixed
- **`MqttClient` no longer drops a burst of publishes with -12.** Paho holds
  at most 100 publishes that have not reached the socket yet, even while
  connected, and refuses the rest with "No more messages can be buffered".
  Whenever the broker or the network reads slower than a service publishes
  (Home Assistant discovery and retained states at connect are well over
  100), the tail of the burst was lost. The client now has room for
  `kMaxQueuedPublishes` (10000). Off-line sending stays off.

## 1.9.1 - 2026-12-04

### Fixed
- **`DbPool` quotes its connection-string values.** A password with a space
  in it split the libpq connection string, and an empty one made libpq read
  the database name as the password.
- **`DbPool::acquire()` waits on a fully lent-out pool.** With every
  connection in use it spun a core for ten seconds instead of waiting, and on
  macOS the connection being handed back could not get in, so it threw "pool
  exhausted".
- **`MqttClient` no longer deadlocks on connect with Paho C 1.3.13** (Ubuntu
  24.04). Paho calls `connected()` with its lock held, and the "online" status
  publish asked `is_connected()`, which takes that lock: the client hung for
  good on its first connect when it had a `topic_prefix`. Present since 1.6.15.
- **The library links against a distribution's libpqxx on Linux.** It builds
  as C++17 there (C++20 elsewhere), as hms-cpap does: Debian and Ubuntu build
  libpqxx as C++17, and a C++20 build of the database code did not link.
  `-DCMAKE_CXX_STANDARD` still wins.
- The release's Linux build runs on Ubuntu 24.04: on 26.04 (`ubuntu-latest`)
  the libpqxx package aborts every program at exit, which failed v1.9.0's.

### Tests
- Line coverage of the whole library from 38.5% to 98%: the database pool,
  queries and event logger against a real PostgreSQL, the LLM client through
  a local fake HTTP server, the rest of the config sections. CI fails under
  80%.

## v1.9.0 (2026-12-03)

### Added
- **A publish tap.** `MqttClient::setPublishTap(fn)` sees every publish of
  every client in the process before the broker does, connected or not, and
  returns false to keep a message off the broker. Unset, publish behaves as
  before. A tap that throws is logged and the publish goes on.
- **An offline client.** An empty `broker` makes no Paho client: `connect()`
  and `subscribe()` do nothing and `publish()` reaches the tap only. The
  default broker is still `localhost`, so only a caller that asks for no
  broker gets this.
- **`canPublish()`**: true when the broker is connected or a tap is set. For
  deciding whether to publish; `isConnected()` still reports the broker alone.

## v1.8.1 (2026-12-01)

### Fixed
- **An Anthropic reply that thinks first is read.** `generate` and
  `generateVision` took the text of the first content block, and a model that
  thinks (Claude Sonnet 5.5, Opus 5.5) puts a thinking block first, so every
  call failed with `type_error.302`. Every text block is now joined in order and
  any other block is skipped (`LLMClient::anthropicText`).

## v1.8.0 (2026-11-25)

### Added
- **Every call reports what it was billed for.** New `LLMUsage` (fresh input,
  cache write, cache read, output, and `reported`) on `LLMToolResponse` and
  `LLMResponse`, filled by `generateWithTools`, `generateStream` and
  `generateStreamWithTools` for all four providers. Cache write and cache read
  are kept apart, because a prefix that is written on every call instead of
  read looks the same in one input total and costs many times more.
  Providers that fold cached tokens into their prompt count (OpenAI, Gemini)
  have them subtracted from `input_tokens`, so nothing is counted twice.
  `reported` is false when the provider sent no usage: the zeros then mean
  "unknown", not "free".
- `tool_format::parseUsage(provider, body)` and
  `tool_format::feedStreamUsage(provider, line, usage)`, testable with no HTTP.

### Changed
- OpenAI-compatible streams ask for `stream_options: {include_usage: true}`,
  without which they report no usage at all. The last chunk then carries
  `usage` and empty `choices`, which the text and tool parsers already skip.

## v1.7.0 (2026-11-25)

### Added
- **Bearer auth for Anthropic-compatible endpoints.** `LLMConfig::auth_scheme`
  (default `"x-api-key"`) selects how the ANTHROPIC provider presents its key.
  `"bearer"` sends `Authorization: Bearer <key>` instead, which servers that
  speak the Messages API but reject `x-api-key` (for example ollama.com's
  `/v1/messages`) require. Applies to `generate`, `generateVision`,
  `generateWithTools` and `generateStream`. New static
  `LLMClient::anthropicAuthHeader(config)` builds the header line. The default
  is unchanged, so existing callers send exactly what they sent before.

## v1.6.19 (2026-10-07)

### Added
- **Prompt caching for Anthropic tool loops.** `LLMConfig::prompt_cache`
  (default off) adds a top-level `cache_control: {type: ephemeral}` to
  `generateWithTools` requests, which the API places on the last cacheable
  block. A tool loop resends the system prompt, the tool list and the whole
  conversation on every turn; with caching on, the unchanged prefix is billed
  at the cache-read rate. Off by default because a one-shot call would pay the
  cache write for nothing.

### Fixed
- **Anthropic tool loops send the assistant turn back as it came.** The
  assistant message was rebuilt from its text and tool calls, which dropped
  any `thinking` block. Current Claude models think by default and expect
  those blocks returned unchanged in the next turn of a tool loop.
  `parseAnthropicToolResponse` now keeps the response's content array in
  `LLMToolResponse::provider_content`; set it on the assistant `ChatMessage`
  (`provider_content`) and `buildAnthropicMessages` sends it verbatim. A
  message without it is built as before.

## v1.6.18 (2026-10-04)

### Fixed
- **`MqttClient` could deadlock on a subscribe.** `subscribe()` held the
  client's lock across the Paho subscribe and its wait, while Paho's receive
  thread held Paho's lock to deliver a message into `message_arrived()`, which
  takes the client's lock. A second subscribe made while the first one's
  retained messages were still arriving hung both threads for good, and with
  them every later publish and delivery. A service subscribing to a few topics
  at startup, one of them retained, is exactly that. The lock now covers the
  client's own subscription tables only: Paho is called, and callbacks run,
  without it (`subscribe()`, `message_arrived()`, the re-subscribe in
  `connected()`). A callback may now subscribe or publish too.
- New broker test: 200 retained messages, then 20 rounds of two subscribes
  under a 30 s deadline. It hangs on v1.6.17 and passes here.

## v1.6.17 (2026-10-03)

### Fixed
- **Builds on Windows (MSVC) again.** `time_utils.cpp` called `gmtime_r` and
  `timegm`, which are POSIX; MSVC has `gmtime_s` and `_mkgmtime`. Both now go
  through two small helpers that pick the right one. `llm_client.cpp` called
  a bare `std::min`, which the `min()` macro from `windows.h` (through curl)
  breaks; it is parenthesised. A config test assigned a
  `std::filesystem::path` to a `std::string`, which on Windows converts only
  to a wide string; it calls `.string()`.
- **The LLM tests run on Windows.** Their names used an em dash, which CTest
  on Windows hands to Catch2 garbled ("No test cases matched"), so 62 tests
  "failed" without running. Test names are ASCII now.
- **CI no longer fails on the broker test when there is no broker.** The test
  calls Catch2's `SKIP()`, which exits 4, and CTest counted that as a failure.
  `mqtt_tests` now sets `SKIP_RETURN_CODE 4`, so it reports as skipped. Linux
  CI had been red on this since v1.6.15.

## v1.6.16 (2026-10-02)

### Added
- **`generateStreamWithTools`: a tool round that streams its text.** An agent
  loop runs `generateWithTools` until the model stops asking for tools, and
  the round where it stops IS the answer, written in full and buffered. The
  only way to show it streaming was to throw it away and ask again with
  `generateStream`, which writes the whole answer twice. This call offers the
  tools and streams: text deltas go to the callback as they arrive, tool
  calls are assembled from their fragments and returned whole, and returning
  false from the callback stops the transfer and sets the new
  `LLMToolResponse::stopped_by_consumer`.

  Streams on OpenAI. Other providers get `generateWithTools` with the text
  handed to the callback in one piece; `supportsStreamingTools()` tells them
  apart.

- Two recorded OpenAI streams (`llm/tests/fixtures/`) replayed through the
  parser, and a live test that runs only when `OPENAI_API_KEY` is set.

## v1.6.15 (2026-09-27)

### Fixed
- **`MqttClient` announces `<topic_prefix>/status online` on every connect.**
  The client sets a retained LWT of `offline` on that topic, but only the
  caller ever published `online`, once, at startup. When the broker restarted,
  it published the LWT, the client reconnected on its own, and the retained
  `offline` stayed. Home Assistant entities that use the topic for
  availability showed unavailable until the service itself was restarted.

  `connected()` now publishes the retained `online` itself, on the first
  connect and after every automatic reconnect. Callers that still publish it
  at startup are harmless and can drop that line.

- New `mqtt_tests` target with a broker test: it takes the client id over to
  force the LWT, then waits for the reconnect to restore `online`. It needs a
  real broker (`HMS_MQTT_TEST_BROKER`, plus `_PORT`, `_USER`, `_PASS`) and
  skips without one.

## v1.6.14 (2026-09-01)

### Added
- **`generateWithTools` can force a specific tool.** New optional `force_tool`
  argument, after `abort_flag` so every existing call site is unchanged. Empty
  (the default) leaves the choice to the model, exactly as before.

  Offered a tool it does not think it needs, a model will often answer from its
  own training instead, and the reply comes back fluent, plausible and
  ungrounded. `cpapdash-ai`'s `WebSearch` already worked around this by talking
  to the OpenAI Responses API directly with `"tool_choice":"required"` and
  measured it: unforced returned 0 citations, forced returned 3. This brings the
  same control to the normal conversational path.

  The per-provider shape lives in `tool_format::applyToolChoice`, alongside the
  other provider differences and unit-tested there, rather than inline in
  `generateWithTools` where it cannot be tested without a live HTTP call.

  | Provider | Field |
  |---|---|
  | OpenAI | `tool_choice: {type: function, function: {name}}` |
  | Anthropic | `tool_choice: {type: tool, name}` |
  | Gemini | `toolConfig.functionCallingConfig: {mode: ANY, allowedFunctionNames: [name]}` |
  | Ollama | **not supported** |

  Gemini needs both halves: `mode: ANY` alone means "call something", which
  would let it pick any tool on the list rather than the named one.

- **`supportsForcedTool()`**, because **Ollama cannot force.** Its `/api/chat`
  has no `tool_choice` equivalent, so `force_tool` is ignored there and the
  model may still answer in prose without calling anything. That difference is
  silent in the request body, so it is not faked — a fake would move the failure
  from "unsupported" to "looked supported and quietly did not happen". A caller
  whose correctness depends on the call actually happening must ask this and
  refuse to start, rather than discover it one ungrounded answer at a time.

## v1.6.13 (2026-09-01)

### Fixed
- **Self-healing `DbPool`**: `acquire()` backfills missing connections with
  exponential backoff. Tagged without a changelog entry; recorded here so the
  tag and this file agree.

## v1.6.12 (2026-08-15)

### Fixed
- **`generateWithTools` was broken for Ollama on every round after the first.**
  `buildOllamaMessages` serialised assistant `tool_calls` through the OpenAI
  serializer, which renders `arguments` as a JSON **string**. Ollama requires a
  JSON **object** and rejects the entire request with

      {"error":"Value looks like object, but can't find closing '}' symbol"}

  which reads like a malformed body rather than a type mismatch in one field.

  The first round never carries `tool_calls`, so it always worked; the break
  only appeared on the second round, when the assistant's own tool call is
  echoed back alongside the tool result. Any Ollama tool loop therefore died
  the moment it actually used a tool. Found by running a real agent loop
  against the relay, not by a unit test.

  OpenAI still gets the string form, so the two builders must not be collapsed
  back into one. Both directions now have a test.

## v1.6.11 (2026-08-14)

### Added
- **`LLMClient::generateStream()`** — streaming chat completion, text only, on
  all four providers. `on_delta` is called per text fragment as it arrives and
  returning `false` from it stops the transfer, which is a consumer's stop
  button and is distinct from `abort_flag` (another thread cancelling). The
  complete text is returned in the result as well, so a caller that only wants
  the whole answer can ignore the deltas.

  Deliberately takes no `tools` parameter. Tool rounds have nothing to show a
  user, so they stay on `generateWithTools`; this is for the final answer turn,
  which is where the waiting happens.

- **`tool_format::parseStreamLine(provider, line)`** — extracts the text delta
  from one raw stream line. Every provider here is line-oriented (Ollama sends
  NDJSON, the other three send SSE), so line assembly happens once in
  `httpPostStream` and each provider only has to interpret a line. Exposed
  through `llm_tool_format.h` so streaming is testable against captured frames
  with no HTTP involved, matching how the tool parsers are already tested.

### Notes for consumers
- **Reasoning is not answer text, and both ride the same stream.** Anthropic
  sends `thinking_delta` and `input_json_delta` next to `text_delta`, and
  reasoning models on Ollama (measured on `gpt-oss:120b`) emit a `thinking`
  field alongside an *empty* `content` for the whole reasoning phase. Only
  `content` and `text_delta` are treated as answer text, so a model's private
  planning never reaches a caller. Both cases are covered by tests.
- **Time to first token is not time to first word on a reasoning model.**
  Measured against the relay: 119 thinking frames arrive between 0.28s and
  0.94s, and the first actual content frame lands at 0.94s with the answer
  complete at 1.36s. A UI that shows nothing until the first content delta will
  look frozen for about a second.
- Gemini uses `:streamGenerateContent?alt=sse`. Without `alt=sse` that endpoint
  streams a JSON array rather than server-sent events, which no line parser
  would handle.
- A malformed frame costs one fragment, not the answer: it is skipped and the
  transfer continues.
- Verified live against OpenAI (`gpt-4.1-nano`, 38 deltas, first at 0.81s) and
  the Ollama relay (`gpt-oss:120b-cloud`, 70 deltas), including the stop button,
  `abort_flag`, and a 401 producing zero deltas rather than emitting the error
  body as text.

## v1.6.10 (2026-08-14)

### Documentation
- **`LLMProvider::OPENAI` means any OpenAI-compatible server**, not
  api.openai.com specifically. `endpoint` has always been a base URL that the
  provider appends its own path to, so OpenAI, OpenRouter, LM Studio, vLLM,
  llama.cpp and Ollama's own `/v1` surface all work by pointing `endpoint` at
  them. Nothing about that behaviour changed; it was simply never written down,
  and a consumer reading "OpenAI/ChatGPT" reasonably concluded a local server
  was out of scope.
- `OLLAMA` is documented as being separate because it speaks its own
  `/api/generate` protocol, not because Ollama is unreachable through `OPENAI`.


## v1.6.9 (2026-08-08)

### Fixed
- **DbPool connection-slot leak**: `DbPool::acquire()` permanently leaked a pool
  slot when a connection failed its `SELECT 1` liveness check *and* the
  subsequent `create_connection()` reconnect also threw (e.g. Postgres briefly
  unreachable). The popped connection was not yet wrapped in a `ConnectionGuard`,
  so the `throw;` destroyed it without returning it to the pool. With a small
  `pool_size`, a single DB outage could leak every slot, after which all
  `acquire()` calls failed with "DB pool exhausted — no connection available
  after 10s" until the process was restarted. The slot is now returned to the
  pool before rethrowing, making the pool self-healing across transient outages.

## v1.6.5 (2026-03-18)

### Added
- `generateWithTools()` — LLM function calling for all 4 providers (Ollama, OpenAI, Gemini, Anthropic)
- `embed()` — text embedding generation (Ollama, OpenAI)
- `toVectorLiteral()` — pgvector literal formatter
- New structs: `ToolDefinition`, `ToolCall`, `ChatMessage`, `LLMToolResponse`
- Internal `llm_tool_format.h` for testable serialization/parsing helpers
- `llm_tests` Catch2 target (30 tests for tool serialization, response parsing, embeddings)

## v1.5.1 (2026-03-14)

### Fixed
- **OpenAI GPT-5+ compatibility**: Use `max_completion_tokens` instead of `max_tokens` in OpenAI
  chat completions request (required by GPT-5.2 and newer models)

## v1.5.0 (2026-03-14)

### Changed
- **Namespace migration**: `yolo::` -> `hms::` across all modules (config, common, db, mqtt)
  - `hms::ConfigManager`, `hms::MqttClient`, `hms::DbPool`, `hms::EventLogger`
  - `hms::time_utils`, `hms::api_queries`
  - Config struct defaults (model paths, topic prefixes, log paths) unchanged
- All tests updated to use `hms::` namespace

## v1.4.0 (2026-03-14)

### Added
- **LLM module** (`llm/`): Multi-provider LLM client (`hms::LLMClient`) in `hms` namespace
  - Ollama (`/api/generate`), OpenAI (`/v1/chat/completions`), Google Gemini (`/v1beta/models/:generateContent`), Anthropic Claude (`/v1/messages`)
  - Configurable temperature, max_tokens, timeout
  - Ollama model eviction via `keep_alive_seconds` (default 0 = unload from VRAM after call)
  - Prompt template file loading and `{placeholder}` substitution
- **`hms_llm` CMake target**: Standalone static library (nlohmann_json + curl only), no DB/MQTT/config deps. Consumers can link just `hms_llm` without pulling the full `hms_shared` target.
- CMakeLists.txt bumped to v1.4.0, added `find_package(CURL)` dependency

## v1.3.0 (2026-03-11)

### Added
- **periodic_vision config**: Separate `LlavaConfig` for periodic snapshot vision model (e.g. moondream), parsed from `periodic_vision` YAML section

## v1.2.0 (2026-03-04)

### Added
- **Search APIs**: full-text search (FTS) and semantic vector search over ai_vision_context + periodic_snapshots
- **Periodic snapshot queries**: insert and query periodic snapshots for timeline display
- **Config**: `ollama_url` field in config manager
- 280 lines of Catch2 tests for search and snapshot queries

## v1.1.0 (2026-03-02)

### Added
- **GPU config**: `gpu_enabled` field in CameraConfig and detection config
- Config manager tests for GPU fields

## v1.0.0 (2026-02-27)

### Initial release
- **common**: time_utils (ISO 8601 formatting)
- **config**: config_manager (YAML parsing for cameras, MQTT, DB, detection, timeline, logging)
- **db**: db_pool (PostgreSQL connection pool with pqxx), event_logger, api_queries
- **mqtt**: mqtt_client (Paho MQTT C++ wrapper)
- 24 Catch2 unit tests
