# Release notes

## Unreleased

### A selector can read Claude Code's and Codex's calls alike

- `ChatTranslator.selection_context(request, api_type, harness_neutral=True)`
  returns the selection view without the packaging a coding-agent harness
  wraps around a conversation, so the same task reads the same whichever
  harness sent it. Without the flag the view is unchanged.
- Removed, when recognised by an exact marker: Claude Code's system prompt,
  `<system-reminder>` spans, "Tool loaded." and injected skill text; Codex's
  developer messages and `<environment_context>`; tool-result envelopes (Codex's
  `Script completed` preamble, MCP `{"content": [...]}` results, also nested in
  what a script prints, Claude Code's `{"result": ...}`, Codex's `exec_command`
  record); each harness's notices (`(Bash completed with no output)`,
  `Shell cwd was reset to ...`, `Warning: truncated output ...`, `Read`'s
  line-number gutter); tool-discovery output, which becomes `[tools listed]`;
  and, when a harness prompt was recognised, its tool definitions and
  `max_tokens`. Tool names become bare (`send_message_to_user`, the tools a
  Codex `exec` script calls), and Codex's commentary message joins the tool
  call that follows it, as Claude Code sends them.
- Anything not recognised is kept as it came: a customer application's own
  system prompt, tools or JSON output pass unchanged.

### System turns stay where Claude Code put them

- New endpoint capability `anthropic_system_messages`. An Anthropic Messages
  endpoint declaring it true is sent the `role: "system"` entries in
  `messages` where the client put them, with their `cache_control` and
  `output_config`, on native and translated routes alike. Claude Code sends
  them for Claude Opus 4.8 and later models.
- Unset or false, each entry becomes user content where it sits, the form
  Claude Code itself falls back to for an endpoint that refuses them: its
  blocks, `cache_control` included, form a user turn, which Anthropic reads as
  one with a user turn beside it. An entry between a tool call and its results
  joins the results turn after them. An entry with no content carries only
  its `output_config`, which applies at the top level as before. They were
  lifted into the top-level `system` field before, which changed that field
  on every turn a new entry arrived and invalidated the cached conversation
  after it, so the conversation was billed as uncached input on every turn.
- Either way a later turn begins as the one before it did, so the
  conversation stays cached on every Anthropic Messages endpoint. Declare the
  capability where an endpoint takes the entries, so it reads them as system
  text. The model catalog sets it for no model.
- A translation to another API still lifts the entries into its one system
  prompt.
- Under budget thinking, a system entry between a tool call and its result no
  longer hides the exchange from the rewrite that keeps thinking verifiable.

### Chat Completions clients reach Claude with the fields they send by default

- A Chat Completions request to an Anthropic Messages endpoint is translated
  without the fields Claude has no counterpart for that ask for nothing:
  bookkeeping such as `user`, `metadata`, `service_tier`,
  `safety_identifier` and `store`, settings such as `seed`, `prediction` and
  `verbosity`, the neutral values `logprobs: false`, `top_logprobs: 0`,
  `logit_bias: {}`, penalties of `0`, `modalities: ["text"]` and
  `functions: []`, and any field the translator does not know. Before this,
  any one of them refused the whole request, which locked out clients that
  send them on every call.
- Fields that ask for something the client would miss are still refused,
  naming the field: `logprobs: true`, a non-zero penalty, a non-empty
  `logit_bias`, audio, legacy `functions` and `function_call`,
  `web_search_options`, and other APIs' names for settings that change the
  answer, such as `max_output_tokens`, `stop_sequences`, `top_k` and
  `reasoning`.
- New `ChatTranslateConfig.drop_unsupported_request_fields`, default false.
  Set, those fields are left out too, as a gateway may prefer to serving the
  client nothing.
- New `ChatRequest.dropped_fields`: the names of the fields this policy left
  out, never part of the provider payload. Fields a translator leaves out on
  its own account, such as `stream_options`, are not named.
- `response_format` now reaches Claude from Chat Completions: a JSON Schema
  as `output_config.format`, JSON mode as an instruction to answer with JSON
  alone. It was refused before; a malformed one still is.
- `stream_options` other than `{"include_usage": true}` is accepted and left
  out; Claude's stream reports usage either way.
- Unchanged: `n` above 1, and content Claude cannot read (file and audio
  parts, images outside user and tool turns, refusal parts), are still
  refused. A Chat Completions body naming `safeguards` has it left out, and
  never turns on a review.

### Client fields named like translator state are refused

- On a translated route, a request field named `anthropic_request_raw` or
  starting with `interop_` is refused. The translator keeps its own state
  under those names, and a client field of the same name would have been
  read as that state.

### Tool schemas reach Claude as written

- A Chat Completions, Responses or Gemini client's tool parameters reach a
  Claude model as its `input_schema` unchanged, rather than being refused
  for keywords outside a short portable list. `$defs` and `$ref`, `title`,
  `anyOf`, `default` and the other keywords generated schemas carry are
  JSON Schema, which Anthropic checks itself. Only the object root Anthropic
  requires is checked here.
- A strict tool's schema is fitted to Claude's structured output rules, as
  a `response_format` schema is: objects are closed, and numeric,
  string-length and array-size constraints move into the field's
  description. A strict tool holding a map, an object taking keys it does
  not list, is refused, since closing it would leave it no keys.

### No empty text reaches Claude

- Anthropic refuses a text block that is empty or holds only whitespace.
  Such text beside an assistant turn's tool calls, or as a part of user
  content, is left out, and a turn with no content at all is left out of the
  request; Claude reads the turns either side as one when they share a role.
- An empty last user turn is refused rather than left out, since the request
  would then end on an assistant turn, which Claude continues as its own
  answer.

### Unit tests run in parallel

- `scripts/test.sh`, and so CI, runs the unit tests across processes with
  pytest-xdist, one per CPU by default; `INTEROP_TEST_WORKERS` sets the
  number, and `1` runs them in one process. Integration tests, which call
  live APIs, still run in one.

### Prompt caching on Claude for other protocols' clients

- New endpoint capability `supports_automatic_prompt_cache`. A request
  translated from Chat Completions, Responses or Gemini to an Anthropic
  Messages endpoint declaring it true now carries a top-level
  `cache_control: {"type": "ephemeral"}`, Anthropic's automatic prompt
  caching. Those clients never mark a breakpoint, so before this such requests
  were never cached.
- The system prompt of such a request is sent as one text block carrying the
  same marker, so a request that keeps the tools and system prompt and asks
  something else reads them back from the cache, as its own protocol would
  have. The top-level marker alone places a breakpoint after the last
  message, which only a request repeating the whole of an earlier one
  matches. A request with no system prompt, or one to a target that drops
  `cache_control`, has its system prompt sent as before.
- Unset or false, an endpoint gets no marker, whatever its provider: support
  depends on the platform, Bedrock's `bedrock-runtime` may refuse the field
  with a 400 for the same models the direct API takes it for, and a provider
  name cannot tell where a request really goes. Declare it on each endpoint
  that reaches Anthropic's API. The model catalog sets it for no model.
- New endpoint capability `automatic_prompt_cache_ttl`, `"5m"` or `"1h"`,
  sent as the marker's `ttl`; unset, the marker carries none and Anthropic's
  five-minute default applies. It never turns caching on. Any other value is
  a `ValueError` from `ModelCapabilities.from_dict`, which callers can run
  when their config loads; otherwise translation to that endpoint fails.
- A client's `prompt_cache_retention` sets the lifetime within the endpoint's:
  `in_memory` asks for five minutes, `24h` for the endpoint's lifetime, never
  longer; an unknown value is ignored. It never turns caching on.
- A Chat Completions request to Claude carrying `prompt_cache_retention` or
  `prompt_cache_key` is no longer refused. The key has no Claude counterpart
  and is left out. The unified request carries both fields; a request
  translated for any other target still carries neither.
- Cost: a cached prefix is billed as a cache write, at a premium over plain
  input, and read back at a fraction of it on the next request. A prompt sent
  once and above the model's minimum cacheable length costs a little more on
  an endpoint declaring the capability. A one-hour write costs twice base
  input, against 1.25 times for five minutes.
- Requests in Anthropic's own protocol are unchanged and keep the markers
  they carry.

### The provider's finish reason survives translation

- Gemini `PROHIBITED_CONTENT`, `BLOCKLIST`, `SPII`, `IMAGE_SAFETY` and
  `RECITATION` now read as the target's filter value, as `SAFETY` did. That
  is `content_filter` on Chat Completions, `refusal` on Anthropic Messages,
  and `incomplete` with reason `content_filter` on Responses. They read
  `stop`, `end_turn` and `completed` before. A caller that treats a filter
  reason as a failure will now see failures it did not see.
- New `provider_finish_reasons` on `ChatResponse` and
  `ChatResponseStreaming`: the provider's own finish reason per choice
  index, as `ProviderFinishReason(api, reason)`. It is set on translated
  routes and on same-API passthrough. It is never part of a wire body, and
  `ChatResponse.to_dict()` leaves it out. A stream's dict is complete once
  the stream has ended.
- Other reasons keep their nearest wire value. No new wire values.
- A Responses stream that ends with `response.incomplete` now closes with
  the target's finish value: `length` or `content_filter` on Chat
  Completions, `max_tokens` or `refusal` on Anthropic Messages. It sent none
  before, and Anthropic streams failed with an error.
- A Gemini prompt blocked before any candidate now reads as the target's
  filter value, with one empty choice. It read as no choices, or `completed`
  on Responses, before. Its block reason is in `provider_finish_reasons`. A
  Gemini client still gets the block as Gemini sent it.

## 0.4.1

### Thinking in the form the target takes

- New model capability `supports_budget_thinking`: false for Claude models
  that take thinking only as `{"type": "adaptive"}` with an effort level and
  refuse `{"type": "enabled"}` with a budget. Declared for Claude Opus 4.7
  and Claude Opus, Sonnet and Haiku 5.5.
- An Anthropic Messages request's budget thinking becomes adaptive thinking
  for such a target, its effort chosen from the budget (up to 4096 tokens
  low, up to 16384 medium, above that high) unless the request names one.
- The thinking fit now applies on native Anthropic routes as well as
  translated ones, so adaptive thinking also becomes a budget for a model
  that takes only budgets when the route is served natively.

### Earlier turns reach Claude unchanged across a session

- A tool-calling turn without thinking the target can verify is narrated
  only under budget thinking (`{"type": "enabled"}`), where Claude needs the
  last turn of an unfinished tool loop to carry its thinking. Under adaptive
  thinking a turn may have no thinking, and Claude takes it back as made, so
  it is sent as the tool call it was, from any client API.
- Where turns are narrated, every such turn is, not only the last: Anthropic
  binds each thinking block to the history before it, and a turn narrated
  once and then sent as a tool call made later thinking fail with "bound to
  a different conversation". This holds for Anthropic Messages clients and
  for Chat Completions, Responses and Gemini clients routed to Claude.
- A narrated turn keeps the provider's own tool calls and results, such as
  a web search, as they were.

### Images from Chat Completions, Responses and Gemini clients reach Claude

- Images in user content and in tool results now translate to Anthropic
  `image` blocks instead of being refused: Chat Completions `image_url`
  parts, Responses `input_image` parts in user messages and
  `function_call_output`, and Gemini `inlineData` and `fileData` in user
  turns. A base64 data URL becomes a base64 source, and an http(s) URL a URL
  source that Anthropic fetches.
- Images a client sends in the user turn after a tool result, as pi and
  Codex do, join that turn's tool results.
- Data URL media types are read case-insensitively, with `image/jpg` taken
  as `image/jpeg`; empty text parts beside an image are left out, since
  Anthropic refuses an empty text block.
- Refused, with the reason: an image format Anthropic does not read (only
  JPEG, PNG, GIF and WebP), a data URL that is not base64, any other URL
  scheme, an image uploaded to the Gemini Files API, an image in an
  assistant turn, and non-image media.

## 0.4.0

### Claude Code server-side safety review

- New endpoint capability `anthropic_safeguards`: the server-side review
  types an endpoint runs, such as `["dangerous_tool_use"]`. A request's
  `safeguards` entries reach a target only for the types it declares; with
  none left, the field and the `afk-mode` beta are removed. **Breaking for
  Anthropic-to-Anthropic routes:** they used to forward `safeguards` as sent,
  and now strip it unless the endpoint declares the type, so consumers must
  declare the capability on endpoints that run the review. Other APIs never
  receive it, as before; nothing is refused for it.
- `requested_safeguards(body)` names the types a request asks for, so a router
  can prefer endpoints that run them. `REVIEW_BETAS` lists the review betas a
  gateway may forward, and `is_review_beta()` recognises any dated variant.
- Anthropic clients retain opaque `safeguard_results`, including null values
  and their original streaming envelope position. Non-Anthropic clients
  receive the supported response without verdict metadata, with a warning
  that does not include the verdict payload, logged only when a verdict is
  lost: Anthropic answers an empty list or null where nothing was reviewed. Other unsupported response
  features retain their existing rejection behavior.
- Broader preservation of new response fields, stream events and keep-alives
  is tracked separately in [Switch #415](https://github.com/Divyam-AI/divyam-switch/issues/415).
