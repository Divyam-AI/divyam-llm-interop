# Divyam LLM Interop

A minimal, provider‑agnostic library for interoperable AI model requests and
responses. Divyam LLM Interop provides a unified interface for interacting with
models across providers while maintaining consistent request and response
semantics.

The chat interop layer supports Chat Completions, OpenAI Responses, native
Gemini, and the text/client-tool subset of Anthropic Messages. It translates
requests, non-streaming responses, and streaming events through a shared
semantic representation. Documents, native provider tools, citations,
Realtime/Live, batch, and token-count APIs are outside the supported profile and
fail closed rather than being silently flattened. Images are supported only from
Anthropic Messages to Chat Completions and Responses targets: user images become
image parts, and images returned in a `tool_result` follow the turn's tool
messages as a user message, since Chat Completions tool messages carry only
text. A target declaring `supports_vision: false`, or native Gemini, refuses
them.

Claude Code's server-side safety review (`safeguards` in the request,
`safeguard_results` in the response) runs only where Anthropic runs it, and
that depends on the endpoint's platform, region and credential rather than the
model. An endpoint declares the review types it runs in its
`anthropic_safeguards` capability, such as `["dangerous_tool_use"]`. A request
keeps the `safeguards` entries its target declares; with none left, the field
and the `afk-mode` beta are removed, on Anthropic targets as on every other
API, so an endpoint is never sent a review it may refuse. Claude Code then gets
no verdict and judges the action with its own classifier, a separate model
call. Verdicts pass through unchanged between Anthropic endpoints, including
explicit nulls and their place on streaming `message_start` and `message_delta`
events, so tool-use IDs still match; a non-Anthropic client never receives
them, and a lost verdict is logged as a warning that leaves the payload out.
See
[Claude Code classifier
billing](https://code.claude.com/docs/en/auto-mode-classifier-billing).

Anthropic Messages requests translated to another protocol keep what the
target can express and drop what is only a hint:

- Prompt-cache controls, citations on text blocks, `defer_loading`,
  `eager_input_streaming`, metadata keys other than `user_id`, and the
  operational fields `context_management`, `safeguards`, `service_tier`,
  `inference_geo`, `speed`, `fallbacks`, `container` and `diagnostics` are
  dropped. Explicit nulls on optional fields count as absent.
- Deferred tools are sent with every other tool, so a `tool_reference` that a
  client-side tool search returns in a `tool_result` becomes a line telling the
  model the named tool is available. A reference to a tool the request does
  not declare is invalid, as Anthropic treats it.
- `output_config.effort` maps to the target's reasoning effort, with `xhigh` and
  `max` lowered to `high`. Without an explicit effort, an enabled thinking budget
  maps to `low` up to 4096 tokens, `medium` up to 16384 and `high` above that,
  and adaptive thinking maps to the target's `default_reasoning_effort`
  (`medium` when it declares none). Targets without a reasoning control drop
  the effort.
- A tool's `strict` flag maps to the function `strict` flag when the schema
  meets OpenAI's strict requirements (every property required and
  `additionalProperties: false` on every object); otherwise the tool is sent
  non-strict.

When translating function tools to Claude, the library converts array-valued
`items` to JSON Schema 2020-12 `prefixItems`. The old `additionalItems` rule
becomes `items`. For example, `additionalItems: false` forbids extra entries
without making every position mandatory. Local JSON Pointers to the translated
positions and tail follow those changes.

A request from another protocol to Claude maps `reasoning_effort` or
`reasoning.effort` to adaptive thinking with `output_config.effort` (`minimal`
becomes `low`), or to a thinking budget of 4096, 16384 or 32000 tokens for models
that only take one. `none`, or no effort on a model that reasons by default,
sends thinking disabled; a model that cannot stop reasoning never receives
disabled and gets the lowest effort instead.

Claude caches a prompt only when the request marks it, and clients of other
protocols never do, since OpenAI and Gemini cache a repeated prefix on their
own. A request from another protocol to an endpoint declaring
`supports_automatic_prompt_cache: true` is therefore sent a top-level
`cache_control: {"type": "ephemeral"}`, Anthropic's automatic caching, and
cache reads and writes come back in the client's usage fields. Whether a
target takes the field depends on the platform, not the model: Anthropic's
API takes it, and Bedrock's `bedrock-runtime` may refuse it with a 400 for the
same models. A provider name cannot tell where a request really goes, so an
endpoint that does not declare the capability is sent none, whatever its
provider. Claude on Vertex AI and on Azure takes the field too, according to
Anthropic's docs, but is sent it only once its endpoint declares the
capability. Requests in Anthropic's own protocol keep whatever markers they
carry.

The top-level marker places a breakpoint after the last message, which serves
a request repeating the whole of an earlier one, such as the next turn of a
conversation. The system prompt is also sent as a text block carrying the same
marker, so a request that keeps the tools and system prompt and asks something
else reads them back, as OpenAI and Gemini would have. Both breakpoints carry
the same lifetime, and a target that drops `cache_control` is sent neither.

A cached prefix lives five minutes, refreshed each time it is read, so an
active conversation keeps it. An endpoint's `automatic_prompt_cache_ttl`
capability, `"5m"` or `"1h"`, is sent as the marker's `ttl`; it never turns
caching on for an endpoint that does not declare it. A one-hour write costs
twice base input against 1.25 times for five minutes, and pays off only when
conversations pause for longer than five minutes.

Anthropic caches per model. A caller that sends each turn of a conversation to
a different Claude model, as a router may, pays the write premium on every
turn and never reads the cache back, so caching costs more than it saves
there. Keep a conversation on one model to benefit, or leave the capability
unset on endpoints that serve such traffic.

The endpoint's lifetime is also the longest a client gets. A Chat Completions
or Responses client's `prompt_cache_retention` may shorten it (`in_memory` is
five minutes) but never lengthen it: `24h` gets the endpoint's lifetime. An
unknown retention is ignored. `prompt_cache_key` has no Claude counterpart and
is left out. A request translated for any other target carries neither field.

### Structured output

Each API's request for JSON reaches the target in the target's own form:

- Gemini's `responseJsonSchema` is JSON Schema already; `responseSchema`, its
  OpenAPI subset, is converted (`OBJECT` becomes `object`, `nullable` a `null`
  type). Either becomes a non-strict `json_schema` response format, since
  Gemini's schemas leave properties optional. The JSON MIME type without a
  schema is JSON mode. Gemini's `text/x.enum` answers with a bare value no
  other API can ask for, and is refused naming the field.
- Claude takes the schema in `output_config.format`. As Anthropic's SDKs do,
  every object gets `additionalProperties: false`, and constraints Claude
  rejects (`minimum`, `maximum`, `multipleOf`, `minLength`, `maxLength`,
  `maxItems`, `minItems` above 1) move into the field's description.
- JSON mode carries an instruction to answer with JSON alone. Claude has no
  JSON mode, and OpenAI's requires the word in the messages; on the Responses
  API it must be in the input rather than the instructions.

### Reasoning across endpoints

Each endpoint's reasoning state belongs to a signing domain: the declared
`anthropic_wire_profile` (or `responses_wire_profile`), otherwise the endpoint's
protocol, provider and model. Endpoints sharing an `anthropic_wire_profile` are
forwarded natively. On any other route to an Anthropic-format client, reasoning
travels back in the content blocks the client returns on its next request:

- Thinking from Claude keeps its text; its signature, and redacted thinking
  data, are wrapped in an envelope (`dvm1.` plus base64url JSON naming the
  domain) so they are replayed only to that domain.
- Readable reasoning from another provider becomes a thinking block for
  display. Opaque state another provider returns travels in a
  `redacted_thinking` envelope block: an OpenRouter-style gateway's
  `reasoning_details`, Gemini `thoughtSignature` values keyed to the function
  call (or text) they came on, or OpenAI Responses reasoning items with their
  `encrypted_content`, in output order. The block goes ahead of the text and
  tool calls, where Claude puts its thinking, since clients read the answer
  from the blocks after it; state reported only after the text has started
  ends the answer. An answer with no such state gets no extra block.

On the next request, each endpoint receives only its own state, and envelopes
never reach a provider: Gemini gets each signature back beside its
`functionCall` or text part, and a Responses endpoint gets its reasoning items
back ahead of the call or message they led to. Requests from Anthropic-format
clients to a reasoning Responses endpoint ask for
`include: ["reasoning.encrypted_content"]`, unless it declares
`supports_encrypted_reasoning: false` or the request uses server-side state.

A Responses-format client (Codex) returns reasoning items itself: encrypted
items go back unchanged on a native route (a shared `responses_wire_profile`)
and are left out on any other, and readable items reach a Chat Completions
endpoint as `reasoning_content`. No route is refused for the reasoning state a
conversation carries; see
[Reasoning across providers](docs/reasoning-across-providers.md).

Tool calls a model cannot verify are rewritten as narration of past events, in
the form `[Earlier, another assistant called the tool Read with input {...}.]`
and `[The tool Read returned: ...]`, without call IDs:

- Claude, with thinking on: the unfinished tool exchange at the end of the
  conversation, when its assistant turn has no thinking this endpoint can
  verify, whoever produced it. Claude then starts a fresh turn with thinking
  on.
- Gemini 3: every step of the current turn (since the latest user message other
  than function responses) whose first function call has no signature from this
  endpoint, with the function responses answering it, when the endpoint
  declares `gemini_foreign_call_policy: "flatten"`. The catalog declares
  `"skip_signature"` for Gemini 3 and 4, which keeps such calls with Google's
  `skip_thought_signature_validator` value instead, at some cost to reasoning
  quality: clients in OpenAI formats return no signatures, so every call of
  their tool loop arrives unsigned. Base64 images, including those a tool
  returned, reach native Gemini as `inlineData`.

### Endpoint reasoning overrides

Any capability can be overridden per endpoint. In the Divyam Router this is the
endpoint's `model_configs.endpoint_capabilities`, for example:

```json
{"endpoint_capabilities": {"default_reasoning_effort": "low", "reasoning_dialect": "openrouter"}}
```

`default_reasoning_effort` (`low`, `medium` or `high`) is the effort used when
a client asks for adaptive thinking without a level; the Claude catalogue
declares `high`, and `medium` for Claude Opus 5.5 and Claude Haiku 5.5.
`anthropic_wire_profile`, `reasoning_dialect`, `supports_encrypted_reasoning`
and `gemini_foreign_call_policy` are set the same way.

`supported_tool_choices` lists the tool choices a target accepts: `auto` (the
model decides), `none`, `required` (some tool must be called) and `named` (a
given tool must be called), read from each API's own form -- Anthropic's
`any` is `required`, Gemini's `ANY` with one allowed function is `named`.
Unset, all four are accepted. A request choosing another is refused with
`TargetCapabilityError` on every route, native ones included, rather than sent
to be refused by the provider or answered without the tool it demanded. The
catalogue declares `["auto", "none"]` for Claude Opus 5.5, Sonnet 5.5, Fable
5.1 and Mythos 5.1, which Anthropic documents as refusing a forced tool on
every platform. An endpoint's declaration replaces the model's.

## Installation

```shell
# Install from PyPI
pip install divyam-llm-interop
```

See [PyPI](https://pypi.org/project/divyam-llm-interop/)

## Usage

The primary API for text based chat request and response conversion
is [ChatTranslator](./src/divyam_llm_interop/translate/chat/translate.py).

### Translate a chat request

```python
from divyam_llm_interop.translate.chat.api_types import ModelApiType
from divyam_llm_interop.translate.chat.translate import ChatTranslator
from divyam_llm_interop.translate.chat.types import ChatRequest, Model

# Translate gemini-1.5-pro Chat Completions API request to a gpt-4.1
# Responses API request
translator = ChatTranslator()
chat_request = ChatRequest(
    body={
        "model": "gemini-1.5-pro",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a highly knowledgeable trivia assistant. "
                    "Provide clear, accurate answers across history, geography, "
                    "science, pop culture, and general knowledge. "
                    "When explaining, keep it concise unless asked otherwise."
                ),
            },
            {"role": "user", "content": "What is the capital of India?"},
        ],
        "temperature": 0.7,
        "top_p": 1.0,
        "max_tokens": 100000,
        "presence_penalty": 0.5,
    }
)
source = Model(name="gemini-1.5-pro", api_type=ModelApiType.COMPLETIONS)
target = Model(name="gpt-4.1", api_type=ModelApiType.RESPONSES)
translated = translator.translate_request(chat_request, source, target)
```

Anthropic Messages and Chat Completions both use `messages`, so request-body
heuristics cannot distinguish them safely. Callers must supply the ingress API
type explicitly:

```python
source = translator.find_request_model(
    model_name=request_body["model"],
    request_body=request_body,
    api_type=ModelApiType.ANTHROPIC_MESSAGES,
)
```

Callers that omit `api_type` keep the existing detection behavior: a
`messages` body is treated as Chat Completions. A model name containing
`claude` never changes protocol detection.

The supported profile fails closed when a destination cannot preserve a
requested semantic. In particular, Anthropic `stop_sequences` can map to Chat
Completions, Gemini, or Anthropic, but not to OpenAI Responses because Responses
has no exact stop-sequence request control.

Tool continuations targeting OpenAI Responses use separate top-level
`function_call` and `function_call_output` input items for every source
protocol. The existing
`DIVYAM_RESPONSES_TRANSLATOR_FLATTEN_FUNCTION_OUTPUT=True` opt-in remains for
vLLM versions that require the legacy flattened function-output workaround.

### Translate chat response

```python
from divyam_llm_interop.translate.chat.api_types import ModelApiType
from divyam_llm_interop.translate.chat.translate import ChatTranslator
from divyam_llm_interop.translate.chat.types import ChatResponse, Model

# Translate Responses API response to Chat Completions API Response.
translator = ChatTranslator()

# Response body most likely obtained from a LLM call.
chat_response = ChatResponse(
    body={
        "id": "resp_abc123",
        "object": "response",
        "model": "gpt-4.1",
        "created": 1733400000,
        "output": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "The capital of India is New Delhi.",
                    }
                ],
            }
        ],
        "usage": {"input_tokens": 35, "output_tokens": 10, "total_tokens": 45},
        "metadata": {"temperature": 0.7, "top_p": 1.0, "presence_penalty": 0.5},
    }
)

source = Model(name="gpt-4.1", api_type=ModelApiType.RESPONSES)
target = Model(name="gpt-4.1", api_type=ModelApiType.COMPLETIONS)
translated = translator.translate_response(chat_response, source, target)
```

### Read the provider's finish reason

Translation maps each finish reason to the target API's nearest value.
Several provider reasons share one target value. The original reason stays
on the translated result, so a caller can still tell them apart.

Use the wire value for ordinary handling. Read `provider_finish_reasons`
when the wire value can't tell cases apart, such as Gemini
`MALFORMED_FUNCTION_CALL`, which reads as `stop`. It also suits logs and
metrics, such as counting Gemini `RECITATION` stops.

`ChatResponse.provider_finish_reasons` and
`ChatResponseStreaming.provider_finish_reasons` map a choice index to a
`ProviderFinishReason(api, reason)`. The reason is exactly what the provider
sent. It is never written into the wire body or a stream event.

The indexes are the provider's choice indexes. The dict can hold a choice
that the target body dropped, such as the second choice of a Chat answer
translated to Responses.

```python
from divyam_llm_interop.translate.chat.unified.provider_finish_reason import (
    ProviderFinishReason,
)

translated = translator.translate_response(chat_response, source, target)
original = translated.provider_finish_reasons.get(0)
if original:
    metrics.increment("finish_reason", tags={"reason": original.reason})
```

A stream fills its dict as events are read. The dict is complete once the
stream has ended, and may be partial before that.

```python
stream = translator.translate_response_streaming(chat_response, source, target)
async for event in stream.stream:
    ...
original = stream.provider_finish_reasons.get(0)  # complete here
```

The dict is also filled when source and target share an API and nothing is
translated. It is empty when the provider sent no finish reason.

Treat an empty dict as unknown, not as a normal stop.

What the reason string holds, by provider API:

| Provider API | Reason |
|---|---|
| Chat Completions | `finish_reason`, such as `stop` |
| Anthropic Messages | `stop_reason`, such as `model_context_window_exceeded` |
| Gemini | `finishReason`, or `promptFeedback.blockReason` under index 0 when the prompt was blocked before any candidate |
| Responses | `incomplete_details.reason` when incomplete, else the status, such as `completed` or `cancelled` |

How Gemini finish reasons read on each target API:

| Gemini `finishReason` | Chat Completions | Anthropic Messages | Responses |
|---|---|---|---|
| `STOP` | `stop` (`tool_calls` after a function call) | `end_turn` (`tool_use` after a function call) | `completed` |
| `MAX_TOKENS` | `length` | `max_tokens` | `incomplete`, `max_output_tokens` |
| `SAFETY`, `PROHIBITED_CONTENT`, `BLOCKLIST`, `SPII`, `RECITATION`, `IMAGE_SAFETY`, `IMAGE_PROHIBITED_CONTENT`, `IMAGE_RECITATION`, `MODEL_ARMOR` | `content_filter` | `refusal` | `incomplete`, `content_filter` |
| `MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, any other | `stop` | `end_turn` | `completed` |
| Prompt blocked before any candidate (`promptFeedback.blockReason`) | `content_filter` | `refusal` | `incomplete`, `content_filter` |

Other provider reasons keep their nearest wire value too. Anthropic
`model_context_window_exceeded` reads as `length`. Responses `cancelled`
reads as `stop` in a Chat Completions stream.

## Model Name Resolution and Fallback

When a request model name is resolved against the catalog, matching happens in
this order, first for the name without a Bedrock model ID's qualifiers -- an
inference profile's geography and the vendor, so
`global.anthropic.claude-opus-5-5` resolves as `claude-opus-5-5` -- then with
the vendor joined on, as `deepseek.v4-pro` is `deepseek-v4-pro`, then, when
neither finds anything, for the name as given:

1. Exact normalized name match (`provider/model-name` and case differences are
   normalized).
2. Explicit catalog override via `name_match.regex` in model YAML.
3. Generic best-effort fallback in code:
    - strips punctuation (`-`, `_`, `.`) for comparison,
    - matches runtime names that extend a known catalog name's canonical form
      (longest match wins).

Runtime names that include `-instruct` in the segment you care about (for
example
`llama-3.2-3b-instruct-ft-v1`) align with the `*-instruct` catalog entry; a name
like `llama-3.2-3b-experiment_2026` aligns with the non-instruct base if both
exist. Use `name_match.regex` if you need a different mapping.

This means fine-tuned/runtime names like `gemini-2.0-flash-001`,
`llama-3.2-3b-instruct-ft-custom-v1`, or `qwen-3-8b-adapter_x` can resolve
without adding model-specific regex in config.

### Adding New Models

To add a new model family, start with canonical names only in:
`src/divyam_llm_interop/config/translate/chat/models/*.yaml`.

Example:

```yaml
- name: mymodel-4b
- name: mymodel-4b-instruct
```

In most cases, this is enough because fallback matching handles runtime
suffixes. Add `name_match.regex` only when you need an explicit override or a
non-standard alias.

Example override:

```yaml
- name: mymodel-4b-instruct
  name_match:
    regex:
      - "^vendor-special-4b-v\\d+$"
```

Use override regex when:

- naming does not share a stable base with catalog names,
- multiple catalog names could match and you must force one,
- you need provider-specific alias behavior.

## Development Environment Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python, the virtual
environment, and all dependencies. You do not need to install Python or create a
virtual environment manually — uv handles all of that.

### Quick start

```shell
./scripts/setup-dev.sh
```

This will install uv (if not present), find or install a compatible Python (>
=3.10), sync all dependency groups (dev, test, lint), and create a `.venv`
in the project root.

To upgrade all dependencies and regenerate the lock file:

```shell
./scripts/setup-dev.sh --upgrade
```

After setup, point your IDE's Python interpreter at:

```
<project-root>/.venv/bin/python
```

Manage dependencies via `uv add` / `uv remove` or by editing `pyproject.toml`
and running `uv sync --all-groups` — do not use your IDE's built-in package
manager.

## Contributing

We welcome contributions to improve the library!

### How to contribute

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-improvement`
3. Make your changes
4. Run tests and linters (see below)
5. Submit a pull request

### Contribution guidelines

* Follow existing code style
* Write clear commit messages
* Include tests when adding features or fixing bugs
* Ensure documentation reflects changes

If you're unsure about a change, feel free to open a discussion or draft PR.

### Code Quality Checks

Before submitting your PR, make sure the code passes all checks.

For in-editor linting, formatting, and type checking, open the repo in VS Code
or Cursor and install the recommended extensions (`.vscode/extensions.json`).
Settings use `pyproject.toml` (ruff) and `pyrightconfig.json` (types).

Agent instructions for any AI tool: see [AGENTS.md](AGENTS.md).

#### Run all checks at once

```shell
./scripts/lint.sh
```

#### Auto-fix formatting and lint issues

```shell
./scripts/lint.sh --fix
```

#### Run individual checks

```shell
# Format code
uv run ruff format .

# Check formatting (without modifying files)
uv run ruff format --check .

# Lint code
uv run ruff check .

# Auto-fix linting issues (where possible)
uv run ruff check --fix .

# Type check
uv run pyright .
```

#### License Headers

All `.py` files must include the project license header. The `insert-license`
pre-commit hook checks this automatically on every commit. If a file is missing
the header, you'll see an error like:

```
insert-license..............................................................Failed
- hook id: insert-license
- exit code: 1
- files were modified by this hook

Fixing file: src/divyam_llm_interop/new_module.py
```

The hook inserts the missing headers for you, but the commit is aborted so you
can review the changes. To complete the commit:

```shell
git add -u
git commit
```

To fix all files at once (outside of a commit):

```shell
pre-commit run insert-license --all-files
git add -u
```

The expected header is defined in `LICENSE_HEADER.txt` at the repository root.

### Running Tests

Unit tests (no API keys needed):

```shell
./scripts/test.sh
```

They run across processes, one per CPU; `INTEROP_TEST_WORKERS` sets the
number, and `INTEROP_TEST_WORKERS=1` runs them in one process.

With coverage report:

```shell
./scripts/test.sh --coverage
```

Or manually:

```shell
uv run pytest
uv run pytest --cov=src --cov-report=term-missing
```

#### Integration Tests

Integration tests make live API calls to OpenAI and Google Gemini, translate
responses across all three API formats (Completions, Responses, Gemini), and
validate the output. They are skipped automatically when API keys are not set.

```shell
# Run all integration tests (skips providers without keys)
OPENAI_API_KEY=sk-... GEMINI_API_KEY=... ./scripts/test.sh --integration

# Or via pytest directly
OPENAI_API_KEY=sk-... pytest -m integration

# Run a subset
pytest -m integration -k Completions        # only completions source
pytest -m integration -k Gemini             # only gemini source
pytest -m integration -k streaming          # only streaming tests
pytest -m integration -k tool_call          # only tool call tests
```

| Environment variable       | Default                                            | Description                       |
|----------------------------|----------------------------------------------------|-----------------------------------|
| `OPENAI_API_KEY`           | —                                                  | OpenAI API key                    |
| `OPENAI_BASE_URL`          | `https://api.openai.com/v1`                        | Override for compatible endpoints |
| `OPENAI_COMPLETIONS_MODEL` | `gpt-4.1-mini`                                     | Model for completions calls       |
| `OPENAI_RESPONSES_MODEL`   | `gpt-4.1-mini`                                     | Model for responses calls         |
| `GEMINI_API_KEY`           | —                                                  | Google AI Studio API key          |
| `GEMINI_BASE_URL`          | `https://generativelanguage.googleapis.com/v1beta` | Override for Vertex               |
| `GEMINI_MODEL`             | `gemini-2.5-flash`                                 | Model for Gemini calls            |

## Releasing

Releases are published to PyPI by the **Release** GitHub workflow
(`.github/workflows/release.yml`), never from a local machine: a local
`uv publish` skips CI and leaves the published version without a tag.

To release, run the workflow from `main` (Actions → Release → Run workflow):

- **version** — leave empty to release `main`'s version if it is not yet on
  PyPI, or otherwise the next patch. Set it (for example `0.4.0`) to choose the
  version instead.
- **test-pypi** — publish to TestPyPI only, as a dry run. `main` is not bumped
  and nothing is tagged.

The workflow refuses a version already on PyPI or not higher than the latest,
and a run from any branch but `main`. After CI passes it commits the version to
`pyproject.toml` and `uv.lock` on `main`, tags that commit `vX.Y.Z`, then builds
and publishes the tagged commit and creates the GitHub release. The commit and
the tag are pushed together, before publishing: if `main` moved while CI ran,
the push is refused and nothing is published, so run the workflow again. If a
run fails after tagging, running it again with the same version releases the
existing tag.

Pushing a `vX.Y.Z` tag yourself also releases it, provided the tagged commit is
on `main` and its `pyproject.toml` already names that version.

After a release, raise the pin in the consumers, which pin an exact version:
`divyam-llm-interop` in `divyam_python_libs/pyproject.toml` and
`divyam_router_controller/pyproject.toml`, then relock both
(`poetry lock`). Bump them together: the Router depends on both, so differing
pins do not resolve.

## License

This project is licensed under the Apache License, Version 2.0. You may obtain a
copy of the License at:

https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the [LICENSE](LICENSE)
file for the full license text.

---

Copyright © 2025 DivyamAI Technologies Private Limited. All rights reserved.

### Portable Responses tools and endpoint capabilities

See [Portable Responses tools](docs/portable-responses-tools.md) for generic custom-tool and namespace translation, endpoint overrides, native state compatibility and streaming validation.
