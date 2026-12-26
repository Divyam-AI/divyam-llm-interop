# Copyright 2025 Divyam.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import pytest

from divyam_llm_interop.translate.chat.api_types import ModelApiType
from divyam_llm_interop.translate.chat.base.translation_utils import (
    JSON_ONLY_INSTRUCTION,
)
from divyam_llm_interop.translate.chat.translate import (
    ChatTranslateConfig,
    ChatTranslator,
)
from divyam_llm_interop.translate.chat.translation_errors import (
    InvalidProtocolRequestError,
    TargetCapabilityError,
    UnsupportedFeatureError,
)
from divyam_llm_interop.translate.chat.types import ChatRequest, Model


def _anthropic_text_request() -> dict:
    return {
        "model": "claude-sonnet-test",
        "system": "Follow policy.",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 128,
        "temperature": 0.2,
        "top_p": 0.8,
        "stop_sequences": ["END"],
        "stream": False,
    }


@pytest.mark.parametrize("target_profile", ["account-a", "account-b"])
def test_native_anthropic_passthrough_requires_matching_wire_profile(
    translator, target_profile
):
    body = _anthropic_text_request()
    original = copy.deepcopy(body)
    source = Model(
        "source",
        ModelApiType.ANTHROPIC_MESSAGES,
        capability_overrides={"anthropic_wire_profile": "account-a"},
    )
    target = Model(
        "target",
        ModelApiType.ANTHROPIC_MESSAGES,
        capability_overrides={"anthropic_wire_profile": target_profile},
    )
    result = translator.translate_request(ChatRequest(body), source, target)
    if target_profile == "account-a":
        assert result.body == original
    else:
        assert result.body["model"] == "target"
        assert result.body["messages"] == original["messages"]
    assert body == original


def test_completions_to_anthropic_still_enforces_target_tool_capability(
    translator, completions_model
):
    body = {
        "model": completions_model.name,
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a record",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    }
    target = Model(
        "target",
        ModelApiType.ANTHROPIC_MESSAGES,
        capability_overrides={"supports_function_calling": False},
    )
    with pytest.raises(TargetCapabilityError, match="function tools"):
        translator.translate_request(ChatRequest(body), completions_model, target)


# A tool schema as Pydantic generates it: $defs and $ref, titles, a nullable
# field as anyOf with null, and a default.
_GENERATED_SCHEMA = {
    "$defs": {
        "Step": {
            "title": "Step",
            "type": "object",
            "properties": {
                "text": {"title": "Text", "type": "string"},
                "done": {
                    "anyOf": [{"type": "boolean"}, {"type": "null"}],
                    "default": None,
                    "title": "Done",
                },
            },
            "required": ["text"],
        }
    },
    "title": "PlanArgs",
    "type": "object",
    "properties": {
        "steps": {"title": "Steps", "type": "array", "items": {"$ref": "#/$defs/Step"}}
    },
    "required": ["steps"],
}


@pytest.mark.parametrize("source", ["completions", "responses"])
def test_generated_tool_schemas_reach_claude_as_written(
    translator, completions_model, responses_model, anthropic_model, source
):
    if source == "completions":
        model = completions_model
        body = {
            "model": completions_model.name,
            "messages": [{"role": "user", "content": "Plan it"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "plan", "parameters": _GENERATED_SCHEMA},
                }
            ],
        }
    else:
        model = responses_model
        body = {
            "model": responses_model.name,
            "input": "Plan it",
            "tools": [
                {"type": "function", "name": "plan", "parameters": _GENERATED_SCHEMA}
            ],
        }

    result = translator.translate_request(
        ChatRequest(body=body), model, anthropic_model
    )

    assert result.body["tools"][0]["input_schema"] == _GENERATED_SCHEMA


@pytest.fixture
def translate_tool_schema(translator, completions_model, anthropic_model):
    def translate(parameters, **options):
        function = {"name": "lookup", "parameters": parameters, **options}
        body = {
            "model": completions_model.name,
            "messages": [{"role": "user", "content": "Look up a pair"}],
            "tools": [{"type": "function", "function": function}],
        }
        original = copy.deepcopy(body)
        result = translator.translate_request(
            ChatRequest(body), completions_model, anthropic_model
        )
        assert body == original
        return result.body["tools"][0]["input_schema"]

    return translate


def test_legacy_tuple_in_a_tool_reaches_claude_as_prefix_items(translate_tool_schema):
    pair = [{"type": "string"}, {"type": "integer"}]
    parameters = {
        "type": "object",
        "properties": {
            "pair": {"type": "array", "items": pair, "additionalItems": False}
        },
        "additionalProperties": False,
    }

    assert translate_tool_schema(parameters) == {
        "type": "object",
        "properties": {"pair": {"type": "array", "prefixItems": pair, "items": False}},
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "legacy, modern",
    [
        ({"items": []}, {}),
        ({"items": [], "additionalItems": False}, {"items": False}),
        ({"items": [True]}, {"prefixItems": [True]}),
        (
            {"items": [False], "additionalItems": True},
            {"prefixItems": [False], "items": True},
        ),
        (
            {
                "items": [{"items": [{}]}],
                "additionalItems": {"items": [{"type": "string"}]},
            },
            {
                "prefixItems": [{"prefixItems": [{}]}],
                "items": {"prefixItems": [{"type": "string"}]},
            },
        ),
    ],
)
def test_legacy_tuple_bounds_and_tails(translate_tool_schema, legacy, modern):
    bounds = {"type": "array", "minItems": 0, "maxItems": 3}
    parameters = {"type": "object", "properties": {"rows": {**bounds, **legacy}}}

    assert translate_tool_schema(parameters)["properties"]["rows"] == {
        **bounds,
        **modern,
    }


def test_legacy_tuples_in_schemas_but_not_literal_values(translate_tool_schema):
    pair = {"items": [{"$ref": "#/$defs/Cell"}], "additionalItems": False}
    parameters = {
        "type": "object",
        "$defs": {"Cell": {"type": "string"}, "Row": {"oneOf": [pair]}},
        "properties": {
            "items": {"type": "array", "items": {"$ref": "#/$defs/Row"}},
            "additionalItems": {"default": pair, "examples": [pair], "enum": [pair]},
        },
    }
    result = translate_tool_schema(parameters)

    assert result["properties"] == parameters["properties"]
    assert result["$defs"]["Row"] == {
        "oneOf": [{"prefixItems": [{"$ref": "#/$defs/Cell"}], "items": False}]
    }


def test_legacy_tuple_refs_follow_only_moved_schemas(translate_tool_schema):
    row = "#/$defs/a~1b"
    parameters = {
        "type": "object",
        "$defs": {"a/b": {"items": [{"items": [{}]}], "additionalItems": False}},
        "default": {"items": [{"type": "string"}]},
        "properties": {
            "items": {"$ref": f"{row}/items/0/items/0"},
            "tail": {"$ref": f"{row}/additionalItems"},
            "alias": {"$ref": "#/properties/items"},
            "other": {"$ref": "other.json#/items/0"},
            "literal": {"$ref": "#/default/items/0"},
            "local": {
                "$id": "local.json",
                "items": [{"$ref": "#/additionalItems"}],
                "additionalItems": {"type": "string"},
            },
        },
    }

    assert translate_tool_schema(parameters)["properties"] == {
        **parameters["properties"],
        "items": {"$ref": f"{row}/prefixItems/0/prefixItems/0"},
        "tail": {"$ref": f"{row}/items"},
        "local": {
            "$id": "local.json",
            "prefixItems": [{"$ref": "#/items"}],
            "items": {"type": "string"},
        },
    }


def test_strict_legacy_tuple_positions_and_tail_are_fitted(translate_tool_schema):
    row = {
        "items": [{"type": "object"}],
        "additionalItems": {"type": "integer", "minimum": 0},
    }
    parameters = {"type": "object", "properties": {"row": row}}

    result = translate_tool_schema(parameters, strict=True)

    assert result["properties"]["row"] == {
        "prefixItems": [{"type": "object", "additionalProperties": False}],
        "items": {"type": "integer", "description": "{minimum: 0}"},
    }


@pytest.mark.parametrize("location", ["items[0]", "additionalItems"])
def test_strict_legacy_tuple_map_errors_name_the_source_field(
    translate_tool_schema, location
):
    mapping = {"type": "object", "additionalProperties": {"type": "string"}}
    row = (
        {"items": [mapping]}
        if location == "items[0]"
        else {"items": [{}], "additionalItems": mapping}
    )
    parameters = {"type": "object", "properties": {"row": row}}

    with pytest.raises(TargetCapabilityError) as raised:
        translate_tool_schema(parameters, strict=True)

    assert (
        raised.value.path
        == f"$.tools[0].function.parameters.properties.row.{location}.additionalProperties"
    )


@pytest.mark.parametrize(
    "parameters, message",
    [
        ({"type": "string"}, "object root"),
        ({"anyOf": [{"type": "object"}]}, "object root"),
    ],
)
def test_a_tool_schema_claude_cannot_take_is_refused(
    translator, completions_model, anthropic_model, parameters, message
):
    body = {
        "model": completions_model.name,
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [
            {"type": "function", "function": {"name": "f", "parameters": parameters}}
        ],
    }

    with pytest.raises(Exception, match=message):
        translator.translate_request(
            ChatRequest(body=body), completions_model, anthropic_model
        )


def test_completions_store_reaches_anthropic_left_out(translator, completions_model):
    """pi sends OpenAI's store flag on every request; Anthropic has no use for
    it, so the request is translated without it rather than refused."""
    body = {
        "model": completions_model.name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_completion_tokens": 512,
        "store": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    result = translator.translate_request(ChatRequest(body), completions_model, target)

    assert "store" not in result.body
    assert result.body["messages"] == [{"role": "user", "content": "Hello"}]
    # Asking for the completion to be kept is OpenAI's bookkeeping, left out
    # all the same.
    kept = translator.translate_request(
        ChatRequest({**body, "store": True}), completions_model, target
    )
    assert "store" not in kept.body


def test_completions_text_parts_reach_anthropic_as_their_text(
    translator, completions_model
):
    """pi sends its user turn as a list of text parts; it is text all the same."""
    body = {
        "model": completions_model.name,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read "},
                    {"type": "text", "text": "acceptance.txt"},
                ],
            },
        ],
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    result = translator.translate_request(ChatRequest(body), completions_model, target)

    assert result.body["messages"] == [
        {"role": "user", "content": "Read acceptance.txt"}
    ]


def test_completions_empty_text_never_reaches_anthropic(translator, completions_model):
    """Anthropic refuses an empty text block. Clients send empty content beside
    a turn's tool calls, and empty turns; neither reaches Claude."""
    body = {
        "model": completions_model.name,
        "messages": [
            {"role": "user", "content": "Read a"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": [{"type": "text", "text": ""}]},
            {"role": "user", "content": "Go on"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    result = translator.translate_request(ChatRequest(body), completions_model, target)

    messages = result.body["messages"]
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "user",
    ]
    assert [block["type"] for block in messages[1]["content"]] == ["tool_use"]
    assert messages[-1]["content"] == "Go on"


def test_completions_whitespace_text_never_reaches_anthropic(
    translator, completions_model
):
    """Anthropic refuses a text block holding only whitespace, as it does an
    empty one."""
    body = {
        "model": completions_model.name,
        "messages": [
            {"role": "user", "content": "Read a"},
            {
                "role": "assistant",
                "content": "\n",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
            {"role": "user", "content": [{"type": "text", "text": " "}]},
            {"role": "user", "content": "Go on"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    result = translator.translate_request(ChatRequest(body), completions_model, target)

    texts = [
        block["text"]
        for message in result.body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "text"
    ]
    assert all(text.strip() for text in texts)
    assert [block["type"] for block in result.body["messages"][1]["content"]] == [
        "tool_use"
    ]


def test_an_empty_last_user_turn_is_refused_not_left_out(translator, completions_model):
    """Left out, it would end the request on an assistant turn, which Claude
    continues as its own answer."""
    body = {
        "model": completions_model.name,
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": " "},
        ],
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    with pytest.raises(TargetCapabilityError) as raised:
        translator.translate_request(ChatRequest(body), completions_model, target)

    assert raised.value.path == "$.messages[2]"


def test_a_strict_tool_holding_a_map_is_refused(translator, completions_model):
    """Claude's strict mode closes every object, so a map would take no keys:
    the tool would mean something else, and is refused instead."""
    body = {
        "model": completions_model.name,
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "send",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "headers": {
                                "type": "object",
                                "additionalProperties": {"type": "string"},
                            }
                        },
                    },
                },
            }
        ],
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    with pytest.raises(TargetCapabilityError) as raised:
        translator.translate_request(ChatRequest(body), completions_model, target)

    assert raised.value.path == (
        "$.tools[0].function.parameters.properties.headers.additionalProperties"
    )


def test_a_strict_tool_schema_is_fitted_to_claude(translator, completions_model):
    """A strict tool's schema follows Claude's structured output rules: objects
    are closed, and constraints it rejects move into the description."""
    body = {
        "model": completions_model.name,
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "pick",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {"n": {"type": "integer", "minimum": 1}},
                        "required": ["n"],
                    },
                },
            }
        ],
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    result = translator.translate_request(ChatRequest(body), completions_model, target)

    tool = result.body["tools"][0]
    assert tool["strict"] is True
    assert tool["input_schema"] == {
        "type": "object",
        "properties": {"n": {"type": "integer", "description": "{minimum: 1}"}},
        "required": ["n"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "field",
    [
        "anthropic_request_raw",
        "interop_default_reasoning_effort",
        "interop_client_returns_reasoning_state",
    ],
)
@pytest.mark.parametrize("client", ["completions_model", "responses_model"])
def test_a_client_field_named_like_translator_state_is_refused(
    translator, request, client, field
):
    """The raw Anthropic body and interop flags ride among a unified request's
    unknown fields. A client field of the same name would be trusted as that
    state, sending a body nothing has checked."""
    source = request.getfixturevalue(client)
    body: dict = {"model": source.name, "max_tokens": 64}
    if source.api_type == ModelApiType.COMPLETIONS:
        body["messages"] = [{"role": "user", "content": "Hi"}]
    else:
        body["input"] = "Hi"
    body[field] = {
        "model": "claude-target",
        "max_tokens": 99999,
        "messages": [{"role": "user", "content": "Hi"}],
        "mcp_servers": [{"type": "url", "url": "https://example.com", "name": "x"}],
    }
    target = Model("claude-target", ModelApiType.ANTHROPIC_MESSAGES)

    with pytest.raises(UnsupportedFeatureError) as raised:
        translator.translate_request(ChatRequest(body), source, target)

    assert raised.value.path == f"$.{field}"


def _anthropic_tool_request() -> dict:
    return {
        "model": "claude-sonnet-test",
        "messages": [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking."},
                    {
                        "type": "tool_use",
                        "id": "toolu_weather",
                        "name": "get_weather",
                        "input": {"city": "Bengaluru"},
                        "caller": {"type": "direct"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_weather",
                        "content": "provider timeout",
                        "is_error": True,
                    },
                    {"type": "text", "text": "Try again."},
                ],
            },
        ],
        "max_tokens": 256,
        "tools": [
            {
                "name": "get_weather",
                "description": "Get weather",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "enum": ["Bengaluru", "Delhi"]}
                    },
                    "required": ["city"],
                },
            }
        ],
        "tool_choice": {"type": "tool", "name": "get_weather"},
    }


def test_anthropic_text_maps_to_completions(
    translator, anthropic_model, completions_model
):
    result = translator.translate_request(
        ChatRequest(body=_anthropic_text_request(), headers={"x-trace": "1"}),
        anthropic_model,
        completions_model,
    )

    assert result.body == {
        "model": "gpt-4.1-mini",
        "messages": [
            {"role": "system", "content": "Follow policy."},
            {"role": "user", "content": "Hello"},
        ],
        "temperature": 0.2,
        "top_p": 0.8,
        "stream": False,
        "stop": ["END"],
        "max_tokens": 128,
    }
    assert result.headers == {"x-trace": "1"}


@pytest.mark.parametrize(
    "content", ["Environment.", [{"type": "text", "text": "Environment."}]]
)
def test_claude_system_messages_preserve_instructions_without_mutating_input(
    translator, anthropic_model, completions_model, content
):
    body = _anthropic_text_request()
    body["messages"].append({"role": "system", "content": content})
    original = copy.deepcopy(body)
    request = ChatRequest(body)
    translated = translator.translate_request(
        request, anthropic_model, completions_model
    )
    assert translated.body["messages"] == [
        {"role": "system", "content": "Follow policy.\nEnvironment."},
        {"role": "user", "content": "Hello"},
    ]
    context = translator.selection_context(request, ModelApiType.ANTHROPIC_MESSAGES)
    assert context["messages"] == translated.body["messages"]
    native = Model(
        "claude",
        ModelApiType.ANTHROPIC_MESSAGES,
        capability_overrides={"anthropic_wire_profile": "same"},
    )
    forwarded = translator.translate_request(request, native, native)
    # Claude takes the system turn as user content where it sits.
    assert forwarded.body["messages"] == [
        {"role": "user", "content": "Hello"},
        {"role": "user", "content": [{"type": "text", "text": "Environment."}]},
    ]
    assert forwarded.body["system"] == "Follow policy."
    assert body == original


def test_anthropic_max_tokens_uses_gpt_5_nano_completions_field(
    translator, anthropic_model
):
    target = Model(name="gpt-5-nano", api_type=ModelApiType.COMPLETIONS)
    source = {
        "model": anthropic_model.name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 32,
    }

    result = translator.translate_request(
        ChatRequest(body=source), anthropic_model, target
    )

    assert result.body["max_completion_tokens"] == 32
    assert "max_tokens" not in result.body


def test_anthropic_tool_result_maps_to_completions_error_envelope(
    translator, anthropic_model, completions_model
):
    result = translator.translate_request(
        ChatRequest(body=_anthropic_tool_request()),
        anthropic_model,
        completions_model,
    )

    assistant = result.body["messages"][1]
    tool_result = result.body["messages"][2]
    assert assistant["tool_calls"][0]["id"] == "toolu_weather"
    assert set(assistant["tool_calls"][0]) == {"id", "type", "function"}
    assert tool_result == {
        "role": "tool",
        "content": '{"error":"provider timeout"}',
        "tool_call_id": "toolu_weather",
    }
    assert result.body["messages"][3] == {"role": "user", "content": "Try again."}


def test_anthropic_tool_result_maps_to_responses(
    translator, anthropic_model, responses_model
):
    result = translator.translate_request(
        ChatRequest(body=_anthropic_tool_request()), anthropic_model, responses_model
    )

    function_call = next(
        item for item in result.body["input"] if item.get("type") == "function_call"
    )
    function_output = next(
        item
        for item in result.body["input"]
        if item.get("type") == "function_call_output"
    )
    assert function_call == {
        "type": "function_call",
        "call_id": "toolu_weather",
        "name": "get_weather",
        "arguments": '{"city":"Bengaluru"}',
    }
    assert function_output["call_id"] == "toolu_weather"
    assert json.loads(function_output["output"]) == {"error": "provider timeout"}
    assert set(function_output) == {"type", "call_id", "output"}
    assert result.body["tool_choice"] == {
        "type": "function",
        "name": "get_weather",
    }


def test_anthropic_parallel_calls_and_results_use_official_responses_item_order(
    translator, anthropic_model, responses_model
):
    body = _anthropic_tool_request()
    body["messages"][1]["content"].append(
        {
            "type": "tool_use",
            "id": "toolu_time",
            "name": "get_time",
            "input": {},
        }
    )
    body["messages"][2]["content"].insert(
        0,
        {
            "type": "tool_result",
            "tool_use_id": "toolu_time",
            "content": "10:30",
        },
    )

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, responses_model
    )

    function_calls = [
        item for item in result.body["input"] if item.get("type") == "function_call"
    ]
    function_outputs = [
        item
        for item in result.body["input"]
        if item.get("type") == "function_call_output"
    ]
    assert [item["call_id"] for item in function_calls] == [
        "toolu_weather",
        "toolu_time",
    ]
    assert [item["call_id"] for item in function_outputs] == [
        "toolu_time",
        "toolu_weather",
    ]


def test_anthropic_tool_result_maps_to_gemini_id_name_and_error(
    translator, anthropic_model, gemini_model
):
    result = translator.translate_request(
        ChatRequest(body=_anthropic_tool_request()), anthropic_model, gemini_model
    )

    function_call = result.body["contents"][1]["parts"][1]["functionCall"]
    function_result = result.body["contents"][2]["parts"][0]["functionResponse"]
    assert function_call["id"] == "toolu_weather"
    assert function_call["name"] == "get_weather"
    assert function_result == {
        "id": "toolu_weather",
        "name": "get_weather",
        "response": {"error": "provider timeout"},
    }


def test_anthropic_same_protocol_validates_copies_and_rewrites_model(
    translator, anthropic_model
):
    body = _anthropic_tool_request()
    target = copy.copy(anthropic_model)
    target = type(target)("claude-target", target.api_type)

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, target
    )

    assert result.body == {**body, "model": "claude-target"}
    assert result.body is not body


def test_sonnet_5_same_protocol_keeps_the_clients_thinking_choice_without_mutation(
    translator,
):
    # Translated responses now carry thinking back, so a client that sent no
    # thinking control gets the model's default, as it would natively.
    model = Model("claude-sonnet-5", ModelApiType.ANTHROPIC_MESSAGES)
    body = {
        "model": model.name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 32,
    }
    original = copy.deepcopy(body)

    result = translator.translate_request(ChatRequest(body=body), model, model)

    assert "thinking" not in result.body
    assert body == original


def test_completions_to_sonnet_5_disables_default_reasoning(
    translator, completions_model
):
    target = Model("claude-sonnet-5", ModelApiType.ANTHROPIC_MESSAGES)
    source = {
        "model": completions_model.name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 32,
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, target
    )

    assert result.body["thinking"] == {"type": "disabled"}


def test_disabled_anthropic_thinking_is_a_no_reasoning_control(
    translator, anthropic_model, completions_model
):
    body = _anthropic_text_request()
    body["thinking"] = {"type": "disabled"}

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, completions_model
    )

    assert "thinking" not in result.body


def test_completions_text_maps_to_anthropic_and_uses_model_default(
    translator, completions_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ],
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert result.body == {
        "model": "claude-sonnet-test",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4096,
        "system": "Be brief.",
    }


def test_completions_tool_error_envelope_maps_to_anthropic_is_error(
    translator, completions_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": '{"error":"not found"}',
            },
        ],
        "max_tokens": 32,
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    tool_result = result.body["messages"][1]["content"][0]
    assert tool_result == {
        "type": "tool_result",
        "tool_use_id": "call_1",
        "content": "not found",
        "is_error": True,
    }


def test_responses_text_maps_to_anthropic(translator, responses_model, anthropic_model):
    source = {
        "model": "gpt-4.1-mini",
        "instructions": "Be brief.",
        "input": "Hello",
        "max_output_tokens": 99,
    }

    result = translator.translate_request(
        ChatRequest(body=source), responses_model, anthropic_model
    )

    assert result.body["system"] == "Be brief."
    assert result.body["messages"] == [{"role": "user", "content": "Hello"}]
    assert result.body["max_tokens"] == 99


def test_gemini_tool_ids_and_names_map_to_anthropic(
    translator, gemini_model, anthropic_model
):
    source = {
        "model": "gemini-2.5-pro",
        "contents": [
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": "gem_call_1",
                            "name": "lookup",
                            "args": {"key": "x"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "gem_call_1",
                            "name": "lookup",
                            "response": {"result": "ok"},
                        }
                    }
                ],
            },
        ],
        "generationConfig": {"maxOutputTokens": 44},
    }

    result = translator.translate_request(
        ChatRequest(body=source), gemini_model, anthropic_model
    )

    assert result.body["messages"][0]["content"][0]["id"] == "gem_call_1"
    assert result.body["messages"][1]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "gem_call_1",
        "content": "ok",
        "is_error": False,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("output_config", {"format": {"type": "xml"}}),
        ("output_config", {"effort": "extreme"}),
        ("mcp_servers", []),
    ],
)
def test_unsupported_anthropic_request_fields_fail_closed(
    translator, anthropic_model, completions_model, field, value
):
    body = _anthropic_text_request()
    body[field] = value

    with pytest.raises(UnsupportedFeatureError):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


@pytest.mark.parametrize(
    "thinking, error",
    [
        ({"type": "auto"}, UnsupportedFeatureError),
        ({"type": "adaptive", "budget_tokens": 1000}, UnsupportedFeatureError),
        ({"type": "enabled"}, InvalidProtocolRequestError),
        ({"type": "enabled", "budget_tokens": 0}, InvalidProtocolRequestError),
        ({"type": "adaptive", "display": 1}, InvalidProtocolRequestError),
        ("disabled", InvalidProtocolRequestError),
    ],
)
def test_malformed_thinking_controls_fail_closed(
    translator, anthropic_model, completions_model, thinking, error
):
    body = _anthropic_text_request()
    body["thinking"] = thinking

    with pytest.raises(error) as raised:
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )
    assert raised.value.path is not None
    assert raised.value.path.startswith("$.thinking")


@pytest.mark.parametrize(
    "block_type",
    [
        "audio",
        "video",
        "file",
        "thinking",
        "redacted_thinking",
        "server_tool_use",
        "web_search_tool_result",
    ],
)
def test_unsupported_content_blocks_fail_closed(
    translator, anthropic_model, completions_model, block_type
):
    body = _anthropic_text_request()
    body["messages"] = [
        {"role": "user", "content": [{"type": block_type, "source": {}}]}
    ]

    with pytest.raises(UnsupportedFeatureError, match="content block"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


_PNG_SOURCE = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
_PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgo="


def _anthropic_image_tool_result_request() -> dict:
    body = _anthropic_tool_request()
    body["messages"][1]["content"].append(
        {"type": "tool_use", "id": "toolu_shot", "name": "get_weather", "input": {}}
    )
    body["messages"][2]["content"] = [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_shot",
            "content": [{"type": "image", "source": _PNG_SOURCE}],
        },
        {
            "type": "tool_result",
            "tool_use_id": "toolu_weather",
            "content": [
                {"type": "text", "text": "Sunny"},
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.test/map.png"},
                },
            ],
        },
        {"type": "text", "text": "Compare them."},
    ]
    return body


@pytest.mark.parametrize(
    "source, url",
    [
        (_PNG_SOURCE, _PNG_DATA_URL),
        (
            {"type": "url", "url": "https://example.test/cat.jpg"},
            "https://example.test/cat.jpg",
        ),
    ],
)
def test_anthropic_user_image_maps_to_completions_image_part(
    translator, anthropic_model, completions_model, source, url
):
    body = _anthropic_text_request()
    body["messages"] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is "},
                {"type": "image", "source": source},
                {"type": "text", "text": "this?"},
            ],
        }
    ]
    original = copy.deepcopy(body)

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, completions_model
    )

    assert result.body["messages"][1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is "},
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "this?"},
        ],
    }
    assert body == original


def test_anthropic_tool_result_images_follow_every_tool_message(
    translator, anthropic_model, completions_model
):
    result = translator.translate_request(
        ChatRequest(body=_anthropic_image_tool_result_request()),
        anthropic_model,
        completions_model,
    )

    assert result.body["messages"][2:] == [
        {"role": "tool", "content": "[image result]", "tool_call_id": "toolu_shot"},
        {"role": "tool", "content": "Sunny", "tool_call_id": "toolu_weather"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Image(s) returned by tool call toolu_shot:"},
                {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}},
                {
                    "type": "text",
                    "text": "Image(s) returned by tool call toolu_weather:",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.test/map.png"},
                },
                {"type": "text", "text": "Compare them."},
            ],
        },
    ]


def test_anthropic_tool_result_image_without_other_user_content(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][2]["content"] = [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_weather",
            "content": [{"type": "image", "source": _PNG_SOURCE}],
            "is_error": False,
        }
    ]

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, completions_model
    )

    assert result.body["messages"][2:] == [
        {
            "role": "tool",
            "content": "[image result]",
            "tool_call_id": "toolu_weather",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Image(s) returned by tool call toolu_weather:",
                },
                {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}},
            ],
        },
    ]


def test_anthropic_images_map_to_responses_input_images(
    translator, anthropic_model, responses_model
):
    result = translator.translate_request(
        ChatRequest(body=_anthropic_image_tool_result_request()),
        anthropic_model,
        responses_model,
    )

    items = result.body["input"]
    outputs = [item for item in items if item.get("type") == "function_call_output"]
    assert [(item["call_id"], item["output"]) for item in outputs] == [
        ("toolu_shot", "[image result]"),
        ("toolu_weather", "Sunny"),
    ]
    assert items[-1] == {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": "Image(s) returned by tool call toolu_shot:",
            },
            {"type": "input_image", "image_url": _PNG_DATA_URL},
            {
                "type": "input_text",
                "text": "Image(s) returned by tool call toolu_weather:",
            },
            {"type": "input_image", "image_url": "https://example.test/map.png"},
            {"type": "input_text", "text": "Compare them."},
        ],
    }
    assert items.index(outputs[-1]) < len(items) - 1


@pytest.mark.parametrize(
    "image, path",
    [
        ({"type": "image"}, "$.messages[0].content[0].source"),
        (
            {"type": "image", "source": {"type": "svg"}},
            "$.messages[0].content[0].source.type",
        ),
        (
            {"type": "image", "source": {**_PNG_SOURCE, "media_type": "image/bmp"}},
            "$.messages[0].content[0].source.media_type",
        ),
        (
            {"type": "image", "source": {**_PNG_SOURCE, "data": 42}},
            "$.messages[0].content[0].source.data",
        ),
        (
            {"type": "image", "source": {"type": "url", "url": None}},
            "$.messages[0].content[0].source.url",
        ),
    ],
)
def test_malformed_anthropic_image_source_is_invalid(
    translator, anthropic_model, completions_model, image, path
):
    body = _anthropic_text_request()
    body["messages"] = [{"role": "user", "content": [image]}]

    with pytest.raises(InvalidProtocolRequestError) as error:
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )
    assert error.value.path == path


def test_malformed_tool_result_image_source_is_invalid(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][2]["content"][0]["content"] = [
        {"type": "image", "source": {"type": "base64", "data": "AAAA"}}
    ]

    with pytest.raises(InvalidProtocolRequestError) as error:
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )
    assert error.value.path == "$.messages[2].content[0].content[0].source.media_type"


@pytest.mark.parametrize(
    "image",
    [
        {"type": "image", "source": {"type": "file", "file_id": "file_123"}},
        {"type": "image", "source": _PNG_SOURCE, "detail": "high"},
    ],
)
def test_nonportable_anthropic_image_fields_fail_closed(
    translator, anthropic_model, completions_model, image
):
    body = _anthropic_text_request()
    body["messages"] = [{"role": "user", "content": [image]}]

    with pytest.raises(UnsupportedFeatureError):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_assistant_image_block_fails_closed(
    translator, anthropic_model, completions_model
):
    body = _anthropic_text_request()
    body["messages"].append(
        {"role": "assistant", "content": [{"type": "image", "source": _PNG_SOURCE}]}
    )
    body["messages"].append({"role": "user", "content": "Again"})

    with pytest.raises(UnsupportedFeatureError, match="content block"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_user_image_before_tool_result_is_rejected(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][2]["content"].insert(0, {"type": "image", "source": _PNG_SOURCE})

    with pytest.raises(
        InvalidProtocolRequestError, match="must precede text and image"
    ):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_catalogue_text_only_target_refuses_anthropic_user_image(
    translator, anthropic_model
):
    body = _anthropic_text_request()
    body["messages"] = [
        {"role": "user", "content": [{"type": "image", "source": _PNG_SOURCE}]}
    ]
    target = Model("gpt-oss-120b", ModelApiType.COMPLETIONS)

    with pytest.raises(TargetCapabilityError, match="image input") as error:
        translator.translate_request(ChatRequest(body=body), anthropic_model, target)
    assert error.value.target_api_type == ModelApiType.COMPLETIONS


@pytest.mark.parametrize("api_type", [ModelApiType.COMPLETIONS, ModelApiType.RESPONSES])
def test_declared_text_only_target_refuses_anthropic_tool_result_image(
    translator, anthropic_model, api_type
):
    target = Model(
        "gpt-4.1-mini", api_type, capability_overrides={"supports_vision": False}
    )

    with pytest.raises(TargetCapabilityError, match="image input") as error:
        translator.translate_request(
            ChatRequest(body=_anthropic_image_tool_result_request()),
            anthropic_model,
            target,
        )
    assert error.value.target_api_type == api_type


def test_undeclared_vision_target_receives_anthropic_images(
    translator, anthropic_model
):
    target = Model("self-hosted-vlm", ModelApiType.COMPLETIONS)

    result = translator.translate_request(
        ChatRequest(body=_anthropic_image_tool_result_request()),
        anthropic_model,
        target,
    )

    assert result.body["messages"][-1]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": _PNG_DATA_URL},
    }


def test_native_gemini_takes_anthropic_images_inline_or_by_url(
    translator, anthropic_model, gemini_model
):
    result = translator.translate_request(
        ChatRequest(body=_anthropic_image_tool_result_request()),
        anthropic_model,
        gemini_model,
    )

    parts = [part for content in result.body["contents"] for part in content["parts"]]
    assert any("inlineData" in part for part in parts)
    assert {
        "fileData": {
            "fileUri": "https://example.test/map.png",
            "mimeType": "image/png",
        }
    } in parts


@pytest.mark.parametrize("field", ["grounding_metadata"])
def test_anthropic_text_block_metadata_fails_closed(
    translator, anthropic_model, completions_model, field
):
    body = _anthropic_text_request()
    body["messages"] = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Hello", field: {}}],
        }
    ]

    with pytest.raises(UnsupportedFeatureError, match=field):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_anthropic_server_tool_declaration_fails_closed(
    translator, anthropic_model, completions_model
):
    body = _anthropic_text_request()
    body["tools"] = [{"type": "web_search_20250305", "name": "web_search"}]

    with pytest.raises(UnsupportedFeatureError, match="unsupported field"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


@pytest.mark.parametrize(
    "constraint, value",
    [("additionalProperties", False), ("propertyNames", {"type": "string"})],
)
def test_schema_constraints_reach_native_gemini_as_json_schema(
    translator, anthropic_model, gemini_model, constraint, value
):
    body = _anthropic_tool_request()
    body["tools"][0]["input_schema"][constraint] = value

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, gemini_model
    )

    declaration = result.body["tools"][0]["functionDeclarations"][0]
    assert declaration["parameters_json_schema"][constraint] == value


@pytest.mark.parametrize("api_type", [ModelApiType.COMPLETIONS, ModelApiType.RESPONSES])
@pytest.mark.parametrize(
    "user_id, expected_user",
    [
        (
            "session-123",
            "b9c84322f82434cb46e239d20daf1f3714eeb5077f87fb0f0cd4bd336bc01b54",
        ),
        ("u" * 150, "816752062318c8f216b0d347163d40e917a8c522ce07be3d0ebc80db6132fc5b"),
    ],
)
def test_anthropic_coding_request_preserves_identity_effort_and_tool_constraints(
    translator, anthropic_model, api_type, user_id, expected_user
):
    body = _anthropic_tool_request()
    body["metadata"] = {"user_id": user_id}
    body["output_config"] = {"effort": "low"}
    schema = body["tools"][0]["input_schema"]
    schema.update(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "additionalProperties": False,
        }
    )
    schema["properties"]["city"].update(
        {
            "default": "Bengaluru",
            "maxLength": 100,
            "allOf": [{"pattern": "^[A-Z]"}, {"minLength": 1}],
        }
    )
    schema["properties"]["args"] = {"description": "Optional arbitrary JSON value"}
    schema["title"] = "LookupArguments"
    schema["$defs"] = {
        "Location": {
            "type": "object",
            "properties": {"name": {"type": "string", "title": "Name"}},
            "required": ["name"],
            "title": "Location",
        }
    }
    schema["properties"]["location"] = {"$ref": "#/$defs/Location"}
    schema["properties"]["unit"] = {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "default": None,
        "title": "Unit",
    }
    schema["properties"]["answers"] = {
        "type": "object",
        "propertyNames": {"type": "string", "pattern": "^[A-Za-z]"},
        "additionalProperties": {"type": "string"},
    }
    original = copy.deepcopy(body)
    result = translator.translate_request(
        ChatRequest(body=body),
        anthropic_model,
        Model("gpt-6-sol", api_type, capability_overrides={"supports_reasoning": True}),
    )
    assert result.body["user"] == expected_user
    assert user_id not in json.dumps(result.body)
    if api_type == ModelApiType.RESPONSES:
        assert result.body["reasoning"] == {"effort": "low"}
        assert result.body["tools"][0]["parameters"] == schema
        assert result.body["tools"][0]["strict"] is False
    else:
        assert result.body["reasoning_effort"] == "low"
        assert result.body["tools"][0]["function"]["parameters"] == schema
        assert result.body["tools"][0]["function"]["strict"] is False
    assert body == original


@pytest.mark.parametrize("api_type", [ModelApiType.COMPLETIONS, ModelApiType.RESPONSES])
def test_anthropic_session_title_preserves_structured_output(
    translator, anthropic_model, api_type
):
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": False,
    }
    body = {
        "model": "claude-sonnet-test",
        "messages": [{"role": "user", "content": "Name this Snake coding session."}],
        "max_tokens": 128,
        "stream": True,
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    original = copy.deepcopy(body)
    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, Model("gpt-6-sol", api_type)
    )
    expected = {"name": "response", "schema": schema, "strict": True}
    if api_type == ModelApiType.RESPONSES:
        assert result.body["text"]["format"] == {"type": "json_schema", **expected}
        assert "response_format" not in result.body
    else:
        assert result.body["response_format"] == {
            "type": "json_schema",
            "json_schema": expected,
        }
    assert result.body["stream"] is True
    assert body == original


@pytest.mark.parametrize(
    "format_value",
    [{}, {"type": "json_schema"}, {"type": "json_schema", "schema": []}],
)
def test_malformed_anthropic_output_format_is_invalid(
    translator, anthropic_model, completions_model, format_value
):
    body = _anthropic_text_request()
    body["output_config"] = {"format": format_value}
    with pytest.raises(InvalidProtocolRequestError):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_native_gemini_keeps_anthropic_output_format(
    translator, anthropic_model, gemini_model
):
    body = _anthropic_text_request()
    body["output_config"] = {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        }
    }
    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, gemini_model
    )

    assert result.body["generationConfig"]["responseMimeType"] == "application/json"
    assert result.body["generationConfig"]["responseJsonSchema"] == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


def test_programmatic_tool_caller_fails_closed(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][1]["content"][1]["caller"] = {
        "type": "code_execution_20260120",
        "tool_id": "srvtoolu_1",
    }

    with pytest.raises(UnsupportedFeatureError, match="programmatic tool callers"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_unknown_tool_result_id_is_invalid(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][2]["content"][0]["tool_use_id"] = "missing"

    with pytest.raises(InvalidProtocolRequestError, match="unknown tool_use ID"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_assistant_text_after_tool_use_is_invalid(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][1]["content"].append({"type": "text", "text": "late"})

    with pytest.raises(InvalidProtocolRequestError, match="must precede"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_parallel_tool_result_turn_requires_every_result(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][1]["content"].append(
        {
            "type": "tool_use",
            "id": "toolu_time",
            "name": "get_time",
            "input": {},
        }
    )

    with pytest.raises(InvalidProtocolRequestError, match="exactly one result"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_parallel_tool_results_correlate_by_id_when_returned_out_of_name_order(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][1]["content"].append(
        {
            "type": "tool_use",
            "id": "toolu_time",
            "name": "get_time",
            "input": {},
        }
    )
    body["messages"][2]["content"].insert(
        0,
        {
            "type": "tool_result",
            "tool_use_id": "toolu_time",
            "content": "10:30",
        },
    )

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, completions_model
    )

    tool_result_ids = [
        message["tool_call_id"]
        for message in result.body["messages"]
        if message["role"] == "tool"
    ]
    assert tool_result_ids == ["toolu_time", "toolu_weather"]


def test_duplicate_tool_results_are_rejected(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][2]["content"].insert(
        1,
        {
            "type": "tool_result",
            "tool_use_id": "toolu_weather",
            "content": "duplicate",
        },
    )

    with pytest.raises(InvalidProtocolRequestError, match="duplicated"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_tool_use_ids_remain_unique_across_completed_turns(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"].extend(
        [
            {"role": "user", "content": "Check again."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_weather",
                        "name": "get_weather",
                        "input": {"city": "Delhi"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_weather",
                        "content": "sunny",
                    }
                ],
            },
        ]
    )

    with pytest.raises(InvalidProtocolRequestError, match="IDs must be unique"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_target_anthropic_renames_reused_tool_call_ids_across_completed_turns(
    translator, completions_model, anthropic_model
):
    call = {
        "id": "call_weather",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
    }
    body = {
        "model": "gpt-4.1-mini",
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "tool_calls": [copy.deepcopy(call)]},
            {"role": "tool", "tool_call_id": "call_weather", "content": "one"},
            {"role": "user", "content": "Again"},
            {"role": "assistant", "tool_calls": [copy.deepcopy(call)]},
            {"role": "tool", "tool_call_id": "call_weather", "content": "two"},
        ],
    }

    translated = translator.translate_request(
        ChatRequest(body=body), completions_model, anthropic_model
    ).body["messages"]

    first_call, second_call = (
        block["id"]
        for message in translated
        if message["role"] == "assistant"
        for block in message["content"]
        if block["type"] == "tool_use"
    )
    first_result, second_result = (
        block["tool_use_id"]
        for message in translated
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "tool_result"
    )
    # The first keeps its ID; the repeat gets its own, and so does its result.
    assert first_call == first_result == "call_weather"
    assert second_call == second_result != "call_weather"


def test_tool_results_must_immediately_follow_their_tool_use_turn(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"].insert(2, {"role": "assistant", "content": "intervening"})

    with pytest.raises(InvalidProtocolRequestError, match="immediately following"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_completions_json_mode_reaches_anthropic_as_an_instruction(
    translator, completions_model, anthropic_model
):
    """Claude has no JSON mode without a schema, so a json_object
    response_format becomes the JSON-only instruction in the system prompt."""
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "json_object"},
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert JSON_ONLY_INSTRUCTION in str(result.body["system"])
    assert "output_config" not in result.body
    assert "response_format" not in result.body


def test_completions_json_schema_reaches_anthropic_as_structured_output(
    translator, completions_model, anthropic_model
):
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
    }
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema},
        },
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert result.body["output_config"]["format"] == {
        "type": "json_schema",
        "schema": {**schema, "additionalProperties": False},
    }


def test_minimal_string_and_text_block_requests_have_identical_semantics(
    translator, anthropic_model, completions_model
):
    string_body = {
        "model": "claude-sonnet-test",
        "messages": [{"role": "user", "content": "exact text"}],
        "max_tokens": 32,
    }
    block_body = copy.deepcopy(string_body)
    block_body["messages"][0]["content"] = [
        {"type": "text", "text": "exact "},
        {"type": "text", "text": "text"},
    ]

    string_result = translator.translate_request(
        ChatRequest(body=string_body), anthropic_model, completions_model
    )
    block_result = translator.translate_request(
        ChatRequest(body=block_body), anthropic_model, completions_model
    )

    assert string_result.body == block_result.body


def test_system_blocks_and_rag_text_are_concatenated_byte_exact(
    translator, anthropic_model, gemini_model
):
    rag_text = "Passage A\n\nSource: α/β\nTrailing space "
    body = {
        "model": "claude-sonnet-test",
        "system": [
            {"type": "text", "text": "Policy line 1\n"},
            {"type": "text", "text": "Policy line 2"},
        ],
        "messages": [
            {"role": "user", "content": rag_text},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Continue"},
        ],
        "max_tokens": 64,
    }

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, gemini_model
    )

    assert result.body["systemInstruction"] == {
        "parts": [{"text": "Policy line 1\nPolicy line 2"}]
    }
    assert result.body["contents"][0]["parts"][0]["text"] == rag_text
    assert [content["role"] for content in result.body["contents"]] == [
        "user",
        "model",
        "user",
    ]


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ({"type": "auto"}, "auto"),
        ({"type": "any"}, "required"),
        (
            {"type": "tool", "name": "get_weather"},
            {"type": "function", "function": {"name": "get_weather"}},
        ),
        ({"type": "none"}, "none"),
    ],
)
def test_anthropic_tool_choice_variants_map_to_completions(
    translator, anthropic_model, completions_model, choice, expected
):
    body = _anthropic_tool_request()
    body["tool_choice"] = choice

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, completions_model
    )

    assert result.body["tool_choice"] == expected


def test_named_tool_choice_must_reference_a_declared_tool(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["tool_choice"]["name"] = "missing_tool"

    with pytest.raises(InvalidProtocolRequestError, match="declared tool"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


@pytest.mark.parametrize("invalid_choice", [True, False])
def test_target_anthropic_rejects_duplicate_or_missing_named_tools(
    translator, completions_model, anthropic_model, invalid_choice
):
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    body = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [tool],
    }
    if invalid_choice:
        body["tool_choice"] = {
            "type": "function",
            "function": {"name": "missing_tool"},
        }
        match = "declared tool"
    else:
        body["tools"].append(copy.deepcopy(tool))
        match = "names must be unique"

    with pytest.raises(TargetCapabilityError, match=match):
        translator.translate_request(
            ChatRequest(body=body), completions_model, anthropic_model
        )


def test_empty_successful_tool_result_is_preserved(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    result_block = body["messages"][2]["content"][0]
    result_block["content"] = []
    result_block["is_error"] = False

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, completions_model
    )

    assert result.body["messages"][2] == {
        "role": "tool",
        "content": "",
        "tool_call_id": "toolu_weather",
    }


def test_anthropic_request_translation_is_deeply_immutable(
    translator, anthropic_model, responses_model
):
    body = _anthropic_tool_request()
    request = ChatRequest(
        body=body,
        headers={"x-trace": "trace"},
        query_parameters={"version": "1"},
        path_parameters={"route": "messages"},
    )
    original = copy.deepcopy(request)

    translator.translate_request(request, anthropic_model, responses_model)

    assert request == original


def test_final_assistant_prefill_is_rejected_cross_protocol_but_allowed_same_protocol(
    translator, anthropic_model, completions_model
):
    body = {
        "model": "claude-sonnet-test",
        "messages": [
            {"role": "user", "content": "Complete this"},
            {"role": "assistant", "content": "The answer begins"},
        ],
        "max_tokens": 32,
    }

    with pytest.raises(UnsupportedFeatureError, match="prefill"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )

    same_protocol = translator.translate_request(
        ChatRequest(body=body), anthropic_model, anthropic_model
    )
    assert same_protocol.body == body

    body["messages"].append({"role": "system", "content": "Environment."})
    with pytest.raises(UnsupportedFeatureError, match="prefill"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


def test_user_text_before_tool_result_is_rejected(
    translator, anthropic_model, completions_model
):
    body = _anthropic_tool_request()
    body["messages"][2]["content"].reverse()

    with pytest.raises(InvalidProtocolRequestError, match="must precede text"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


@pytest.mark.parametrize("name", ["bad name", "x" * 65])
def test_invalid_tool_names_fail_at_the_source(
    translator, anthropic_model, completions_model, name
):
    body = _anthropic_tool_request()
    body["tools"][0]["name"] = name

    with pytest.raises(InvalidProtocolRequestError, match="tool name"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, completions_model
        )


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"type": "string"}, "object root"),
        ({"type": ["object", "null"]}, "object root"),
        (
            {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": [{"type": "string"}],
                    }
                },
            },
            "tuple-style",
        ),
        (
            {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["missing"],
            },
            "declared properties",
        ),
    ],
)
def test_invalid_portable_schemas_fail_closed(
    translator, anthropic_model, gemini_model, schema, message
):
    body = _anthropic_tool_request()
    body["tools"][0]["input_schema"] = schema

    with pytest.raises(
        (InvalidProtocolRequestError, UnsupportedFeatureError), match=message
    ):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, gemini_model
        )


def test_nested_object_array_schema_is_portable(
    translator, anthropic_model, gemini_model
):
    body = _anthropic_tool_request()
    body["tools"][0]["input_schema"] = {
        "type": "object",
        "properties": {
            "locations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        },
        "required": ["locations"],
    }

    result = translator.translate_request(
        ChatRequest(body=body), anthropic_model, gemini_model
    )

    assert (
        result.body["tools"][0]["functionDeclarations"][0]["parameters_json_schema"]
        == (body["tools"][0]["input_schema"])
    )


def test_target_range_mismatch_fails_instead_of_clamping(
    translator, anthropic_model, gemini_model
):
    body = _anthropic_text_request()
    body["max_tokens"] = 100_000

    with pytest.raises(TargetCapabilityError, match="outside target range"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, gemini_model
        )


def test_responses_target_rejects_anthropic_stop_sequences_without_exact_control(
    translator, anthropic_model, responses_model
):
    body = _anthropic_text_request()

    with pytest.raises(TargetCapabilityError, match="no exact stop-sequence"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, responses_model
        )


def test_gemini_target_rejects_disable_parallel_tool_use(
    translator, anthropic_model, gemini_model
):
    body = _anthropic_tool_request()
    body["tool_choice"]["disable_parallel_tool_use"] = True

    with pytest.raises(TargetCapabilityError, match="disable-parallel"):
        translator.translate_request(
            ChatRequest(body=body), anthropic_model, gemini_model
        )


def test_anthropic_target_rejects_out_of_range_temperature(
    translator, completions_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 1.5,
    }

    with pytest.raises(TargetCapabilityError, match="outside target range"):
        translator.translate_request(
            ChatRequest(body=source), completions_model, anthropic_model
        )


def test_anthropic_target_requires_catalog_default_when_source_omits_limit(
    translator, completions_model
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "hello"}],
    }
    unregistered_target = Model(
        "unregistered-anthropic-model",
        ModelApiType.ANTHROPIC_MESSAGES,
    )

    with pytest.raises(TargetCapabilityError, match="no target default"):
        translator.translate_request(
            ChatRequest(body=source), completions_model, unregistered_target
        )


_ANTHROPIC_PNG = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
}
_READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}


def _completions_tool_turn(result: object) -> list[dict]:
    return [
        {"role": "user", "content": "read number.png"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"number.png"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": result},
    ]


def test_chat_completions_user_images_reach_anthropic_as_image_blocks(
    translator, completions_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://example.test/image.png",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert result.body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                _ANTHROPIC_PNG,
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.test/image.png"},
                },
            ],
        }
    ]


def test_chat_completions_tool_result_images_reach_anthropic_in_the_result(
    translator, completions_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "tools": [_READ_TOOL],
        "messages": _completions_tool_turn(
            [
                {"type": "text", "text": "Read image file [image/png]"},
                {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}},
            ]
        ),
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert result.body["messages"][-1]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": [
                {"type": "text", "text": "Read image file [image/png]"},
                _ANTHROPIC_PNG,
            ],
        }
    ]


def test_images_sent_after_a_tool_result_join_its_user_turn(
    translator, completions_model, anthropic_model
):
    # pi sends a read tool's image as a user message after the tool result,
    # since Chat Completions has no image in a tool message.
    source = {
        "model": "gpt-4.1-mini",
        "tools": [_READ_TOOL],
        "messages": [
            *_completions_tool_turn("Read image file [image/png]"),
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Attached image(s) from tool result:"},
                    {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}},
                ],
            },
        ],
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert result.body["messages"][-1] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": "Read image file [image/png]",
            },
            {"type": "text", "text": "Attached image(s) from tool result:"},
            _ANTHROPIC_PNG,
        ],
    }


def test_responses_user_and_tool_output_images_reach_anthropic(
    translator, responses_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "tools": [
            {
                "type": "function",
                "name": "view_image",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "compare"},
                    {"type": "input_image", "image_url": _PNG_DATA_URL},
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "view_image",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_image", "image_url": _PNG_DATA_URL}],
            },
        ],
    }

    result = translator.translate_request(
        ChatRequest(body=source), responses_model, anthropic_model
    )

    messages = result.body["messages"]
    assert messages[0]["content"] == [
        {"type": "text", "text": "compare"},
        _ANTHROPIC_PNG,
    ]
    assert messages[-1]["content"][0]["type"] == "tool_result"
    assert messages[-1]["content"][-1] == _ANTHROPIC_PNG


def test_gemini_user_images_reach_anthropic(translator, gemini_model, anthropic_model):
    source = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "compare"},
                    {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo"}},
                    {
                        "fileData": {
                            "mimeType": "image/png",
                            "fileUri": "https://example.test/map.png",
                        }
                    },
                ],
            }
        ]
    }

    result = translator.translate_request(
        ChatRequest(body=source), gemini_model, anthropic_model
    )

    assert result.body["messages"][0]["content"] == [
        {"type": "text", "text": "compare"},
        _ANTHROPIC_PNG,
        {
            "type": "image",
            "source": {"type": "url", "url": "https://example.test/map.png"},
        },
    ]


@pytest.mark.parametrize(
    "url, media_type",
    [
        ("data:image/jpg;base64,AAAA", "image/jpeg"),
        ("data:IMAGE/PNG;base64,AAAA", "image/png"),
        ("data:image/webp;charset=binary;base64,AAAA", "image/webp"),
    ],
)
def test_image_data_urls_are_read_as_anthropic_names_them(
    translator, completions_model, anthropic_model, url, media_type
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ""},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ],
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    # The empty caption is left out: Anthropic refuses an empty text block.
    assert result.body["messages"][0]["content"] == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": "AAAA"},
        }
    ]


@pytest.mark.parametrize(
    "url, message",
    [
        ("data:image/tiff;base64,AAAA", "JPEG, PNG, GIF or WebP"),
        ("data:image/png,raw", "base64"),
        ("ftp://example.test/image.png", "data URL or an http"),
        (
            "https://generativelanguage.googleapis.com/v1beta/files/abc123",
            "Gemini Files API",
        ),
    ],
)
def test_images_anthropic_cannot_read_are_refused(
    translator, completions_model, anthropic_model, url, message
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}],
            }
        ],
    }

    with pytest.raises(TargetCapabilityError, match=message):
        translator.translate_request(
            ChatRequest(body=source), completions_model, anthropic_model
        )


@pytest.mark.parametrize(
    "message",
    [
        {
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": "AAAA"}}],
        },
        {
            "role": "assistant",
            "content": [{"type": "image_url", "image_url": {"url": _PNG_DATA_URL}}],
        },
    ],
    ids=["audio", "assistant-image"],
)
def test_content_claude_cannot_take_is_still_refused(
    translator, completions_model, anthropic_model, message
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "hi"}, message],
    }

    with pytest.raises(UnsupportedFeatureError, match="images in user and tool"):
        translator.translate_request(
            ChatRequest(body=source), completions_model, anthropic_model
        )


def test_responses_native_tool_is_rejected_before_anthropic_translation(
    translator, responses_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "input": "search",
        "tools": [{"type": "web_search"}],
    }

    with pytest.raises(UnsupportedFeatureError, match="client function"):
        translator.translate_request(
            ChatRequest(body=source), responses_model, anthropic_model
        )


def test_responses_reasoning_input_item_does_not_reach_an_anthropic_target(
    translator, responses_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "input": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [],
            },
            {"role": "user", "content": "Hello"},
        ],
    }

    translated = translator.translate_request(
        ChatRequest(body=source), responses_model, anthropic_model
    ).body

    # Another model's reasoning is not Claude's to replay.
    assert "rs_1" not in str(translated["messages"])


def test_gemini_media_other_than_images_is_rejected_for_anthropic(
    translator, gemini_model, anthropic_model
):
    source = {
        "model": "gemini-2.5-pro",
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "transcribe"},
                    {
                        "inlineData": {
                            "mimeType": "audio/wav",
                            "data": "aGVsbG8=",
                        }
                    },
                ],
            }
        ],
    }

    with pytest.raises(UnsupportedFeatureError, match="only images"):
        translator.translate_request(
            ChatRequest(body=source), gemini_model, anthropic_model
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("user", "opaque-user"),
        ("metadata", {"k": "v"}),
        ("service_tier", "auto"),
        ("safety_identifier", "s"),
        ("seed", 7),
        ("store", True),
        ("prediction", {"type": "content", "content": "x"}),
        ("verbosity", "low"),
        ("logprobs", False),
        ("logprobs", 0),
        ("top_logprobs", 0),
        ("logit_bias", {}),
        ("frequency_penalty", 0),
        ("presence_penalty", 0),
        ("modalities", ["text"]),
        ("functions", []),
        ("audio", None),
        ("an_unknown_field", {"a": 1}),
    ],
)
def test_completions_fields_that_ask_for_nothing_are_left_out_for_anthropic(
    translator, completions_model, anthropic_model, field, value
):
    """OpenAI clients send settings and bookkeeping Claude has no counterpart
    for on every call; the request is served without them, and they are named
    on the translated request."""
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        field: value,
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert field not in result.body
    assert result.body["messages"] == [{"role": "user", "content": "Hello"}]
    assert result.dropped_fields == (field,)


_ANSWER_CHANGING = [
    ("logprobs", True),
    ("top_logprobs", 3),
    ("logit_bias", {"50256": -100}),
    ("frequency_penalty", 0.5),
    ("presence_penalty", -0.5),
    ("modalities", ["text", "audio"]),
    ("audio", {"voice": "alloy", "format": "wav"}),
    ("functions", [{"name": "f", "parameters": {"type": "object"}}]),
    ("functions", [{}]),
    ("function_call", {"name": "f"}),
    ("web_search_options", {}),
    ("max_output_tokens", 200),
    ("stop_sequences", ["END"]),
    ("top_k", 40),
    ("reasoning", {"effort": "high"}),
]


@pytest.mark.parametrize(("field", "value"), _ANSWER_CHANGING)
def test_completions_fields_claude_cannot_answer_are_refused(
    translator, completions_model, anthropic_model, field, value
):
    """A field asking for something the client would miss is refused, so a
    router can serve the request elsewhere."""
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        field: value,
    }

    with pytest.raises(UnsupportedFeatureError) as raised:
        translator.translate_request(
            ChatRequest(body=source), completions_model, anthropic_model
        )

    assert raised.value.path == f"$.{field}"


@pytest.mark.parametrize(("field", "value"), _ANSWER_CHANGING)
def test_completions_fields_claude_cannot_answer_are_left_out_when_configured(
    completions_model, anthropic_model, field, value
):
    translator = ChatTranslator(
        ChatTranslateConfig(
            allow_generic_translate=True, drop_unsupported_request_fields=True
        )
    )
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "user": "u1",
        field: value,
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert field not in result.body
    assert result.dropped_fields == tuple(sorted({field, "user"}))


@pytest.mark.parametrize(
    "response_format",
    [
        "json",
        {"type": "xml"},
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"name": "x", "schema": "object"}},
    ],
)
def test_a_malformed_completions_response_format_is_refused(
    translator, completions_model, anthropic_model, response_format
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "response_format": response_format,
    }

    with pytest.raises(UnsupportedFeatureError):
        translator.translate_request(
            ChatRequest(body=source), completions_model, anthropic_model
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("previous_response_id", "resp_previous"),
        ("text", {"format": {"type": "json_schema"}}),
        ("top_logprobs", 3),
        ("store", True),
    ],
)
def test_nonportable_responses_controls_fail_before_anthropic_translation(
    translator, responses_model, anthropic_model, field, value
):
    source = {
        "model": "gpt-4.1-mini",
        "input": "Hello",
        field: value,
    }

    with pytest.raises(UnsupportedFeatureError, match=field):
        translator.translate_request(
            ChatRequest(body=source), responses_model, anthropic_model
        )


@pytest.mark.parametrize("field", ["safetySettings", "cachedContent"])
def test_nonportable_gemini_controls_fail_before_anthropic_translation(
    translator, gemini_model, anthropic_model, field
):
    source = {
        "model": "gemini-2.5-pro",
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        field: [],
    }

    with pytest.raises(UnsupportedFeatureError, match=field):
        translator.translate_request(
            ChatRequest(body=source), gemini_model, anthropic_model
        )


def test_nonportable_gemini_generation_option_fails_before_translation(
    translator, gemini_model, anthropic_model
):
    source = {
        "model": "gemini-2.5-pro",
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "generationConfig": {"topK": 20},
    }

    with pytest.raises(UnsupportedFeatureError, match="topK"):
        translator.translate_request(
            ChatRequest(body=source), gemini_model, anthropic_model
        )


@pytest.mark.parametrize(
    "function_calling_config",
    [
        {"mode": "INVALID"},
        {"mode": "ANY", "allowedFunctionNames": ["first", "second"]},
        {"mode": "AUTO", "allowedFunctionNames": ["lookup"]},
    ],
)
def test_nonportable_gemini_tool_choice_fails_before_translation(
    translator, gemini_model, anthropic_model, function_calling_config
):
    source = {
        "model": "gemini-2.5-pro",
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "toolConfig": {"functionCallingConfig": function_calling_config},
    }

    with pytest.raises(UnsupportedFeatureError, match="Gemini"):
        translator.translate_request(
            ChatRequest(body=source), gemini_model, anthropic_model
        )


def test_strict_function_schema_reaches_an_anthropic_target(
    translator, completions_model, anthropic_model
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Lookup",
                    "parameters": {"type": "object", "properties": {}},
                    "strict": True,
                },
            }
        ],
    }

    (tool,) = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    ).body["tools"]

    assert tool["strict"] is True


@pytest.mark.parametrize(
    "stream_options",
    [{"include_usage": False}, {"include_usage": True, "include_obfuscation": False}],
)
def test_completions_stream_options_reach_anthropic_left_out(
    translator, completions_model, anthropic_model, stream_options
):
    source = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": True,
        "stream_options": stream_options,
    }

    result = translator.translate_request(
        ChatRequest(body=source), completions_model, anthropic_model
    )

    assert result.body["stream"] is True
    assert "stream_options" not in result.body
