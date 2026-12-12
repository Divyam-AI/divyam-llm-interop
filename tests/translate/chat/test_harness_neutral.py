# Copyright 2025 Divyam.ai
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy

from divyam_llm_interop.translate.chat.harness_neutral import harness_neutral_view


def _call(call_id, name, arguments):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _result(call_id, text):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def test_unrecognised_text_is_kept_as_it_came():
    view = {
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant for Acme's billing.",
            },
            {"role": "user", "content": "What is my balance?"},
            _call("b1", "Bash", {"command": "cat data.json"}),
            _result("b1", '{\n  "balance": 12,\n  "currency": "EUR"\n}'),
        ]
    }
    original = deepcopy(view)

    assert harness_neutral_view(view) == original
    assert view == original


def test_harness_notices_inside_tool_results_are_removed():
    view = {
        "messages": [
            _call("b1", "Bash", {"command": "cd /tmp && ls"}),
            _result("b1", "a.txt\n\nShell cwd was reset to /workspace"),
            _call("r1", "Read", {"file_path": "a.txt"}),
            _result(
                "r1",
                "hello\n<system-reminder>\nWhenever you read a file...\n</system-reminder>\n",
            ),
        ]
    }

    tools = [
        m["content"]
        for m in harness_neutral_view(view)["messages"]
        if m["role"] == "tool"
    ]

    assert tools == ["a.txt", "hello\n"]


def test_repeated_harness_notices_are_dropped():
    view = {
        "messages": [
            {"role": "user", "content": "Fix it."},
            {"role": "user", "content": "Tool loaded.Tool loaded."},
        ]
    }

    assert harness_neutral_view(view)["messages"] == [
        {"role": "user", "content": "Fix it."}
    ]


def test_a_view_without_a_harness_keeps_its_tools():
    view = {
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}],
    }

    assert harness_neutral_view(view) == view


def test_the_image_placeholder_loses_its_call_id_in_mixed_content():
    view = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Image(s) returned by tool call toolu_01XYZ:",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                ],
            }
        ]
    }

    assert (
        harness_neutral_view(view)["messages"][0]["content"][0]["text"]
        == "Image(s) returned by tool call:"
    )
