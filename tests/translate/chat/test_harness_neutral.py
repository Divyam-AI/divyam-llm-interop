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
