# Copyright 2025 Divyam.ai
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy

from divyam_llm_interop.translate.chat.harness_neutral import (
    harness_neutral_view,
    script_tools,
)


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


def test_script_tools_reads_computed_calls_by_their_literal():
    assert script_tools(
        "const t=ALL_TOOLS.find(x=>/start_conversation$/.test(x.name)); await tools[t.name]({});"
    ) == ["start_conversation"]
    assert script_tools(
        'await tools.apply_patch("x"); await tools.exec_command({cmd:"ls"}); await tools.apply_patch("y")'
    ) == [
        "apply_patch",
        "exec_command",
    ]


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


def test_claude_code_decorations_and_codex_message_shape_are_made_one():
    claude = {
        "model": "claude",
        "max_tokens": 128000,
        "tools": [{"type": "function", "function": {"name": "Read"}}],
        "messages": [
            {
                "role": "system",
                "content": "You are a Claude agent, built on Anthropic's Claude Agent SDK.",
            },
            {"role": "user", "content": "Fix it."},
            {
                "role": "assistant",
                "content": "Let me read it.",
                "tool_calls": _call("r1", "Read", {"file_path": "a.py"})["tool_calls"],
            },
            _result("r1", "     1\timport os\n     2\tprint(1)"),
            {
                "role": "user",
                "content": "Base directory for this skill: /tmp/skills/x\n\n# Skill",
            },
            {"role": "user", "content": "Image(s) returned by tool call toolu_01XYZ:"},
        ],
    }
    codex = {
        "model": "gpt",
        "tools": [{"type": "function", "function": {"name": "functions_exec_1"}}],
        "messages": [
            {"role": "developer", "content": "You are Codex, an agent based on GPT-6."},
            {"role": "user", "content": "Fix it."},
            {"role": "assistant", "content": "Let me read it."},
            _call(
                "c1",
                "functions_exec_1",
                {"input": 'text(await tools.exec_command({cmd:"sed -n 1,2p a.py"}))'},
            ),
            _result(
                "c1",
                'Script completed\nWall time 0.1 seconds\nOutput:\n\n{"chunk_id":"a","wall_time_seconds":0.1,"exit_code":0,"output":"import os\\nprint(1)"}',
            ),
        ],
    }

    a, b = harness_neutral_view(claude), harness_neutral_view(codex)

    assert "tools" not in a and "max_tokens" not in a and "tools" not in b
    assert [(m["role"], m["content"]) for m in a["messages"]] == [
        ("user", "Fix it."),
        ("assistant", "Let me read it."),
        ("tool", "import os\nprint(1)"),
        ("user", "Image(s) returned by tool call:"),
    ]
    assert [(m["role"], m["content"]) for m in b["messages"]] == [
        (m["role"], m["content"]) for m in a["messages"]
    ][:3]
    assert b["messages"][1]["tool_calls"][0]["function"]["name"] == "exec_command"


def test_a_view_without_a_harness_keeps_its_tools():
    view = {
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}],
    }

    assert harness_neutral_view(view) == view


def test_empty_outputs_read_alike():
    pre = "Script completed\nWall time 0.1 seconds\nOutput:\n\n"
    view = {
        "messages": [
            _call("b1", "Bash", {"command": "touch a"}),
            _result("b1", "(Bash completed with no output)"),
            _call(
                "c1",
                "functions_exec_1",
                {"input": 'text(await tools.apply_patch("x"))'},
            ),
            _result("c1", pre + "{}"),
            _call(
                "c2",
                "functions_exec_1",
                {"input": 'text(await tools.apply_patch("x")); text(".")'},
            ),
            _result("c2", pre + '{}\n"."'),
            _call("u1", "Bash", {"command": "cat data.json"}),
            _result("u1", "{}"),
        ]
    }

    tools = [
        m["content"]
        for m in harness_neutral_view(view)["messages"]
        if m["role"] == "tool"
    ]

    assert tools == ["", "", '"."', "{}"]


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
