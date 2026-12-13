# Copyright 2025 Divyam.ai
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy

from divyam_llm_interop.translate.chat.api_types import ModelApiType
from divyam_llm_interop.translate.chat.harness_neutral import (
    TOOLS_LISTED,
    bare_tool_name,
    harness_neutral_view,
    script_tools,
)
from divyam_llm_interop.translate.chat.translate import (
    ChatTranslateConfig,
    ChatTranslator,
)
from divyam_llm_interop.translate.chat.types import ChatRequest

TASK = "<instructions>\nServe the customer per the <policy>.\n</instructions>"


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


def _claude_code_view():
    return {
        "model": "claude",
        "messages": [
            {
                "role": "system",
                "content": "You are a Claude agent, built on Anthropic's Claude Agent SDK.\nTools...",
            },
            {
                "role": "user",
                "content": "<system-reminder>\nAttribution...\n</system-reminder>\n"
                + TASK,
            },
            _call(
                "t1",
                "ToolSearch",
                {"query": "select:mcp__tau3-runtime__start_conversation"},
            ),
            _result(
                "t1",
                "[The tool mcp__tau3-runtime__start_conversation is now available to call.]",
            ),
            {"role": "user", "content": "Tool loaded."},
            _call("t2", "mcp__tau3-runtime__start_conversation", {}),
            _result("t2", '{"result":"Hi, cancel EHGLP3."}'),
            _call("t3", "Bash", {"command": "false"}),
            _result("t3", "Exit code 1\nboom"),
        ],
    }


def _codex_view():
    preamble = "Script completed\nWall time 1.4 seconds\nOutput:\n\n"
    return {
        "model": "gpt",
        "messages": [
            {
                "role": "developer",
                "content": "You are Codex, an agent based on GPT-6. ...",
            },
            {"role": "developer", "content": "<skills_instructions>\n## Skills\n..."},
            {
                "role": "user",
                "content": "<environment_context>\n  <cwd>/app</cwd>\n</environment_context>",
            },
            {"role": "user", "content": TASK},
            _call(
                "c1",
                "functions_exec_0ad54c96b0c3",
                {"input": "text(ALL_TOOLS.filter(x=>/tau3/.test(x.name)));"},
            ),
            _result(
                "c1",
                preamble
                + '[{"name":"mcp__tau3_runtime__book_reservation","description":"..."}]',
            ),
            _call(
                "c2",
                "functions_exec_0ad54c96b0c3",
                {
                    "input": "text(await tools.mcp__tau3_runtime__start_conversation({}));"
                },
            ),
            _result(
                "c2",
                preamble
                + '{"content":[{"type":"text","text":"Hi, cancel EHGLP3."}],"structuredContent":{"result":"x"},"isError":false}',
            ),
            _call(
                "c3",
                "functions_exec_0ad54c96b0c3",
                {"input": 'text(await tools.exec_command({cmd:"false"}));'},
            ),
            _result(
                "c3",
                preamble
                + '{"chunk_id":"a1","wall_time_seconds":0.1,"exit_code":1,"original_token_count":1,"output":"boom"}',
            ),
        ],
    }


def _texts(view):
    return [
        (
            m["role"],
            m.get("content"),
            [c["function"]["name"] for c in m.get("tool_calls") or []],
        )
        for m in view["messages"]
    ]


def test_both_harnesses_reduce_to_the_same_conversation():
    claude, codex = (
        harness_neutral_view(_claude_code_view()),
        harness_neutral_view(_codex_view()),
    )

    assert claude["messages"][0] == {"role": "user", "content": TASK}
    assert codex["messages"][0] == {"role": "user", "content": TASK}
    assert [t for t in _texts(claude) if t[0] == "tool"] == [
        ("tool", TOOLS_LISTED, []),
        ("tool", "Hi, cancel EHGLP3.", []),
        ("tool", "Exit code 1\nboom", []),
    ]
    assert [t for t in _texts(codex) if t[0] == "tool"] == [
        t for t in _texts(claude) if t[0] == "tool"
    ]
    assert [n for _, _, n in _texts(claude) if n] == [
        ["ToolSearch"],
        ["start_conversation"],
        ["Bash"],
    ]
    assert [n for _, _, n in _texts(codex) if n] == [
        ["exec"],
        ["start_conversation"],
        ["exec_command"],
    ]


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


def test_a_failed_script_is_an_error_and_a_mcp_error_is_marked():
    view = {
        "messages": [
            _call(
                "c1",
                "functions_exec_1",
                {"input": "await tools.tau3__start_conversation({})"},
            ),
            _result(
                "c1",
                "Script failed\nWall time 0.0 seconds\nOutput:\n\nTypeError: not a function",
            ),
            _call("c2", "functions_exec_1", {"input": "await tools.mcp__x__get({})"}),
            _result(
                "c2",
                'Script completed\nWall time 0.0 seconds\nOutput:\n\n{"content":[{"type":"text","text":"no such id"}],"isError":true}',
            ),
        ]
    }

    tools = [
        m["content"]
        for m in harness_neutral_view(view)["messages"]
        if m["role"] == "tool"
    ]

    assert tools == ["Error: TypeError: not a function", "Error: no such id"]


def test_script_tools_reads_computed_calls_by_their_literal():
    assert script_tools(
        "const t=ALL_TOOLS.find(x=>/start_conversation$/.test(x.name)); await tools[t.name]({});"
    ) == ["start_conversation"]
    assert script_tools(
        'const t=ALL_TOOLS.find(x=>x.name.endsWith("__start_conversation")); await tools[t.name]({});'
    ) == ["start_conversation"]
    assert script_tools(
        'await tools.apply_patch("x"); await tools.exec_command({cmd:"ls"}); await tools.apply_patch("y")'
    ) == [
        "apply_patch",
        "exec_command",
    ]


def test_selection_context_is_unchanged_unless_asked():
    translator = ChatTranslator(
        config=ChatTranslateConfig(allow_generic_translate=True)
    )
    body = {
        "model": "claude",
        "max_tokens": 16,
        "system": "You are a Claude agent, built on Anthropic's Claude Agent SDK.",
        "messages": [
            {
                "role": "user",
                "content": "<system-reminder>r</system-reminder>\nFix the bug.",
            }
        ],
    }

    plain = translator.selection_context(
        ChatRequest(body=body), ModelApiType.ANTHROPIC_MESSAGES
    )
    neutral = translator.selection_context(
        ChatRequest(body=body), ModelApiType.ANTHROPIC_MESSAGES, harness_neutral=True
    )

    assert any("Claude Agent SDK" in str(m.get("content")) for m in plain["messages"])
    assert [m["content"] for m in neutral["messages"]] == ["Fix the bug."]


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


def test_envelopes_inside_agent_composed_output_are_unwrapped():
    env = '{"content":[{"type":"text","text":"PAID"}],"structuredContent":{"result":"PAID"},"isError":false}'
    pre = "Script completed\nWall time 0.1 seconds\nOutput:\n\n"
    view = {
        "messages": [
            _call(
                "c1", "functions_exec_1", {"input": "text(await tools.mcp__x__a({}))"}
            ),
            _result("c1", pre + '{"id":"35V5SM","r":' + env + "}"),
            _call(
                "c2", "functions_exec_1", {"input": "text(await tools.mcp__x__a({}))"}
            ),
            _result("c2", pre + "[" + env + "," + env + "]"),
            _call(
                "c3", "functions_exec_1", {"input": "text(await tools.mcp__x__a({}))"}
            ),
            _result("c3", pre + "Gold Rewards: " + env + "\nchk_1\n" + env),
            _call(
                "c4", "functions_exec_1", {"input": "text(await tools.write_stdin({}))"}
            ),
            _result(
                "c4",
                pre
                + '{"chunk_id":"a5","wall_time_seconds":1.0,"session_id":4,"original_token_count":0,"output":"still running"}',
            ),
            _call(
                "c5",
                "functions_exec_1",
                {"input": "text(await tools.exec_command({}))"},
            ),
            _result(
                "c5",
                pre
                + "Warning: truncated output (original token count: 9000)\nTotal output lines: 300\n\nline 1",
            ),
        ]
    }

    tools = [
        m["content"]
        for m in harness_neutral_view(view)["messages"]
        if m["role"] == "tool"
    ]

    assert tools == [
        '{"id": "35V5SM", "r": "PAID"}',
        "PAID\nPAID",
        "Gold Rewards: PAID\nchk_1\nPAID",
        "still running",
        "line 1",
    ]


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


def test_codex_cli_base_instructions_are_harness_context():
    """Codex 0.165 with GPT-6.2 Sol sends another base prompt; it is dropped like the GPT-6 one."""
    request = {
        "model": "gpt",
        "messages": [
            {
                "role": "developer",
                "content": "You are a coding agent running in the Codex CLI, a terminal-based coding assistant. ...",
            },
            {"role": "user", "content": TASK},
        ],
    }
    view = harness_neutral_view(deepcopy(request))
    assert [m["role"] for m in view["messages"]] == ["user"]


def test_a_namespaced_responses_tool_alias_is_made_bare():
    """GPT-6.2 Sol's Codex calls MCP tools as Responses functions in a namespace."""
    from divyam_llm_interop.translate.chat.openai_responses.tool_adapter import (
        _tool_alias,
    )

    alias = _tool_alias("KB_search", "mcp__tau3_runtime", False)
    assert alias == "mcp__tau3_runtime_KB_search_" + alias[-12:]
    assert bare_tool_name(alias) == "KB_search"
    assert (
        bare_tool_name("mcp__tau3-runtime__start_conversation") == "start_conversation"
    )
    assert bare_tool_name("exec_command") == "exec_command"


def test_codex_function_tool_results_lose_their_header():
    """GPT-6.2 Sol's Codex calls tools as functions; their results carry a plain-text header."""
    request = {
        "model": "gpt",
        "messages": [
            {
                "role": "developer",
                "content": "You are a coding agent running in the Codex CLI. ...",
            },
            {"role": "user", "content": TASK},
            _call("c1", "exec_command", {"cmd": "false"}),
            _result(
                "c1",
                "Chunk ID: 1b2\nWall time: 0.0100 seconds\nProcess exited with code 1\n"
                "Original token count: 1\nOutput:\nboom",
            ),
            _call("c2", "exec_command", {"cmd": "ls"}),
            _result(
                "c2",
                "Chunk ID: 9\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\na.py",
            ),
            _call("c3", "mcp__tau3_runtime_start_conversation_c1df4df87584", {}),
            _result("c3", "Wall time: 2.8 seconds\nOutput:\nHi, cancel EHGLP3."),
            _call("c4", "apply_patch", {"input": "*** Begin Patch"}),
            _result(
                "c4",
                "Exit code: 0\nWall time: 0.2 seconds\nOutput:\nSuccess. Updated the following files:\nM a.py",
            ),
            _call("c5", "exec_command", {"cmd": "apply_patch <<'EOF'"}),
            _result(
                "c5",
                "Wall time: 0.0000 seconds\nOutput:\nExit code: 0\nWall time: 0 seconds\nOutput:\n"
                "Success. Updated the following files:\nM b.py",
            ),
        ],
    }
    view = harness_neutral_view(deepcopy(request))
    assert [m["content"] for m in view["messages"] if m["role"] == "tool"] == [
        "Exit code 1\nboom",
        "a.py",
        "Hi, cancel EHGLP3.",
        "Success. Updated the following files:\nM a.py",
        "Success. Updated the following files:\nM b.py",
    ]


def test_an_adapted_tool_is_named_by_its_description():
    """A namespaced tool whose alias was cut short is named after the tool its description names."""
    alias = "mcp__tau3_runtime_get_credit_card_accounts_by_us_57dc090b0d4c"
    request = {
        "model": "gpt",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": alias,
                    "description": "Tool: mcp__tau3_runtime.get_credit_card_accounts_by_user.\nLists them.",
                },
            }
        ],
        "messages": [
            {
                "role": "developer",
                "content": "You are a coding agent running in the Codex CLI. ...",
            },
            {"role": "user", "content": TASK},
            _call("c1", alias, {}),
            _result("c1", "Wall time: 0.1 seconds\nOutput:\n[]"),
        ],
    }
    view = harness_neutral_view(deepcopy(request))
    names = [
        c["function"]["name"]
        for m in view["messages"]
        for c in m.get("tool_calls") or []
    ]
    assert names == ["get_credit_card_accounts_by_user"]


def test_a_claude_code_prompt_after_its_billing_header_is_harness_context():
    """Claude Code run through the Agent SDK opens its system prompt with a billing-header line, which Switch's
    projection joins to the prompt; the prompt and what Claude Code folds into it are still harness context."""
    request = {
        "model": "claude",
        "messages": [
            {
                "role": "system",
                "content": "x-anthropic-billing-header: cc_version=2.1.308.e98; cc_entrypoint=sdk-cli;"
                "You are a Claude agent, built on Anthropic's Claude Agent SDK.\n...\n"
                "<total_tokens>15000000 tokens left</total_tokens>\n# Environment\n - Primary working directory: /app",
            },
            {"role": "user", "content": TASK},
        ],
        "tools": [{"type": "function", "function": {"name": "Bash"}}],
    }
    view = harness_neutral_view(deepcopy(request))
    assert [m["role"] for m in view["messages"]] == ["user"]
    assert "tools" not in view


def test_a_billing_header_alone_does_not_make_a_prompt_harness_context():
    """Only a known harness prompt is dropped, with or without the header in front of it."""
    request = {
        "model": "claude",
        "messages": [
            {
                "role": "system",
                "content": "x-anthropic-billing-header: cc_version=1;You are a helpful assistant.",
            },
            {"role": "user", "content": TASK},
        ],
    }
    view = harness_neutral_view(deepcopy(request))
    assert [m["role"] for m in view["messages"]] == ["system", "user"]


def test_claude_code_persisted_output_becomes_its_preview():
    """An output too large to return is saved to a file; the model sees a notice and a preview, and the view the
    preview alone."""
    request = {
        "model": "claude",
        "messages": [
            {
                "role": "system",
                "content": "You are Claude Code, Anthropic's official CLI for Claude.",
            },
            {"role": "user", "content": TASK},
            _call("c1", "Bash", {"command": "cat big.json"}),
            _result(
                "c1",
                "<persisted-output>\nOutput too large (29.3KB). Full output saved to: /logs/agent/tool-results/b1.txt"
                '\n\nPreview (first 2KB):\n{\n  "document": {\n...\n</persisted-output>',
            ),
            _call("c2", "Bash", {"command": "cd /tmp && cat big.json"}),
            _result(
                "c2",
                "<persisted-output>\nOutput too large (31.0KB). Full output saved to: /logs/agent/tool-results/b2.txt"
                "\n\nPreview (first 2KB):\n[1, 2,\n...\n</persisted-output>\nShell cwd was reset to /app",
            ),
            _call("c3", "Bash", {"command": "echo '<persisted-output>'"}),
            _result("c3", "<persisted-output>"),
        ],
    }
    view = harness_neutral_view(deepcopy(request))
    assert [m["content"] for m in view["messages"] if m["role"] == "tool"] == [
        '{\n  "document": {',
        "[1, 2,",
        "<persisted-output>",
    ]


def test_an_agent_message_with_nothing_readable_is_dropped():
    def agent(text):
        return {
            "role": "user",
            "content": f"[Message from agent /root to /root]\n{text}",
        }

    view = harness_neutral_view(
        {
            "messages": [
                {"role": "user", "content": "Fix the bug."},
                agent("Message Type: MESSAGE\\n"),
                agent(""),
                agent("Tests pass."),
            ]
        }
    )

    assert [m["content"] for m in view["messages"]] == [
        "Fix the bug.",
        "[Message from agent /root to /root]\nTests pass.",
    ]
