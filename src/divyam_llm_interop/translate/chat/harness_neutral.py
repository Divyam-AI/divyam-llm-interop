# Copyright 2025 Divyam.ai
# SPDX-License-Identifier: Apache-2.0
"""A harness-neutral selection view: the conversation without its agent harness's packaging.

The same task reaches a router through different coding-agent harnesses, and each wraps the
conversation in its own way: Claude Code adds its system prompt and ``<system-reminder>`` blocks
and returns an MCP tool's result as ``{"result": ...}``; Codex adds developer messages and an
``<environment_context>``, runs every tool inside one JavaScript ``exec`` tool whose output
starts with ``Script completed``, and returns an MCP result as the protocol's
``{"content": [{"type": "text", "text": ...}], ...}``. A selector that reads that packaging
tells harnesses apart rather than tasks, so it cannot route one harness's calls by what it
learnt from another's.

:func:`harness_neutral_view` takes the Chat Completions view ``selection_context`` returns and
removes only packaging it recognises by an exact marker; text it does not recognise, such as a
customer application's own system prompt, is kept as it came:

- **Harness context** is dropped: a system or developer message that is a known harness
  prompt (Claude Code's, Codex's base instructions, skills, permissions, collaboration and
  multi-agent texts; Claude Code's may open with its ``x-anthropic-billing-header: ...;`` line),
  ``<system-reminder>`` and ``<environment_context>`` spans inside any message, and Claude
  Code's ``Tool loaded.`` notice. A message left empty is dropped.
- **Tool results** are reduced to their payload: harness spans and Claude Code's Bash notice
  ``Shell cwd was reset to ...`` are removed; Claude Code's ``<persisted-output>`` (an output too
  large to return: a notice, the file it was saved to, and a preview) becomes its preview; Codex's ``Script completed`` / ``Script
  failed`` preamble is removed; an MCP result (``{"content": [...]}``, with ``isError``) or
  Claude Code's ``{"result": "..."}`` becomes its text; Codex's ``exec_command`` envelope
  (``{"chunk_id", "wall_time_seconds", "exit_code", "output", ...}``) becomes its output, after
  ``Exit code N`` when the command failed, as Claude Code's Bash reports it.
- **Tool discovery** results (Claude Code's ``ToolSearch``; a Codex ``exec`` script that only
  reads ``ALL_TOOLS``) become one line, ``[tools listed]``.
- **Tool names** are made bare: ``mcp__<server>__<tool>`` becomes ``<tool>``, and a Codex ``exec``
  call is named after the tools its script calls (``tools.<name>(``), or ``exec``.
- **Claude Code's tool decorations** go: ``Read``'s line-number gutter (``     12\t``), and a
  skill's text injected as a user message (``Base directory for this skill: ...``).
- **A message between Codex's agents with nothing readable** goes: its header
  (``[Message from agent <author> to <recipient>]``) and at most Codex's ``Message Type: ...`` line,
  its payload having been encrypted.
- **The call id** in interop's image placeholder (``Image(s) returned by tool call <id>:``) goes.
- **Message shape** is made one: Codex sends an assistant's commentary and its tool call as two
  messages, Claude Code as one; consecutive assistant messages, text then tool calls, are merged.
- **Request fields of the harness** go when a harness prompt was recognised: its tool definitions
  (``tools``: Claude Code's or Codex's toolset, not the task's) and Claude Code's ``max_tokens``.

The input is not modified.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

#: Shown in place of a tool-discovery result.
TOOLS_LISTED = "[tools listed]"
#: Harness prompts, recognised by how they begin (system or developer messages).
_HARNESS_PROMPTS = (
    "You are a Claude agent, built on Anthropic's Claude Agent SDK",
    "You are Claude Code, Anthropic's official CLI for Claude",
    "You are Codex, an agent based on",
    "You are a coding agent running in the Codex CLI",
    "<skills_instructions>",
    "<permissions instructions>",
    "<collaboration_mode>",
    "<multi_agent_role>",
    "<multi_agent_mode>",
    "# AGENTS.md instructions",
)
#: Harness spans removed from any message, wherever they sit.
_HARNESS_SPANS = (
    re.compile(r"<system-reminder>.*?</system-reminder>\s*", re.DOTALL),
    re.compile(r"<environment_context>.*?</environment_context>\s*", re.DOTALL),
)
#: Claude Code's Bash notice at the end of a result whose command left the project directory.
_SHELL_RESET = re.compile(r"\n*Shell cwd was reset to [^\n]*\s*\Z")
#: Claude Code's attribution line at the head of its system prompt (``x-anthropic-billing-header: cc_version=...;
#: cc_entrypoint=sdk-cli;``), joined to the prompt that follows it.
_BILLING_HEADER = re.compile(
    r"\A\s*x-anthropic-billing-header:(?:\s*[A-Za-z_]+=[^;\n]*;)*\s*"
)
#: Claude Code's stand-in for an output too large to return: a notice, the file it saved the output to, and a preview.
_PERSISTED_OUTPUT = re.compile(
    r"\A\s*<persisted-output>\nOutput too large \([^)\n]*\)\. Full output saved to: [^\n]*\n\n"
    r"Preview \(first [^)\n]*\):\n(?P<preview>.*?)(?:\n\.\.\.)?\n</persisted-output>\s*\Z",
    re.DOTALL,
)
#: Codex's notice that it cut a long output (and, sometimes, the line count after it).
_TRUNCATION = re.compile(
    r"(?m)^Warning: truncated output \(original token count: \d+\)\n(?:Total output lines: \d+\n)?\n?"
)
#: Claude Code's Bash notice for a command that printed nothing (Codex returns nothing).
_NO_OUTPUT = "(Bash completed with no output)"
#: Claude Code's Read gutter: every line starts with its number and a tab.
_READ_GUTTER = re.compile(r"(?m)^ *\d+\t")
#: Claude Code's skill injection, a whole user message.
_SKILL_INJECTION = "Base directory for this skill:"
#: interop's placeholder for images moved out of a tool result, with the call id.
_IMAGE_PLACEHOLDER = re.compile(r"Image\(s\) returned by tool call \S+:")
#: Request fields that belong to the harness, dropped once a harness prompt is recognised.
_HARNESS_FIELDS = ("tools", "max_tokens")
#: Claude Code's user notice after a deferred tool loads.
_HARNESS_NOTICES = ("Tool loaded.",)
_NOTICES_ONLY = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(n) for n in _HARNESS_NOTICES) + r"))+\s*\Z"
)
#: A message between Codex's agents (as the Responses adapter reads one) left with only its header
#: and type line: what remains when its payload was encrypted.
_EMPTY_AGENT_MESSAGE = re.compile(
    r"\A\[Message from agent [^\]\n]* to [^\]\n]*\]\s*(?:Message Type: [A-Z_]+(?:\\n|\s)*)?\Z"
)
#: Codex's exec output preamble.
_EXEC_PREAMBLE = re.compile(
    r"\AScript (completed|failed)\nWall time [0-9.]+ seconds\nOutput:\n\n?"
)
#: Codex's header on a tool called directly as a function (GPT-6.2 Sol): an MCP tool's result has its wall time,
#: ``exec_command``'s also its chunk, exit code or session and token count, ``apply_patch``'s its exit code first; the exit code is kept as an
#: ``exec_command`` envelope's is.
_FUNCTION_PREAMBLE = re.compile(
    r"\A(?:Chunk ID: \S+\n|Exit code: (?P<exit>-?\d+)\n)?Wall time: [0-9.]+ seconds\n"
    r"(?:Process exited with code (?P<code>-?\d+)\n|Process running with session ID \S+\n)?"
    r"(?:Original token count: \d+\n)?Output:\n"
)
#: How the Responses adapter describes a tool it renamed (namespaced or custom): ``Tool: <namespace>.<name>.``
_ADAPTED_TOOL = re.compile(r"\ATool: (?P<qualified>[^\n]+?)\.(?:\n|\Z)")
#: Discovery tools, by bare name.
_DISCOVERY_TOOLS = ("ToolSearch",)
_EXEC_TOOL = re.compile(r"(^|_)exec(_[0-9a-f]+)?$")
_SCRIPT_CALL = re.compile(r"\btools\.([A-Za-z0-9_]+)\s*\(")
_COMPUTED_CALL = re.compile(r"\btools\s*\[")
#: A tool name (with an underscore) that is a whole string or regex literal. Leading underscores are not part of
#: the name: ``x.name.endsWith("__start_conversation")`` selects ``start_conversation``.
_LITERAL_TOOL = re.compile(r"[\"'/]\^?_*([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*)\$?[\"'/]")


#: A Responses tool in a namespace, as the Responses adapter names it in the chat view:
#: ``<namespace>_<name>_<12 hex digits of sha256(json.dumps((namespace, name)))>``.
_NAMESPACED_ALIAS = re.compile(
    r"^(?P<qualified>[A-Za-z0-9_-]+)_(?P<digest>[0-9a-f]{12})$"
)


def _namespaced_tool(name: str) -> str | None:
    """The tool's own name when ``name`` is a namespaced tool's alias, else None.

    The alias joins namespace and name with ``_``, and both may hold underscores
    (``mcp__tau3_runtime_KB_search_9abb422259d5``), so the split is the one whose digest matches.
    """
    match = _NAMESPACED_ALIAS.match(name)
    if match is None:
        return None
    qualified, digest = match["qualified"], match["digest"]
    for index, char in enumerate(qualified):
        if char != "_":
            continue
        namespace, tool = qualified[:index], qualified[index + 1 :]
        if (
            hashlib.sha256(json.dumps((namespace, tool)).encode()).hexdigest()[:12]
            == digest
        ):
            return tool
    return None


def bare_tool_name(name: str) -> str:
    """``mcp__tau3-runtime__start_conversation`` -> ``start_conversation``; a namespaced Responses
    tool's alias (``mcp__tau3_runtime_KB_search_9abb422259d5``, GPT-6.2 Sol's Codex) -> ``KB_search``."""
    return _namespaced_tool(name) or name.rsplit("__", 1)[-1]


def script_tools(script: str) -> list[str]:
    """The bare names of the tools a Codex ``exec`` script calls, in order of first call.

    A script that picks a tool from ``ALL_TOOLS`` and calls ``tools[t.name]`` is also named after
    the tool names that are whole string or regex literals in it.
    """
    found = list(_SCRIPT_CALL.findall(script))
    if _COMPUTED_CALL.search(script):
        found.extend(_LITERAL_TOOL.findall(script))
    names: list[str] = []
    for name in found:
        bare = bare_tool_name(name)
        if bare not in names:
            names.append(bare)
    return names


def _text(content: Any) -> str | None:
    """A message's text when it is one string or text blocks only; None otherwise."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(b, dict) and b.get("type") == "text" for b in content
    ):
        return "\n".join(str(b.get("text", "")) for b in content)
    return None


def _strip_spans(text: str) -> str:
    for span in _HARNESS_SPANS:
        text = span.sub("", text)
    return text


def _is_harness_prompt(text: str) -> bool:
    return _BILLING_HEADER.sub("", text, count=1).lstrip().startswith(_HARNESS_PROMPTS)


def _persisted_preview(text: str) -> str:
    """Claude Code's persisted output as its preview, the part of the output the model saw; other text as it came."""
    # Bash's ``Shell cwd was reset to ...`` notice can follow the block.
    persisted = _PERSISTED_OUTPUT.match(_SHELL_RESET.sub("", text))
    return persisted["preview"] if persisted is not None else text


def _envelope_payload(value: Any) -> str | None:
    """A harness envelope's payload: an MCP result, Claude Code's ``{"result"}`` or Codex's
    exec_command envelope; None for any other value."""
    if not isinstance(value, dict):
        return None
    keys = set(value)
    if isinstance(value.get("content"), list) and keys <= {
        "content",
        "structuredContent",
        "isError",
        "_meta",
    }:
        parts = [
            str(p.get("text", ""))
            for p in value["content"]
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        joined = "\n".join(parts)
        return ("Error: " + joined) if value.get("isError") else joined
    if keys == {"result"} and isinstance(value["result"], str):
        return value["result"]
    if {"output", "wall_time_seconds"} <= keys and keys & {
        "chunk_id",
        "session_id",
        "exit_code",
    }:
        output = _strip_truncation(str(value.get("output") or ""))
        code = value.get("exit_code")
        return (
            f"Exit code {code}\n{output}"
            if isinstance(code, int) and code != 0
            else output
        )
    return None


def _unwrap(value: Any) -> tuple[Any, bool]:
    """``value`` with every envelope inside it replaced by its payload, and whether there was one."""
    payload = _envelope_payload(value)
    if payload is not None:
        return payload, True
    if isinstance(value, list):
        items = [_unwrap(v) for v in value]
        if items and all(found and isinstance(v, str) for v, found in items):
            return "\n".join(v for v, _ in items), True
        return [v for v, _ in items], any(found for _, found in items)
    if isinstance(value, dict):
        items = {k: _unwrap(v) for k, v in value.items()}
        return {k: v for k, (v, _) in items.items()}, any(
            found for _, found in items.values()
        )
    return value, False


def _render(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _unwrap_json(text: str, drop_empty: bool = False) -> str | None:
    """``text`` with envelopes unwrapped when it is whitespace-separated JSON values holding one; else None.

    With ``drop_empty`` (a Codex script's output), an empty object, which a script prints for a tool that returns
    nothing (``apply_patch``), counts as an envelope with no payload.
    """
    decoder, i, parts, found_any = json.JSONDecoder(), 0, [], False
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        try:
            value, end = decoder.raw_decode(text, i)
        except ValueError:
            return None
        if drop_empty and value == {}:
            found_any, i = True, end
            continue
        unwrapped, found = _unwrap(value)
        parts.append(_render(unwrapped) if found else text[i:end])
        found_any = found_any or found
        i = end
    return "\n".join(parts) if found_any else None


def _unwrap_lines(text: str) -> str:
    """Each line that ends in a JSON value holding an envelope (``Gold Rewards: {...}``), that value unwrapped."""
    out = []
    for line in text.split("\n"):
        starts = [i for i in (line.find("{"), line.find("[")) if i >= 0]
        if starts:
            head, tail = line[: min(starts)], line[min(starts) :]
            unwrapped = _unwrap_json(tail)
            if unwrapped is not None:
                line = head + unwrapped
        out.append(line)
    return "\n".join(out)


def _strip_truncation(text: str) -> str:
    return _TRUNCATION.sub("", text)


def _payload(text: str) -> str:
    """A tool result's payload: envelopes unwrapped, harness notices removed, any other text kept as it came."""
    header = _FUNCTION_PREAMBLE.match(text)
    if header is not None:
        # A command can print another tool's header (``apply_patch`` run through ``exec_command``): strip each.
        body, code = text, None
        while header is not None:
            body = body[header.end() :]
            found = header["code"] or header["exit"]
            if found is not None and int(found) != 0 and code is None:
                code = found
            header = _FUNCTION_PREAMBLE.match(body)
        whole = _unwrap_json(body.strip())
        body = _strip_truncation(whole if whole is not None else _unwrap_lines(body))
        return f"Exit code {code}\n{body}" if code is not None else body
    stripped = _EXEC_PREAMBLE.sub("", text, count=1)
    failed = stripped != text and text.startswith("Script failed")
    body = stripped.strip() if stripped != text else text
    whole = _unwrap_json(body.strip(), drop_empty=stripped != text)
    body = whole if whole is not None else _unwrap_lines(body)
    body = _strip_truncation(body)
    if body.strip() == _NO_OUTPUT:
        body = ""
    return ("Error: " + body) if failed and not body.startswith("Error") else body


def _adapted_names(tools: Any) -> dict[str, str]:
    """Alias -> the tool's own name, for each tool the Responses adapter renamed (its description says which)."""
    out: dict[str, str] = {}
    for tool in tools if isinstance(tools, list) else []:
        if not isinstance(tool, dict):
            continue
        nested = tool.get("function")
        function: dict[str, Any] = nested if isinstance(nested, dict) else tool
        match = _ADAPTED_TOOL.match(str(function.get("description") or ""))
        if match is not None and isinstance(function.get("name"), str):
            out[function["name"]] = match["qualified"].rsplit(".", 1)[-1]
    return out


def _call_name(
    call: dict[str, Any], adapted: dict[str, str] | None = None
) -> tuple[str, bool]:
    """A tool call's bare name, and whether it only discovers tools."""
    raw = call.get("function")
    function: dict[str, Any] = raw if isinstance(raw, dict) else {}
    name = str(function.get("name", ""))
    if adapted and name in adapted and not _EXEC_TOOL.search(name):
        name = adapted[name]
    if _EXEC_TOOL.search(name):
        try:
            script = str(json.loads(function.get("arguments") or "{}").get("input", ""))
        except (ValueError, AttributeError):
            script = str(function.get("arguments", ""))
        called = script_tools(script)
        return (" ".join(called) or "exec"), (not called and "ALL_TOOLS" in script)
    bare = bare_tool_name(name)
    return bare, bare in _DISCOVERY_TOOLS


def _read_payload(text: str) -> str:
    """Claude Code's ``Read`` output without its line-number gutter, when every line carries one."""
    lines = [line for line in text.split("\n") if line.strip()]
    if lines and all(_READ_GUTTER.match(line) for line in lines):
        return _READ_GUTTER.sub("", text)
    return text


def _merge_assistant_turns(messages: list[Any]) -> list[Any]:
    """An assistant text message directly followed by an assistant tool-call message without text, as one."""
    merged: list[Any] = []
    for message in messages:
        previous = merged[-1] if merged else None
        if (
            isinstance(message, dict)
            and isinstance(previous, dict)
            and previous.get("role") == "assistant"
            and message.get("role") == "assistant"
            and not previous.get("tool_calls")
            and message.get("tool_calls")
            and not _text(message.get("content"))
            and _text(previous.get("content"))
        ):
            merged[-1] = {**previous, "tool_calls": message["tool_calls"]}
            continue
        merged.append(message)
    return merged


def harness_neutral_view(view: dict[str, Any]) -> dict[str, Any]:
    """The selection view without its harness packaging; see the module docstring."""
    out = copy.deepcopy(view)
    messages = out.get("messages")
    if not isinstance(messages, list):
        return out
    discovery: set[str] = set()
    names: dict[str, str] = {}
    adapted = _adapted_names(out.get("tools"))
    recognised = False
    kept: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            kept.append(message)
            continue
        role = message.get("role")
        text = _text(message.get("content"))
        if (
            role in ("system", "developer")
            and text is not None
            and _is_harness_prompt(text)
        ):
            recognised = True
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                name, discovers = _call_name(call, adapted)
                call["function"]["name"] = name
                names[str(call.get("id"))] = name
                if discovers:
                    discovery.add(str(call.get("id")))
        if role == "tool" and text is not None:
            call_id = message.get("tool_call_id")
            if call_id in discovery:
                message["content"] = TOOLS_LISTED
            else:
                payload = _SHELL_RESET.sub(
                    "", _payload(_persisted_preview(_strip_spans(text)))
                )
                message["content"] = (
                    _read_payload(payload)
                    if names.get(str(call_id)) == "Read"
                    else payload
                )
        elif text is None and isinstance(message.get("content"), list):
            for block in message["content"]:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    block["text"] = _IMAGE_PLACEHOLDER.sub(
                        "Image(s) returned by tool call:", block["text"]
                    )
        elif text is not None:
            cleaned = _IMAGE_PLACEHOLDER.sub(
                "Image(s) returned by tool call:", _strip_spans(text)
            )
            if role == "user" and cleaned.lstrip().startswith(_SKILL_INJECTION):
                cleaned = ""
            if _NOTICES_ONLY.match(cleaned):
                cleaned = ""
            if role == "user" and _EMPTY_AGENT_MESSAGE.match(cleaned):
                cleaned = ""
            if not cleaned.strip() and not message.get("tool_calls"):
                continue
            message["content"] = cleaned
        kept.append(message)
    out["messages"] = _merge_assistant_turns(kept)
    if recognised:
        for key in _HARNESS_FIELDS:
            out.pop(key, None)
    return out
