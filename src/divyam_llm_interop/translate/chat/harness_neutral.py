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
  prompt (Claude Code's), ``<system-reminder>`` spans inside any message, and Claude Code's
  ``Tool loaded.`` notice. A message left empty is dropped.
- **Tool results** are reduced to their payload: harness spans and Claude Code's Bash notice
  ``Shell cwd was reset to ...`` are removed, and Claude Code's ``{"result": "..."}`` becomes
  its text.
- **Tool discovery** results (Claude Code's ``ToolSearch``) become one line, ``[tools listed]``.
- **Tool names** are made bare: ``mcp__<server>__<tool>`` becomes ``<tool>``.
- **Claude Code's tool decorations** go: ``Read``'s line-number gutter (``     12\t``), and a
  skill's text injected as a user message (``Base directory for this skill: ...``).
- **The call id** in interop's image placeholder (``Image(s) returned by tool call <id>:``) goes.
- **Message shape** is made one: Codex sends an assistant's commentary and its tool call as two
  messages, Claude Code as one; consecutive assistant messages, text then tool calls, are merged.
- **Request fields of the harness** go when a harness prompt was recognised: its tool definitions
  (``tools``: Claude Code's toolset, not the task's) and Claude Code's ``max_tokens``.

The input is not modified.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

#: Shown in place of a tool-discovery result.
TOOLS_LISTED = "[tools listed]"
#: Harness prompts, recognised by how they begin (system or developer messages).
_HARNESS_PROMPTS = (
    "You are a Claude agent, built on Anthropic's Claude Agent SDK",
    "You are Claude Code, Anthropic's official CLI for Claude",
)
#: Harness spans removed from any message, wherever they sit.
_HARNESS_SPANS = (re.compile(r"<system-reminder>.*?</system-reminder>\s*", re.DOTALL),)
#: Claude Code's Bash notice at the end of a result whose command left the project directory.
_SHELL_RESET = re.compile(r"\n*Shell cwd was reset to [^\n]*\s*\Z")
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
#: Discovery tools, by bare name.
_DISCOVERY_TOOLS = ("ToolSearch",)


def bare_tool_name(name: str) -> str:
    """``mcp__tau3-runtime__start_conversation`` -> ``start_conversation``."""
    return name.rsplit("__", 1)[-1]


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
    return text.lstrip().startswith(_HARNESS_PROMPTS)


def _envelope_payload(value: Any) -> str | None:
    """A harness envelope's payload: Claude Code's ``{"result"}``; None for any other value."""
    if not isinstance(value, dict):
        return None
    keys = set(value)
    if keys == {"result"} and isinstance(value["result"], str):
        return value["result"]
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


def _unwrap_json(text: str) -> str | None:
    """``text`` with envelopes unwrapped when it is whitespace-separated JSON values holding one; else None."""
    decoder, i, parts, found_any = json.JSONDecoder(), 0, [], False
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        try:
            value, end = decoder.raw_decode(text, i)
        except ValueError:
            return None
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


def _payload(text: str) -> str:
    """A tool result's payload: envelopes unwrapped, harness notices removed, any other text kept as it came."""
    whole = _unwrap_json(text.strip())
    body = whole if whole is not None else _unwrap_lines(text)
    if body.strip() == _NO_OUTPUT:
        body = ""
    return body


def _call_name(call: dict[str, Any]) -> tuple[str, bool]:
    """A tool call's bare name, and whether it only discovers tools."""
    raw = call.get("function")
    function: dict[str, Any] = raw if isinstance(raw, dict) else {}
    name = str(function.get("name", ""))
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
                name, discovers = _call_name(call)
                call["function"]["name"] = name
                names[str(call.get("id"))] = name
                if discovers:
                    discovery.add(str(call.get("id")))
        if role == "tool" and text is not None:
            call_id = message.get("tool_call_id")
            if call_id in discovery:
                message["content"] = TOOLS_LISTED
            else:
                payload = _SHELL_RESET.sub("", _payload(_strip_spans(text)))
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
            if not cleaned.strip() and not message.get("tool_calls"):
                continue
            message["content"] = cleaned
        kept.append(message)
    out["messages"] = _merge_assistant_turns(kept)
    if recognised:
        for key in _HARNESS_FIELDS:
            out.pop(key, None)
    return out
