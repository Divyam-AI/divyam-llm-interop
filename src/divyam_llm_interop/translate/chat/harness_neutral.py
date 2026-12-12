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

- **Tool names** are made bare: ``mcp__<server>__<tool>`` becomes ``<tool>``.
- **The call id** in interop's image placeholder (``Image(s) returned by tool call <id>:``) goes.
- **Message shape** is made one: Codex sends an assistant's commentary and its tool call as two
  messages, Claude Code as one; consecutive assistant messages, text then tool calls, are merged.

The input is not modified.
"""

from __future__ import annotations

import copy
import re
from typing import Any

#: interop's placeholder for images moved out of a tool result, with the call id.
_IMAGE_PLACEHOLDER = re.compile(r"Image\(s\) returned by tool call \S+:")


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
    kept: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            kept.append(message)
            continue
        text = _text(message.get("content"))
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                call["function"]["name"] = bare_tool_name(
                    str(call["function"].get("name", ""))
                )
        if text is None and isinstance(message.get("content"), list):
            for block in message["content"]:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    block["text"] = _IMAGE_PLACEHOLDER.sub(
                        "Image(s) returned by tool call:", block["text"]
                    )
        elif text is not None:
            message["content"] = _IMAGE_PLACEHOLDER.sub(
                "Image(s) returned by tool call:", text
            )
        kept.append(message)
    out["messages"] = _merge_assistant_turns(kept)
    return out
