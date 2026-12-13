# Copyright 2025 Divyam.ai
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

from divyam_llm_interop.translate.chat.openai_responses.request.responses_to_unified import (
    convert_responses_to_completions_request,
    readable_reasoning_text,
)
from divyam_llm_interop.translate.chat.openai_responses.tool_adapter import (
    ResponsesToolAdapter,
)

#: Codex's harness setting for the turn (``{"type": "configuration_update", "reasoning": {...}}``):
#: no text, and the request's own settings already say the same.
_SETTINGS_ITEMS = ("configuration_update",)


def responses_to_selection_context(body: dict[str, Any]) -> dict[str, Any]:
    """Project readable Responses history into the selector's messages format.

    This lossy view is for ranking only, never for serving or compatibility
    checks. Opaque reasoning is omitted from a private copy; readable reasoning,
    tool history and instructions use the existing protocol normalization.
    A harness's settings item carries no text and is left out. Stateful
    references and unsupported items still fail explicitly.
    """
    readable = deepcopy(body)
    items = readable.get("input")
    if isinstance(items, list):
        projected = []
        for item in items:
            if isinstance(item, dict) and item.get("type") in _SETTINGS_ITEMS:
                continue
            if isinstance(item, dict) and item.get("type") == "reasoning":
                item.pop("encrypted_content", None)
                text = readable_reasoning_text(item)
                if text:
                    # Preserve the selector's established text features. This
                    # projection is never sent to a provider as conversation.
                    projected.append({"role": "assistant", "content": text})
            else:
                projected.append(item)
        readable["input"] = projected
    _drop_encrypted_agent_parts(readable)
    normalized = ResponsesToolAdapter(readable).normalize(readable)
    context = convert_responses_to_completions_request(normalized)
    if not context.get("messages"):
        raise ValueError("Selection context requires a nonempty messages list")
    return context


def _drop_encrypted_agent_parts(body: dict[str, Any]) -> None:
    """Leave the encrypted part of each message between agents out of a private copy.

    A message between Codex's agents can carry an ``encrypted_content`` part
    beside its text. It is opaque, as a reasoning item's encrypted content is,
    so the selector reads the rest of the message without it.
    """
    items = body.get("input")
    for item in items if isinstance(items, list) else []:
        if (
            isinstance(item, dict)
            and item.get("type") == "agent_message"
            and isinstance(item.get("content"), list)
        ):
            item["content"] = [
                part
                for part in item["content"]
                if not (
                    isinstance(part, dict) and part.get("type") == "encrypted_content"
                )
            ]
