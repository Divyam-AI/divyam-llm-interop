# Copyright 2026 Divyam.ai
# SPDX-License-Identifier: Apache-2.0

"""Tool input schemas and a Chat Completions response_format for Claude.

Claude takes a JSON Schema in output_config.format, with rules of its own:
every object sets additionalProperties to false, and numeric, string-length
and array-size constraints are not accepted. As Anthropic's SDKs do, objects
are closed and each unsupported constraint moves into its field's description,
where the model still reads it. Claude has no JSON mode without a schema, so
that request becomes an instruction to answer with JSON alone.
"""

from typing import Any, cast
from urllib.parse import quote, unquote

from divyam_llm_interop.translate.chat.base.translation_utils import (
    JSON_ONLY_INSTRUCTION,
)
from divyam_llm_interop.translate.chat.unified.unified_request import (
    UnifiedResponseFormat,
)

# Constraints Claude's structured output rejects, kept as description text.
_DESCRIBED_CONSTRAINTS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
)


def output_format(response_format: UnifiedResponseFormat) -> dict[str, Any] | None:
    """output_config.format for a JSON Schema response_format, else None."""
    json_schema = response_format.json_schema
    if response_format.type != "json_schema" or json_schema is None:
        return None
    return {
        "type": "json_schema",
        "schema": claude_schema(json_schema.schema.to_dict()),
    }


_SCHEMA_MAPS = {
    "properties",
    "patternProperties",
    "definitions",
    "$defs",
    "dependencies",
    "dependentSchemas",
}
_SCHEMA_ARRAYS = ("anyOf", "allOf", "oneOf", "prefixItems")
_SINGLE_SCHEMAS = {
    "items",
    "contains",
    "additionalProperties",
    "propertyNames",
    "contentSchema",
    "unevaluatedItems",
    "unevaluatedProperties",
    "not",
    "if",
    "then",
    "else",
}


def tool_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert legacy tuples in a tool's input_schema to draft 2020-12."""
    moved: dict[str, str] = {}
    refs: list[tuple[dict[str, Any], str, str]] = []

    def visit(node: Any, path: str, target: str, base: str) -> Any:
        if path != target:
            moved[path] = target
        if not isinstance(node, dict):
            return node
        source = cast(dict[str, Any], node)
        if isinstance(source.get("$id"), str):
            base = path
        result: dict[str, Any] = {}
        legacy = isinstance(source.get("items"), list)
        for key, value in source.items():
            name = key
            if legacy and key == "items":
                # An empty prefix is invalid. Only the tail applies in that case.
                if not value:
                    continue
                name = "prefixItems"
            elif legacy and key == "additionalItems":
                name = "items"

            # Walk only schema positions. Literal defaults, enums and examples
            # can contain the same keys and must reach Claude unchanged.
            old = f"{path}/{key}"
            new = f"{target}/{name}"
            if key in _SCHEMA_MAPS and isinstance(value, dict):
                children = {}
                for prop, sub in value.items():
                    token = prop.replace("~", "~0").replace("/", "~1")
                    children[prop] = visit(
                        sub, f"{old}/{token}", f"{new}/{token}", base
                    )
                result[name] = children
            elif name in _SCHEMA_ARRAYS and isinstance(value, list):
                result[name] = [
                    visit(sub, f"{old}/{i}", f"{new}/{i}", base)
                    for i, sub in enumerate(value)
                ]
            elif name in _SINGLE_SCHEMAS:
                result[name] = visit(value, old, new, base)
            else:
                result[name] = value
                if (
                    key in ("$ref", "$dynamicRef")
                    and isinstance(value, str)
                    and value.startswith("#")
                ):
                    refs.append((result, key, base))
        return result

    converted = visit(schema, "", "", "")
    # Forward references are possible. Update only pointers to schemas we
    # actually moved, relative to the containing schema resource's $id.
    for node, key, base in refs:
        pointer = unquote(node[key][1:])
        if pointer.startswith("/") and base + pointer in moved:
            destination = moved[base + pointer].removeprefix(moved.get(base, base))
            if destination != pointer:
                node[key] = "#" + quote(destination, safe="/$")
    return converted


def claude_schema(schema: Any) -> Any:
    """A JSON Schema fitted to Claude's structured output rules, which strict
    tools' input schemas follow too."""
    if not isinstance(schema, dict):
        return schema
    source = cast(dict[str, Any], schema)
    result: dict[str, Any] = {}
    described: list[str] = []
    for key, value in source.items():
        if key in _DESCRIBED_CONSTRAINTS or (
            key == "minItems" and isinstance(value, int) and value > 1
        ):
            described.append(f"{key}: {value}")
        elif key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            result[key] = {
                name: claude_schema(sub)
                for name, sub in cast(dict[str, Any], value).items()
            }
        elif key == "items":
            result[key] = (
                [claude_schema(sub) for sub in cast(list[Any], value)]
                if isinstance(value, list)
                else claude_schema(value)
            )
        elif key in _SCHEMA_ARRAYS and isinstance(value, list):
            result[key] = [claude_schema(sub) for sub in cast(list[Any], value)]
        elif key != "additionalProperties":
            result[key] = value
    if source.get("type") == "object" or "properties" in source:
        result["additionalProperties"] = False
    if described:
        note = "{" + ", ".join(described) + "}"
        description = result.get("description")
        result["description"] = (
            f"{description} {note}" if isinstance(description, str) else note
        )
    return result


def open_object(schema: Any, path: str) -> str | None:
    """The path of the first object in `schema` that takes keys it does not
    list, as a map does, or None. Claude's structured output closes every
    object, so such an object would take no keys at all."""
    if not isinstance(schema, dict):
        return None
    source = cast(dict[str, Any], schema)
    extra = source.get("additionalProperties")
    if extra is True or isinstance(extra, dict):
        return f"{path}.additionalProperties"
    for key in ("properties", "$defs", "definitions"):
        children = source.get(key)
        if isinstance(children, dict):
            for name, sub in cast(dict[str, Any], children).items():
                found = open_object(sub, f"{path}.{key}.{name}")
                if found:
                    return found
    items = source.get("items")
    for index, sub in enumerate(
        cast(list[Any], items) if isinstance(items, list) else [items]
    ):
        found = open_object(
            sub, f"{path}.items" + (f"[{index}]" if isinstance(items, list) else "")
        )
        if found:
            return found
    if isinstance(items, list):
        found = open_object(source.get("additionalItems"), f"{path}.additionalItems")
        if found:
            return found
    for key in _SCHEMA_ARRAYS:
        options = source.get(key)
        if isinstance(options, list):
            for index, sub in enumerate(cast(list[Any], options)):
                found = open_object(sub, f"{path}.{key}[{index}]")
                if found:
                    return found
    return None


def with_json_instruction(system: Any) -> Any:
    """The system prompt with the JSON-only instruction after it, once."""
    if JSON_ONLY_INSTRUCTION in str(system or ""):
        return system
    if isinstance(system, list):
        return [
            *cast(list[Any], system),
            {"type": "text", "text": JSON_ONLY_INSTRUCTION},
        ]
    if isinstance(system, str) and system:
        return f"{system}\n\n{JSON_ONLY_INSTRUCTION}"
    return JSON_ONLY_INSTRUCTION
