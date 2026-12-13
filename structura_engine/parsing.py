"""Pull a JSON value out of LLM text.

LLMs often wrap JSON in ```json fences or surround it with prose (see the
"LLM responses with markdown code blocks / with prose" examples in the Pydantic
article). This module handles both before handing the string to Pydantic.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .errors import JSONExtractionError

_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Return the first JSON object/array found in ``text``.

    Order of attempts: the whole string, fenced code blocks, then the first
    balanced ``{...}`` or ``[...]`` span found by scanning with a JSON decoder.
    """
    if text is None or not text.strip():
        raise JSONExtractionError("Response was empty; expected a JSON object.")
    # Some local "thinking" models put their reasoning in <think> tags; drop it.
    text = _THINK.sub("", text)
    if not text.strip():
        raise JSONExtractionError("Response only contained reasoning; expected a JSON object.")

    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    for block in _FENCE.findall(text):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(text[i:])
                return value
            except json.JSONDecodeError:
                continue

    raise JSONExtractionError(
        "Could not find valid JSON in the response. Reply with only a JSON object."
    )


_SCHEMA_KEYS = {"$schema", "$defs", "title", "description", "type", "properties",
                "required", "additionalProperties", "definitions"}


def repair_schema_echo(data: Any, schema: dict) -> Any:
    """Undo a common small-model mistake: copying the schema's layout and putting
    the answer inside "properties", e.g.

        {"description": "...", "properties": {"reply": "Hi!"}, "required": [...]}

    If ``data`` looks like that (only schema keywords at the top level, a
    "properties" object, and none of the schema's real field names), return the
    inner object. Otherwise return ``data`` unchanged.
    """
    if not isinstance(data, dict) or not isinstance(data.get("properties"), dict):
        return data
    fields = set((schema or {}).get("properties", {}))
    if fields & set(data) or not set(data) <= _SCHEMA_KEYS:
        return data
    inner = data["properties"]
    # The model filled in values, not sub-schemas (a sub-schema would be a dict with "type").
    if fields and set(inner) & fields and not all(isinstance(v, dict) and "type" in v for v in inner.values()):
        return inner
    return data


def example_from_schema(schema: dict, defs: dict | None = None, depth: int = 0) -> Any:
    """Build a filled-in example object from a JSON schema.

    Small models copy an example far more reliably than they follow a raw schema.
    """
    defs = defs if defs is not None else schema.get("$defs", {})
    if depth > 6:
        return None
    if "$ref" in schema:
        return example_from_schema(defs.get(schema["$ref"].split("/")[-1], {}), defs, depth + 1)
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"] or schema[key]
            return example_from_schema(options[0], defs, depth + 1)
    if "enum" in schema:
        return " | ".join(str(v) for v in schema["enum"])
    if "const" in schema:
        return schema["const"]
    t = schema.get("type")
    if t == "object" or "properties" in schema:
        return {k: example_from_schema(v, defs, depth + 1) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return [example_from_schema(schema.get("items", {}), defs, depth + 1)]
    if t == "integer":
        return 0
    if t == "number":
        return 0.0
    if t == "boolean":
        return True
    fmt = schema.get("format")
    if fmt == "date":
        return "YYYY-MM-DD"
    if fmt == "date-time":
        return "YYYY-MM-DDTHH:MM:SS"
    desc = schema.get("description") or schema.get("title") or "text"
    return f"<{desc}>"
