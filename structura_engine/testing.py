"""A scripted fake backend for offline tests and demos (no API key needed)."""
from __future__ import annotations

from typing import Any, Iterable

from .llm import LLMResponse, ToolCall


def text(t: str, stop_reason: str = "end_turn") -> LLMResponse:
    return LLMResponse(stop_reason=stop_reason, text=t, raw_content=[{"type": "text", "text": t}])


def call(name: str, input: Any, id: str | None = None) -> LLMResponse:
    id = id or f"toolu_{name}"
    return LLMResponse(
        stop_reason="tool_use",
        text="",
        tool_calls=[ToolCall(id=id, name=name, input=input)],
        raw_content=[{"type": "tool_use", "id": id, "name": name, "input": input}],
    )


class ScriptedBackend:
    """Returns pre-baked responses in order and records every request."""

    def __init__(self, responses: Iterable[LLMResponse]):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def complete(self, *, system, messages, tools, output_schema) -> LLMResponse:
        self.requests.append(
            {"system": system, "messages": [dict(m) for m in messages], "tools": tools}
        )
        if not self.responses:
            raise RuntimeError("ScriptedBackend ran out of responses")
        return self.responses.pop(0)
