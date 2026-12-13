"""Model backends.

The agent talks to a small ``LLMBackend`` protocol so the retry/validation
logic can be tested offline (see ``structura_engine.testing``) and so other
models can be plugged in. ``OllamaBackend`` (local models) is the one Structura uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass
class LLMResponse:
    stop_reason: str | None
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Content exactly as returned, appended back into the conversation unchanged.
    raw_content: list[Any] = field(default_factory=list)
    refusal_details: Any = None


class LLMBackend(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        output_schema: dict[str, Any] | None,
    ) -> LLMResponse: ...
