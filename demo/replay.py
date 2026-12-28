"""Runs the real Structura engine on mock model responses.

Only the model is replaced. JSON extraction, Pydantic validation, tool checks,
correction messages and the retry limit are the same code the local app uses.
Nothing here needs a network connection, an API key or a file to write to.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import SCHEMAS, simplify_messages  # noqa: E402
from structura_engine import MaxRetriesExceeded, StructuraAgent, ToolCall, ValidationLogger  # noqa: E402
from structura_engine.llm import LLMResponse  # noqa: E402
from structura_engine.testing import ScriptedBackend, text  # noqa: E402

RECORDINGS = json.loads((Path(__file__).with_name("recordings.json")).read_text(encoding="utf-8"))
SCENARIOS = {s["id"]: s for s in RECORDINGS["scenarios"]}
PLAYGROUND = RECORDINGS["playground"]


@dataclass
class Replay:
    ok: bool
    output: dict | None = None
    error: str = ""
    attempts: int = 0
    failures: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)


def _response(recorded: dict, turn: int) -> LLMResponse:
    """One entry of recordings.json as the engine's own response type."""
    if "text" in recorded:
        return text(recorded["text"], stop_reason=recorded.get("stop_reason", "end_turn"))
    calls = [ToolCall(id=f"call_{turn}_{i}", name=c["name"], input=c["input"])
             for i, c in enumerate(recorded["tool_calls"])]
    return LLMResponse(
        stop_reason="tool_use", text="", tool_calls=calls,
        raw_content=[{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls],
    )


def _add_attempts(steps: list[dict], failures: list[dict]) -> list[dict]:
    """Number each final answer and attach the validation errors it caused."""
    by_attempt = {f["attempt"]: f for f in failures if not f["stage"].startswith(("tool_", "unknown_"))}
    attempt = 0
    for i, step in enumerate(steps):
        if step["kind"] == "answer":
            attempt += 1
            step["attempt"], step["failure"] = attempt, by_attempt.get(attempt)
        elif step["kind"] == "user" and i:
            step["kind"] = "correction"
    return steps


def _run(schema: str, prompt: str, responses: list[LLMResponse], max_retries: int, tools=()) -> Replay:
    agent = StructuraAgent(
        ScriptedBackend(responses),
        tools=tools,
        system=SCHEMAS[schema]["system"],
        max_retries=max_retries,
        validation_logger=ValidationLogger(),  # no file: visitors' text is never stored
        schema_in_prompt=False,
    )
    try:
        res = agent.run(prompt, SCHEMAS[schema]["model"])
    except MaxRetriesExceeded as err:
        return Replay(False, error=str(err), attempts=max_retries + 1, failures=err.failures,
                      steps=_add_attempts(simplify_messages(err.messages), err.failures))
    return Replay(True, output=res.output.model_dump(mode="json"), attempts=res.attempts,
                  failures=res.failures, steps=_add_attempts(simplify_messages(res.messages), res.failures))


def run_scenario(scenario_id: str, max_retries: int = 2) -> Replay:
    s = SCENARIOS[scenario_id]
    responses = [_response(r, i) for i, r in enumerate(s["responses"])]
    return _run(s["schema"], s["prompt"], responses, max_retries, SCHEMAS[s["schema"]]["tools"])


def check_answer(schema: str, answer: str) -> Replay:
    """Treat ``answer`` as the model's first reply. If it fails, the mock model's prepared fix follows."""
    p = PLAYGROUND[schema]
    try:
        # An empty reply leaves no step to show, so send a space instead.
        return _run(schema, p["prompt"], [text(answer or " "), text(p["corrected"])], max_retries=1)
    except RecursionError:  # e.g. thousands of "[" on some Python versions
        return Replay(False, error="That JSON is nested too deeply to read.")
