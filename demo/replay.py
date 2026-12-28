"""Runs the real Structura engine on mock model responses.

Only the model is replaced. JSON extraction, Pydantic validation, tool checks,
correction messages and the retry limit are the same code the local app uses.
Nothing here needs a network connection, an API key or a file to write to.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import SCHEMAS, simplify_messages  # noqa: E402
from structura_engine import MaxRetriesExceeded, StructuraAgent, ToolCall, ValidationLogger  # noqa: E402
from structura_engine.llm import LLMResponse  # noqa: E402
from structura_engine.testing import ScriptedBackend, text  # noqa: E402

MODEL = "Mock model"
RECORDINGS = json.loads(Path(__file__).with_name("recordings.json").read_text(encoding="utf-8"))
NOT_PREPARED = (
    "This online demo has no live model, so it can only answer the prepared examples.\n\n"
    "Press + at the top to see them. To use your own text, run Structura on your computer with Ollama: "
    "https://github.com/gauthaminp/pydantic-llm-playground"
)


def _normal(prompt: str) -> str:
    return " ".join(prompt.lower().split()).rstrip(".?! ")


BY_PROMPT = {(r["schema"], _normal(r["prompt"])): r for r in RECORDINGS}


def demo_config() -> dict:
    """What the page gets instead of the local app's /api/config."""
    return {
        "models": [{"id": MODEL, "label": MODEL}],
        "default": MODEL,
        "ollama_running": True,  # turns the status dot green; status_text says what is really running
        "status_text": "Online demo · mock model replies, real Pydantic checks",
        "hint": "Replies are mock responses written in advance, so only the prepared examples work here.",
        "schemas": [
            {"id": k, "label": v["label"], "json_schema": v["model"].model_json_schema(),
             "examples": [r["prompt"] for r in RECORDINGS if r["schema"] == k]}
            for k, v in SCHEMAS.items()
        ],
    }


def _response(recorded: dict, turn: int) -> LLMResponse:
    """One reply from recordings.json as the engine's own response type."""
    if "text" in recorded:
        return text(recorded["text"], stop_reason=recorded.get("stop_reason", "end_turn"))
    calls = [ToolCall(id=f"call_{turn}_{i}", name=c["name"], input=c["input"])
             for i, c in enumerate(recorded["tool_calls"])]
    return LLMResponse(
        stop_reason="tool_use", text="", tool_calls=calls,
        raw_content=[{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls],
    )


def replay(recording: dict) -> dict:
    """Run one recording, in the same result format as app.run_agent."""
    cfg = SCHEMAS[recording["schema"]]
    agent = StructuraAgent(
        ScriptedBackend(_response(r, i) for i, r in enumerate(recording["responses"])),
        tools=cfg["tools"],
        system=cfg["system"],
        max_retries=2,
        validation_logger=ValidationLogger(),  # no file
        schema_in_prompt=False,
    )
    try:
        res = agent.run(recording["prompt"], cfg["model"])
    except MaxRetriesExceeded as err:
        return {"ok": False, "error": f"The model never gave a valid answer. {err}",
                "failures": err.failures, "steps": simplify_messages(err.messages)}
    return {"ok": True, "output": res.output.model_dump(mode="json"), "attempts": res.attempts,
            "tool_calls": res.tool_calls, "failures": res.failures, "steps": simplify_messages(res.messages)}


def run_turn(body: dict) -> dict:
    """What the page gets instead of the local app's /api/run."""
    schema = str(body.get("schema"))
    recording = BY_PROMPT.get((schema, _normal(str(body.get("message", "")))))
    started = time.monotonic()
    if recording:
        result = replay(recording)
    else:
        result = {"ok": False, "stopped": True, "error": NOT_PREPARED, "failures": [], "steps": []}
    return {**result, "elapsed": round(time.monotonic() - started, 2), "schema": schema, "model": MODEL}
