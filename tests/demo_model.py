"""A pretend model for the tests (and README screenshots), not part of the app.

It makes typical small-model mistakes so the tests can check that the agent
catches and fixes them. It does not really understand the question.
"""
from __future__ import annotations

import datetime
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "schemas"))

from run_example import REGISTRY  # noqa: E402
from structura_engine.llm import LLMResponse, ToolCall  # noqa: E402
from structura_engine.testing import ScriptedBackend, text  # noqa: E402


def _multi_call(calls: list[tuple[str, str, dict]]) -> LLMResponse:
    return LLMResponse(
        stop_reason="tool_use",
        text="",
        tool_calls=[ToolCall(id=i, name=n, input=a) for i, n, a in calls],
        raw_content=[{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls],
    )


def demo_backend(question: str, schema: str) -> ScriptedBackend:
    """A pretend model that makes typical mistakes, so you can watch the agent
    catch and fix them. It does not really understand the question."""
    if schema == "PersonProfile":
        good = _guess_profile(question)
        bad = dict(good, experience_years=f"{good['experience_years']} years"
                   if good["experience_years"] is not None else "unknown")
        return ScriptedBackend([
            text("Here is the profile:\n```json\n" + json.dumps(bad) + "\n```"),  # mistake: text, not a number
            text(json.dumps(good)),
        ])

    if schema == "Packages":
        words = re.findall(r"[a-z0-9_-]+", question.lower())
        names = [w for w in dict.fromkeys(words) if w in REGISTRY] or ["pydantic"]
        good = [
            {"name": n, "author": REGISTRY[n]["author"] or "unknown"} for n in names
        ]
        bad = [dict(good[0], name=good[0]["name"].capitalize())] + good[1:]
        return ScriptedBackend([
            # mistake 1: wrong argument name for the tool
            _multi_call([("call_0", "lookup_package", {"nam": names[0]})]),
            # correct tool calls, one per package
            _multi_call([(f"call_{i+1}", "lookup_package", {"name": n}) for i, n in enumerate(names)]),
            # mistake 2: prose + code fence + capitalised name (fails the lowercase validator)
            text("Sure! Here you go:\n```json\n" + json.dumps({"packages": bad}, ensure_ascii=False) + "\n```"),
            text(json.dumps({"packages": good}, ensure_ascii=False)),
        ])

    today = datetime.date.today()
    year_ago = today - datetime.timedelta(days=365)
    query = " ".join(re.findall(r"\w+", question.lower())) or "search"
    payload = {
        "rewritten_query": query,
        "published_daterange": {"start": today.isoformat(), "end": year_ago.isoformat()},
        "domains_allow_list": ["arxiv.org"],
    }
    fixed = json.loads(json.dumps(payload))
    fixed["published_daterange"] = {"start": year_ago.isoformat(), "end": today.isoformat()}
    return ScriptedBackend([
        text(json.dumps(payload)),  # mistake: start date after end date
        text(json.dumps(fixed)),
    ])




def _guess_profile(question: str) -> dict:
    """Rough regex reading of a 'person' sentence, for the demo model only."""
    body = question.split(":", 1)[1] if ":" in question[:60] else question
    names = re.findall(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\b", body)
    role = re.search(r"\b(?:is|as) an? ([a-z][a-z ]+?)(?= with| for| at|[.,]|$)", body)
    years = re.search(r"(\d+)\+?\s*years?", body)
    skills_part = re.search(r"(?:experience in|skilled in|knows|skills?:?)\s+([^.]+)", body)
    skills = []
    if skills_part:
        skills = [w.strip() for w in re.split(r",|\band\b", skills_part.group(1)) if w.strip()]
    return {
        "name": names[0] if names else "Unknown",
        "job_role": role.group(1).strip().title() if role else "",
        "experience_years": int(years.group(1)) if years else None,
        "skills": skills[:8],
    }


class DemoBackend:
    """Picks a script from the question and schema on its first call."""

    def __init__(self):
        self._script = None

    def complete(self, *, system, messages, tools, output_schema):
        if self._script is None:
            question = next(m["content"] for m in reversed(messages)
                            if m["role"] == "user" and isinstance(m["content"], str))
            self._script = demo_backend(question, output_schema.get("title", ""))
        return self._script.complete(system=system, messages=messages, tools=tools,
                                     output_schema=output_schema)
