"""Small local models (like qwen3:1.7b) often copy the schema instead of filling it in."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schemas.models import PersonProfile  # noqa: E402
from structura_engine import StructuraAgent  # noqa: E402
from structura_engine.parsing import repair_schema_echo, example_from_schema  # noqa: E402
from structura_engine.testing import ScriptedBackend, text  # noqa: E402

SCHEMA = PersonProfile.model_json_schema()
ECHO = {  # the shape small models return when they copy the schema
    "type": "object",
    "title": "PersonProfile",
    "properties": {"name": "Alex", "job_role": "Software Engineer",
                   "experience_years": 3, "skills": ["Python"]},
    "required": ["name"],
}


def test_repair_schema_echo_unwraps_properties():
    fixed = repair_schema_echo(ECHO, SCHEMA)
    assert fixed["name"] == "Alex"


def test_repair_leaves_normal_answers_alone():
    good = {"name": "Alex", "job_role": "", "experience_years": None, "skills": []}
    assert repair_schema_echo(good, SCHEMA) == good


def test_example_is_not_a_schema():
    ex = example_from_schema(SCHEMA)
    assert "name" in ex and "properties" not in ex


def test_agent_accepts_schema_echo_and_think_tags():
    raw = "<think>hmm</think>\n```json\n" + json.dumps(ECHO) + "\n```"
    agent = StructuraAgent(ScriptedBackend([text(raw)]))
    res = agent.run("Alex ...", PersonProfile)
    assert res.attempts == 1 and res.output.skills == ["Python"]
