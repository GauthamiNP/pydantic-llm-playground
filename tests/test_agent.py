import json
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "schemas"))

from models import LookupArgs, PackageInfo, Packages, SearchQuery  # noqa: E402

from structura_engine import (  # noqa: E402
    MaxRetriesExceeded, ModelRefusal, StructuraAgent, ValidationLogger, extract_json, tool,
)
from structura_engine.llm import LLMResponse  # noqa: E402
from structura_engine.testing import ScriptedBackend, call, text  # noqa: E402

GOOD = '{"packages": [{"name": "pydantic", "author": "Samuel Colvin"}]}'


@tool(output_model=PackageInfo)
def lookup_package(args: LookupArgs) -> dict:
    """Look up a package."""
    data = {
        "pydantic": {"name": "pydantic", "author": "Samuel Colvin", "first_release": "2017-05-03"},
        "broken": {"name": "broken", "author": "", "first_release": "nope"},
    }
    return data[args.name]


@pytest.fixture
def vlog(tmp_path):
    return ValidationLogger(tmp_path / "fail.jsonl")


def records(vlog):
    if not vlog.path.exists():
        return []
    return [json.loads(l) for l in vlog.path.read_text().splitlines()]


# --- parsing --------------------------------------------------------------
@pytest.mark.parametrize("raw", [
    GOOD,
    f"```json\n{GOOD}\n```",
    f"Ok here's the authors of pydantic:\n{GOOD}\nHope that helps",
])
def test_extract_json_handles_fences_and_prose(raw):
    assert extract_json(raw)["packages"][0]["name"] == "pydantic"


# --- final answer ---------------------------------------------------------
def test_success_first_try(vlog):
    agent = StructuraAgent(ScriptedBackend([text(GOOD)]), validation_logger=vlog)
    res = agent.run("q", Packages)
    assert isinstance(res.output, Packages) and res.attempts == 1 and res.failures == []
    assert records(vlog) == []


def test_retry_on_parse_error_then_schema_error(vlog):
    backend = ScriptedBackend([
        text("I don't know"),                                        # parse error
        text('{"packages": [{"name": "Pydantic", "author": "S"}]}'), # validator error
        text(GOOD),
    ])
    res = StructuraAgent(backend, validation_logger=vlog).run("q", Packages)
    assert res.attempts == 3
    assert [r["stage"] for r in records(vlog)] == ["parse", "schema"]
    # the error is fed back to the model
    last_user = backend.requests[-1]["messages"][-1]["content"]
    assert "packages.0.name" in last_user and "lowercase" in last_user


def test_gives_up_after_max_retries(vlog):
    backend = ScriptedBackend([text("nope")] * 3)
    with pytest.raises(MaxRetriesExceeded) as ei:
        StructuraAgent(backend, max_retries=2, validation_logger=vlog).run("q", Packages)
    assert len(ei.value.failures) == 3 and len(records(vlog)) == 3


def test_truncated_answer_is_retried(vlog):
    backend = ScriptedBackend([text('{"packages": [', stop_reason="max_tokens"), text(GOOD)])
    res = StructuraAgent(backend, validation_logger=vlog).run("q", Packages)
    assert res.attempts == 2 and records(vlog)[0]["stage"] == "truncated"


def test_semantic_model_validator(vlog):
    bad = ('{"rewritten_query": "ai news", "published_daterange": {"start": "2026-02-01",'
           ' "end": "2026-01-01"}, "domains_allow_list": []}')
    good = bad.replace('"2026-02-01"', '"2025-12-01"')
    res = StructuraAgent(ScriptedBackend([text(bad), text(good)]), validation_logger=vlog).run("q", SearchQuery)
    assert res.attempts == 2 and "start must be on or before end" in records(vlog)[0]["errors"][0]["msg"]


def test_refusal_raises_and_logs(vlog):
    r = LLMResponse(stop_reason="refusal", text="", refusal_details={"category": "cyber"})
    with pytest.raises(ModelRefusal):
        StructuraAgent(ScriptedBackend([r]), validation_logger=vlog).run("q", Packages)
    assert records(vlog)[0]["stage"] == "refusal"


# --- tools ----------------------------------------------------------------
def test_tool_input_validation_error_is_returned_to_model(vlog):
    backend = ScriptedBackend([call("lookup_package", {"nam": "pydantic"}), text(GOOD)])
    res = StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog).run("q", Packages)
    tool_msg = backend.requests[1]["messages"][-1]["content"][0]
    assert tool_msg["is_error"] and "name: Field required" in tool_msg["content"]
    assert records(vlog)[0]["stage"] == "tool_input" and res.tool_calls == 1


def test_tool_output_validated(vlog):
    backend = ScriptedBackend([call("lookup_package", {"name": "pydantic"}), text(GOOD)])
    StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog).run("q", Packages)
    ok = backend.requests[1]["messages"][-1]["content"][0]
    assert "is_error" not in ok and json.loads(ok["content"])["first_release"] == "2017-05-03"
    assert records(vlog) == []


def test_tool_output_validation_failure_logged(vlog):
    backend = ScriptedBackend([call("lookup_package", {"name": "broken"}), text(GOOD)])
    StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog).run("q", Packages)
    res_block = backend.requests[1]["messages"][-1]["content"][0]
    assert res_block["is_error"]
    rec = records(vlog)[0]
    assert rec["stage"] == "tool_output" and rec["target"] == "lookup_package.output"
    assert {tuple(e["loc"]) for e in rec["errors"]} == {("author",), ("first_release",)}


def test_tool_output_can_raise(vlog):
    from pydantic import ValidationError
    backend = ScriptedBackend([call("lookup_package", {"name": "broken"})])
    agent = StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog,
                            raise_on_tool_output_error=True)
    with pytest.raises(ValidationError):
        agent.run("q", Packages)


def test_unknown_tool_and_tool_exception(vlog):
    backend = ScriptedBackend([
        call("nope", {}, id="a"),
        call("lookup_package", {"name": "missing"}, id="b"),
        text(GOOD),
    ])
    StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog).run("q", Packages)
    assert backend.requests[1]["messages"][-1]["content"][0]["is_error"]
    assert "KeyError" in backend.requests[2]["messages"][-1]["content"][0]["content"]
    assert records(vlog)[0]["stage"] == "unknown_tool"


def test_tool_round_limit(vlog):
    backend = ScriptedBackend([call("lookup_package", {"name": "pydantic"})] * 3)
    with pytest.raises(MaxRetriesExceeded):
        StructuraAgent(backend, tools=[lookup_package], max_tool_rounds=2,
                        validation_logger=vlog).run("q", Packages)


def test_schema_is_sent_in_system_prompt():
    backend = ScriptedBackend([text(GOOD)])
    StructuraAgent(backend, tools=[lookup_package]).run("q", Packages)
    req = backend.requests[0]
    assert '"PythonPackage"' in req["system"]
    assert req["tools"][0]["name"] == "lookup_package"
    assert req["tools"][0]["input_schema"]["required"] == ["name"]


def test_think_tags_are_ignored():
    assert extract_json("<think>maybe {\"x\": 1}?</think>\n" + GOOD)["packages"][0]["name"] == "pydantic"


def test_time_limit_and_cancel(vlog):
    import threading
    from structura_engine import RunStopped
    backend = ScriptedBackend([text("nope")] * 5)
    with pytest.raises(RunStopped):
        StructuraAgent(backend, time_limit=0, validation_logger=vlog).run("q", Packages)
    ev = threading.Event(); ev.set()
    with pytest.raises(RunStopped):
        StructuraAgent(ScriptedBackend([text(GOOD)]), validation_logger=vlog).run("q", Packages, cancel=ev)


def test_schema_echo_from_small_models_is_repaired(vlog):
    # Exactly what qwen3:1.7b returned on a real Mac: the answer tucked inside "properties".
    echo = json.dumps({"description": "x", "properties": {"packages": [{"name": "pydantic", "author": "S"}]},
                       "required": ["packages"]})
    res = StructuraAgent(ScriptedBackend([text(echo)]), validation_logger=vlog).run("q", Packages)
    assert res.attempts == 1 and res.output.packages[0].name == "pydantic"


def test_prompt_shows_example_and_can_hide_raw_schema():
    b = ScriptedBackend([text(GOOD)])
    StructuraAgent(b, schema_in_prompt=False).run("q", Packages)
    sys_prompt = b.requests[0]["system"]
    assert '"packages": [' in sys_prompt and "$defs" not in sys_prompt
