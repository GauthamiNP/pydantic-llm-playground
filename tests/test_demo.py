"""Tests for the hosted demo: mock responses, the real engine, and the Streamlit page."""
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from demo.replay import PLAYGROUND, SCENARIOS, check_answer, run_scenario  # noqa: E402


# scenario: (valid in the end, attempts, stages of the failures), with 2 corrections allowed
EXPECTED = {
    "wrong-type": (True, 2, ["schema"]),
    "broken-rule": (True, 2, ["schema"]),
    "tool-call": (True, 2, ["tool_input", "schema"]),
    "not-json": (True, 3, ["parse", "truncated"]),
    "never-valid": (False, 3, ["schema"] * 3),
    "first-try": (True, 1, []),
}


def test_every_scenario_has_an_expectation():
    assert set(SCENARIOS) == set(EXPECTED)
    assert set(PLAYGROUND) == set(app.SCHEMAS)


@pytest.mark.parametrize("scenario_id", EXPECTED)
def test_scenario(scenario_id):
    ok, attempts, stages = EXPECTED[scenario_id]
    r = run_scenario(scenario_id)
    assert (r.ok, r.attempts, [f["stage"] for f in r.failures]) == (ok, attempts, stages)
    if ok:
        app.SCHEMAS[SCENARIOS[scenario_id]["schema"]]["model"].model_validate(r.output)
    else:
        assert r.output is None and "still invalid after 3 attempts" in r.error


@pytest.mark.parametrize("scenario_id", EXPECTED)
@pytest.mark.parametrize("max_retries", [0, 1, 3])
def test_scenarios_work_at_every_slider_setting(scenario_id, max_retries):
    r = run_scenario(scenario_id, max_retries)
    assert r.attempts <= max_retries + 1
    answers = [s for s in r.steps if s["kind"] == "answer"]
    assert len(answers) == r.attempts
    assert (answers[-1]["failure"] is None) == r.ok


def test_no_self_correction_means_no_output():
    r = run_scenario("wrong-type", max_retries=0)
    assert not r.ok and r.output is None and r.attempts == 1


def test_correction_message_names_the_field_and_problem():
    r = run_scenario("wrong-type")
    message = next(s["text"] for s in r.steps if s["kind"] == "correction")
    assert "experience_years: Input should be a valid integer" in message


@pytest.mark.parametrize("schema", list(PLAYGROUND))
def test_playground_starters(schema):
    for starter in PLAYGROUND[schema]["starters"]:
        r = check_answer(schema, starter["text"])
        assert r.ok, starter["label"]
        assert bool(r.failures) == (starter["label"] != "Valid answer"), starter["label"]


@pytest.mark.parametrize("answer", ["", "   ", "null", "[]", "[" * 4000, '{"name": "\\ud800"}', "<think>hm"])
def test_playground_survives_odd_answers(answer):
    r = check_answer("PersonProfile", answer)
    assert r.error or (r.ok and r.failures and r.steps[1]["failure"])


def test_demo_is_offline_and_writes_no_files(monkeypatch, tmp_path):
    def blocked(*a, **k):
        raise AssertionError("the demo must not open a network connection")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.chdir(tmp_path)
    log_before = app.LOG_PATH.stat().st_mtime_ns if app.LOG_PATH.exists() else None
    for scenario_id in SCENARIOS:
        run_scenario(scenario_id)
    assert not list(tmp_path.iterdir())
    assert (app.LOG_PATH.stat().st_mtime_ns if app.LOG_PATH.exists() else None) == log_before


def test_demo_does_not_need_the_openai_package():
    # demo/requirements.txt leaves it out, so importing it would break the hosted app.
    code = "import sys; sys.modules['openai'] = None; import demo.replay as r; assert r.run_scenario('wrong-type').ok"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)


# --- the page itself ---------------------------------------------------------
@pytest.fixture
def page():
    pytest.importorskip("streamlit", reason="pip install -r demo/requirements.txt")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    return at


def test_page_says_responses_are_mock_and_shows_a_fix(page):
    assert "mock responses" in page.info[0].value
    assert "Valid after 2 attempts, 1 issue fixed" in [s.value for s in page.success]


@pytest.mark.parametrize("scenario_id", EXPECTED)
def test_page_renders_every_scenario(page, scenario_id):
    page.selectbox(key="scenario").set_value(scenario_id).run()
    assert not page.exception


def test_page_without_corrections_shows_no_valid_output(page):
    page.slider(key="max_retries").set_value(0).run()
    assert not page.exception
    assert any("No valid output" in e.value for e in page.error)


def test_page_validates_an_edited_answer(page):
    box = page.text_area(key="answer_PersonProfile_0")
    box.set_value('{"name": "Dana", "experience_years": 5}')
    page.button[0].click().run()
    assert not page.exception
    assert "Your answer matches the schema" in [s.value for s in page.success]
    assert any('"Dana"' in c.value for c in page.code)


def test_page_rejects_a_bad_answer_and_shows_the_fix(page):
    page.text_area(key="answer_PersonProfile_0").set_value('{"name": "Dana", "experience_years": "five"}')
    page.button[0].click().run()
    assert not page.exception
    assert any(m.value == "**Mock model's fix**" for m in page.markdown)
    assert any("experience_years: Input should be a valid integer" in c.value for c in page.code)
    assert "Your answer matches the schema" not in [s.value for s in page.success]


@pytest.mark.parametrize("schema", list(PLAYGROUND))
def test_page_renders_every_schema(page, schema):
    page.selectbox(key="play_schema").set_value(schema)
    page.selectbox(key="view_schema").set_value(schema).run()
    assert not page.exception
