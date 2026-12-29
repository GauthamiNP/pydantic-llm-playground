"""Tests for the hosted demo: mock responses, the real engine, and the Streamlit page."""
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from demo.replay import MODEL, RECORDINGS, demo_config, run_turn  # noqa: E402

BY_ID = {r["id"]: r for r in RECORDINGS}

# recording: (valid in the end, attempts, stages of the failures)
EXPECTED = {
    "wrong-type": (True, 2, ["schema"]),
    "broken-rule": (True, 2, ["schema"]),
    "impossible-date": (True, 2, ["schema"]),
    "tool-call": (True, 2, ["tool_input", "schema"]),
    "tool-first-try": (True, 1, []),
    "not-json": (True, 3, ["parse", "truncated"]),
    "never-valid": (False, None, ["schema"] * 3),
    "first-try": (True, 1, []),
}


def ask(recording_id):
    r = BY_ID[recording_id]
    return run_turn({"schema": r["schema"], "message": r["prompt"]})


def test_every_recording_has_an_expectation():
    assert set(BY_ID) == set(EXPECTED) and len(BY_ID) == len(RECORDINGS)


@pytest.mark.parametrize("recording_id", EXPECTED)
def test_recording(recording_id):
    ok, attempts, stages = EXPECTED[recording_id]
    r = ask(recording_id)
    assert (r["ok"], r.get("attempts"), [f["stage"] for f in r["failures"]]) == (ok, attempts, stages)
    if ok:
        app.SCHEMAS[r["schema"]]["model"].model_validate(r["output"])
    else:
        assert "output" not in r and "still invalid after 3 attempts" in r["error"]
    json.dumps(r)  # it is sent to the page as JSON


def test_correction_message_names_the_field_and_problem():
    corrections = [s["text"] for s in ask("wrong-type")["steps"][1:] if s["kind"] == "user"]
    assert len(corrections) == 1 and "experience_years: Input should be a valid integer" in corrections[0]


def test_every_example_on_the_page_has_a_prepared_answer():
    cfg = demo_config()
    assert [s["id"] for s in cfg["schemas"]] == list(app.SCHEMAS)
    for s in cfg["schemas"]:
        assert s["examples"]
        for example in s["examples"]:
            assert "stopped" not in run_turn({"schema": s["id"], "message": example})


def test_small_typing_differences_still_match():
    r = run_turn({"schema": "PersonProfile", "message": "  maria lopez is a  nurse\n"})
    assert r["ok"] and r["output"]["name"] == "Maria Lopez"


@pytest.mark.parametrize("body", [
    {"schema": "PersonProfile", "message": "Dana is a pilot"},
    {"schema": "Nope", "message": "hi"},
    {"schema": None, "message": None},
    {},
])
def test_other_prompts_are_explained_not_faked(body):
    r = run_turn(body)
    assert not r["ok"] and "output" not in r and "only answer the prepared examples" in r["error"]


def test_page_is_told_the_replies_are_mock():
    cfg = demo_config()
    assert "mock" in cfg["status_text"] and "mock" in cfg["hint"] and "Mock" in MODEL
    page = app.PAGE_PATH.read_text()
    assert "cfg.status_text" in page and "cfg?.hint" in page


def test_local_app_does_not_use_the_demo_labels():
    assert not {"status_text", "hint"} & set(app.app_config())


def test_demo_is_offline_and_writes_no_files(monkeypatch, tmp_path):
    def blocked(*a, **k):
        raise AssertionError("the demo must not open a network connection")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.chdir(tmp_path)
    log_before = app.LOG_PATH.stat().st_mtime_ns if app.LOG_PATH.exists() else None
    for recording_id in BY_ID:
        ask(recording_id)
    assert not list(tmp_path.iterdir())
    assert (app.LOG_PATH.stat().st_mtime_ns if app.LOG_PATH.exists() else None) == log_before


def test_demo_does_not_need_the_openai_package():
    # demo/requirements.txt leaves it out, so importing it would break the hosted app.
    code = "import sys; sys.modules['openai'] = None; import demo.replay as r; assert r.replay(r.RECORDINGS[0])['ok']"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)


# --- the page itself ---------------------------------------------------------
APP = str(ROOT / "demo" / "streamlit_app.py")


@pytest.fixture
def new_page():
    pytest.importorskip("streamlit", reason="pip install -r demo/requirements.txt")
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=30)


def test_streamlit_page_runs(new_page):
    assert not new_page.run().exception


def test_served_page_is_the_local_page_plus_the_bridge(new_page):
    import runpy
    built = runpy.run_path(APP)["build_page"]()
    bridge = (ROOT / "demo" / "bridge.js").read_text()
    assert bridge in built and built.index(bridge) < built.index("loadConfig()")
    local = app.PAGE_PATH.read_text()
    head, rest = local.split("</head>", 1)
    assert built.startswith(head) and built.endswith(rest)
