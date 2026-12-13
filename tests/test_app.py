"""Tests for the web app's server-side logic (no browser, no network)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402


def test_demo_packages_and_search_query(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "VLOG", app.ValidationLogger(tmp_path / "f.jsonl"))
    r = app.run_agent("Who wrote flask and numpy?", "Packages", "demo")
    assert r["ok"] and [p["name"] for p in r["output"]["packages"]] == ["flask", "numpy"]
    assert [f["stage"] for f in r["failures"]] == ["tool_input", "schema"]
    r = app.run_agent("recent advancements in AI", "SearchQuery", "demo")
    assert r["ok"] and r["attempts"] == 2


def test_ollama_not_running_gives_plain_steps(monkeypatch):
    monkeypatch.setattr(app, "OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens here
    r = app.run_agent("hi", "Packages", "qwen3:4b")
    assert not r["ok"] and "Ollama isn't running" in r["error"] and "ollama pull" in r["error"]


def test_ollama_model_not_downloaded(monkeypatch):
    monkeypatch.setattr(app, "ollama_status",
                        lambda: {"running": True, "models": ["qwen3:4b"], "default": "qwen3:4b"})
    r = app.run_agent("hi", "Packages", "llama3.2")
    assert not r["ok"] and "ollama pull llama3.2" in r["error"]


def test_page_file_exists():
    assert "Structura" in app.PAGE_PATH.read_text()


def test_person_profile_is_default_and_demo_fixes_a_mistake(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "VLOG", app.ValidationLogger(tmp_path / "f.jsonl"))
    assert next(iter(app.SCHEMAS)) == "PersonProfile"
    r = app.run_agent("Alex is a software engineer with 3 years of experience in Python and Java.",
                      "PersonProfile", "demo")
    assert r["ok"] and r["output"]["experience_years"] == 3 and r["attempts"] == 2


def test_cancel_stops_run(tmp_path, monkeypatch):
    import threading
    monkeypatch.setattr(app, "VLOG", app.ValidationLogger(tmp_path / "f.jsonl"))
    ev = threading.Event(); ev.set()
    r = app.run_agent("Alex is a chef", "PersonProfile", "demo", ev)
    assert not r["ok"] and r["stopped"]


def test_history_is_replayed_and_steps_show_only_this_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "VLOG", app.ValidationLogger(tmp_path / "f.jsonl"))
    hist = [{"q": "Sam is a nurse", "output": {"name": "Sam", "job_role": "Nurse",
                                                "experience_years": None, "skills": []}}]
    prompt = app.build_prompt("Alex is a chef", hist)
    assert [m["role"] for m in prompt] == ["user", "assistant", "user"]
    r = app.run_agent("Alex is a chef", "PersonProfile", "demo", None, hist)
    assert r["ok"] and r["steps"][0] == {"kind": "user", "text": "Alex is a chef"}
