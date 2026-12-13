"""End-to-end tests of the Structura web server."""
import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "VLOG", app.ValidationLogger(tmp_path / "f.jsonl"))
    monkeypatch.setattr(app, "OLLAMA_HOST", "http://127.0.0.1:9")  # no Ollama in tests
    srv = app.make_server(range(18000, 18050))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_port
    srv.shutdown()
    srv.server_close()


def call(port, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET" if body is None else "POST", path,
              json.dumps(body) if body is not None else None,
              {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    raw = r.read()
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, raw.decode()


def test_page_and_config(server):
    st, page = call(server, "/")
    assert st == 200 and "Structura" in page
    st, cfg = call(server, "/api/config")
    assert st == 200 and [s["id"] for s in cfg["schemas"]][0] == "PersonProfile"
    assert "ChatReply" not in [s["id"] for s in cfg["schemas"]]
    assert cfg["ollama_running"] is False
    assert cfg["models"] == [{"id": "qwen3:4b", "label": "qwen3:4b", "needs_setup": True}]


def test_model_menu_lists_only_ollama_models(monkeypatch):
    monkeypatch.setattr(app, "ollama_status", lambda: {"running": True, "models": ["qwen3:1.7b", "qwen3:4b"]})
    cfg = app.model_choices()
    assert [m["id"] for m in cfg["models"]] == ["qwen3:1.7b", "qwen3:4b"] and cfg["default"] == "qwen3:4b"


def test_person_profile_and_packages(server):
    st, d = call(server, "/api/run", {
        "message": "Extract information from this text: Alex is a software engineer with "
                   "3 years of experience in Python and Java.",
        "schema": "PersonProfile", "model": "demo"})
    assert st == 200 and d["ok"]
    assert d["output"] == {"name": "Alex", "job_role": "Software Engineer",
                           "experience_years": 3, "skills": ["Python", "Java"]}
    assert d["attempts"] == 2 and [f["stage"] for f in d["failures"]] == ["schema"]
    st, d = call(server, "/api/run", {"message": "flask and numpy", "schema": "Packages", "model": "demo"})
    assert d["ok"] and d["tool_calls"] == 3
    assert call(server, "/api/run", {"message": "x", "schema": "Nope"})[1]["ok"] is False
    assert call(server, "/api/run", {"message": "  "})[1]["ok"] is False


def test_ollama_not_running_is_explained(server):
    d = call(server, "/api/run", {"message": "hi", "model": "qwen3:1.7b"})[1]
    assert not d["ok"] and "Ollama isn't running" in d["error"]


def test_other_websites_cannot_post(server):
    st, _ = call(server, "/api/run", {"message": "hi"}, {"Origin": "https://evil.example"})
    assert st == 403
