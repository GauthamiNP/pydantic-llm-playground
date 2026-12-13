"""Structura: turn text into data that is guaranteed to match a Pydantic schema.

Run it with:

    python3 app.py

It opens http://127.0.0.1:8000 in your browser: type text on the left, see the
validated output on the right (Formatted / JSON / Checks / Schema). Every answer
is validated with Pydantic and retried if it fails; failures are logged to
validation_failures.jsonl. Nothing else is saved.

Uses only the Python standard library for the web server (no Flask needed).
Press Ctrl+C in the Terminal to stop it.
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "schemas"))

from models import Packages, PersonProfile, SearchQuery  # noqa: E402
from run_example import lookup_package  # noqa: E402

from structura_engine import (  # noqa: E402
    MaxRetriesExceeded,
    ModelRefusal,
    RunStopped,
    StructuraAgent,
    ValidationLogger,
)

LOG_PATH = ROOT / "validation_failures.jsonl"
PAGE_PATH = ROOT / "web" / "index.html"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
OLLAMA_DEFAULT = os.environ.get("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_CALL_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "90"))  # seconds per model reply
RUN_TIME_LIMIT = 150.0  # seconds for a whole answer, retries included
RUNNING: dict[str, threading.Event] = {}  # run_id -> cancel flag
VLOG = ValidationLogger(LOG_PATH)

SCHEMAS = {
    "PersonProfile": {
        "model": PersonProfile,
        "label": "Person profile",
        "tools": [],
        "system": "You extract facts about a person from the user's text. Use only what "
                  "the text says; leave a field empty (or null) if it isn't mentioned.",
        "examples": [
            "Extract information from this text: Alex is a software engineer with 3 years "
            "of experience in Python and Java.",
            "Priya Nair has worked as a data analyst for 6 years. She knows SQL, Tableau and Excel.",
        ],
    },
    "Packages": {
        "model": Packages,
        "label": "Python packages",
        "tools": [lookup_package],
        "system": "You answer questions about Python packages. Use the lookup_package "
                  "tool to confirm each package's author before answering.",
        "examples": ["Who wrote pydantic and fastapi?", "Tell me about flask, requests and numpy"],
    },
    "SearchQuery": {
        "model": SearchQuery,
        "label": "Search query",
        "tools": [],
        "system": "You're a query understanding system for a search engine. "
                  "Today's date is {today}.",
        "examples": ["recent advancements in AI", "papers about protein folding from the last 2 years"],
    },
}


# ------------------------------------------------------------------------ backends
def ollama_status() -> dict:
    """Is Ollama running, and which models has the user downloaded?"""
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=1.5) as r:
            data = json.loads(r.read())
        models = sorted(m["name"] for m in data.get("models", []))
        return {"running": True, "models": models, "default": OLLAMA_DEFAULT}
    except (urllib.error.URLError, OSError, ValueError):
        return {"running": False, "models": [], "default": OLLAMA_DEFAULT}


def _installed(model: str, installed: list[str]) -> bool:
    return model in installed or f"{model}:latest" in installed


def make_backend(model: str):
    """An OllamaBackend for a model the user has downloaded, or a plain-language error."""
    model = model.removeprefix("ollama:") or OLLAMA_DEFAULT
    st = ollama_status()
    if not st["running"]:
        raise UserFacingError(
            "Ollama isn't running.\n\n"
            "1. Open the Ollama app (it's in your Applications folder). "
            "A small llama icon appears in the menu bar.\n"
            f"2. In Terminal, run:  ollama pull {OLLAMA_DEFAULT}\n"
            "3. Come back here and send your message again."
        )
    if not _installed(model, st["models"]):
        raise UserFacingError(
            f"The model {model} isn't downloaded yet.\n\n"
            f"In Terminal, run:  ollama pull {model}\n"
            "then send your message again (the download is a few GB, once)."
        )
    from structura_engine import OllamaBackend
    return OllamaBackend(model, base_url=f"{OLLAMA_HOST}/v1", timeout=OLLAMA_CALL_TIMEOUT)


class UserFacingError(Exception):
    """A problem with a plain-language explanation for the page."""


def _block_to_dict(b):
    if isinstance(b, dict):
        return b
    if hasattr(b, "model_dump"):
        return b.model_dump(mode="json", exclude_none=True)
    return {"type": getattr(b, "type", "unknown")}


def simplify_messages(messages: list[dict]) -> list[dict]:
    """Turn the conversation into a list of readable steps for the page."""
    steps = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            steps.append({"kind": "user" if m["role"] == "user" else "answer", "text": content})
            continue
        for b in map(_block_to_dict, content):
            t = b.get("type")
            if t == "text" and b.get("text"):
                steps.append({"kind": "answer" if m["role"] == "assistant" else "user", "text": b["text"]})
            elif t == "tool_use":
                steps.append({"kind": "tool_call", "name": b.get("name"), "input": b.get("input")})
            elif t == "tool_result":
                c = b.get("content")
                steps.append({
                    "kind": "tool_error" if b.get("is_error") else "tool_result",
                    "text": c if isinstance(c, str) else json.dumps(c, default=str),
                })
    return steps


def build_prompt(question: str, history: list | None) -> str | list[dict]:
    """Earlier turns of the conversation, so the model remembers the conversation.

    Past answers are replayed as the JSON the model gave, which keeps small
    models answering in the same format. Only the last 10 turns are kept.
    """
    if not history:
        return question
    messages: list[dict] = []
    for turn in history[-10:]:
        if not isinstance(turn, dict):
            continue
        q, out = str(turn.get("q", ""))[:4000], turn.get("output")
        if not q or out is None:
            continue
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": json.dumps(out)[:4000]}]})
    messages.append({"role": "user", "content": question})
    return messages


def run_agent(question: str, schema: str, model: str,
              cancel: threading.Event | None = None, history: list | None = None) -> dict:
    cfg = SCHEMAS[schema]
    skip = 0
    try:
        backend = make_backend(model)
        tools = cfg["tools"]
        note = None
        if tools and not getattr(backend, "supports_tools", True):
            tools, note = [], "This model can't use tools, so the lookup step was skipped."
        agent = StructuraAgent(
            backend,
            tools=tools,
            system=cfg["system"].format(today=datetime.date.today()),
            validation_logger=VLOG,
            max_retries=2,
            max_tool_rounds=4,
            time_limit=RUN_TIME_LIMIT,
            schema_in_prompt=False,   # small models copy raw schemas; they get a filled-in example instead
        )
        prompt = build_prompt(question, history)
        skip = len(prompt) - 1 if isinstance(prompt, list) else 0  # show only this turn's steps
        res = agent.run(prompt, cfg["model"], cancel=cancel)
        return {
            "ok": True,
            "output": res.output.model_dump(mode="json"),
            "attempts": res.attempts,
            "tool_calls": res.tool_calls,
            "failures": res.failures,
            "steps": simplify_messages(res.messages[skip:]),
            "note": note,
        }
    except UserFacingError as e:
        return {"ok": False, "error": str(e), "failures": [], "steps": []}
    except RunStopped as e:
        stopped = cancel is not None and cancel.is_set()
        msg = "Stopped." if stopped else str(e)
        if not stopped:
            msg += (" Local models can be slow on a laptop. Try a smaller one: in Terminal run "
                    "ollama pull qwen3:1.7b, then pick it from the model menu.")
        return {"ok": False, "stopped": stopped, "error": msg,
                "failures": e.failures, "steps": simplify_messages(e.messages[skip:])}
    except MaxRetriesExceeded as e:
        return {"ok": False, "error": f"The model never gave a valid answer. {e}",
                "failures": e.failures, "steps": simplify_messages(e.messages[skip:])}
    except ModelRefusal as e:
        return {"ok": False, "error": f"The model declined: {e}", "failures": [], "steps": []}
    except Exception as e:  # noqa: BLE001 - show any problem on the page
        msg = f"{type(e).__name__}: {e}"
        low = msg.lower()
        if "timeout" in low or "timed out" in low:
            msg = (f"The model took longer than {OLLAMA_CALL_TIMEOUT:.0f} seconds for one reply, so I stopped it.\n\n"
                   "Try a smaller, faster model: in Terminal run  ollama pull qwen3:1.7b  "
                   "and pick it from the model menu. Closing other apps also helps.")
        elif "connect" in low:
            msg += "\n\nIs the Ollama app still open? Check for the llama icon in the menu bar."
        traceback.print_exc()
        return {"ok": False, "error": msg, "failures": [], "steps": []}


def model_choices() -> dict:
    """The Ollama models downloaded on this computer, for the picker."""
    st = ollama_status()
    local = st["models"] if st["running"] else []
    choices = [{"id": m, "label": m} for m in local]
    if not choices:  # nothing yet: show the suggested model so the page can explain the setup
        choices = [{"id": OLLAMA_DEFAULT, "label": OLLAMA_DEFAULT, "needs_setup": True}]
    default = OLLAMA_DEFAULT if OLLAMA_DEFAULT in local else choices[0]["id"]
    return {"models": choices, "default": default}


# ----------------------------------------------------------------------- web API
def app_config() -> dict:
    """Models and output schemas for the page's pickers."""
    st = ollama_status()
    schemas = [
        {"id": k, "label": v["label"], "examples": v["examples"],
         "json_schema": v["model"].model_json_schema()}
        for k, v in SCHEMAS.items()
    ]
    return {**model_choices(), "schemas": schemas, "ollama_running": st["running"]}


def run_turn(body: dict, cancel: threading.Event) -> dict:
    """One turn: run the agent and return the validated output plus how it got there.

    Nothing is saved; the page keeps the conversation and sends recent turns back as history.
    """
    question = str(body.get("message", "")).strip()[:8000]
    if not question:
        return {"ok": False, "error": "Type a prompt first.", "failures": [], "steps": []}
    schema = str(body.get("schema") or next(iter(SCHEMAS)))
    if schema not in SCHEMAS:
        return {"ok": False, "error": f"Unknown schema {schema!r}.", "failures": [], "steps": []}
    model = str(body.get("model") or OLLAMA_DEFAULT)
    history = body.get("history") if isinstance(body.get("history"), list) else None
    started = time.monotonic()
    r = run_agent(question, schema, model, cancel, history)
    r["elapsed"] = round(time.monotonic() - started, 2)
    r["schema"] = schema
    r["model"] = model
    return r



class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, default=str).encode(), "application/json")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length > 2_000_000:
            raise ValueError("request too large")
        data = json.loads(self.rfile.read(length) or b"{}")
        return data if isinstance(data, dict) else {}

    def _same_origin(self) -> bool:
        # Blocks other websites from posting to this local app.
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host', '')}"

    def do_GET(self):
        p = urlparse(self.path).path
        if p in ("/", "/index.html"):
            return self._send(200, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        if p == "/api/config":
            return self._json(app_config())
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if not self._same_origin():
            return self._json({"error": "Blocked."}, 403)
        p = urlparse(self.path).path
        try:
            body = self._body()
        except ValueError:
            return self._json({"error": "Bad request."}, 400)
        if p == "/api/run":
            run_id = str(body.get("run_id", ""))[:64]
            cancel = threading.Event()
            if run_id:
                RUNNING[run_id] = cancel
            try:
                return self._json(run_turn(body, cancel))
            finally:
                RUNNING.pop(run_id, None)
        if p == "/api/cancel":
            ev = RUNNING.get(str(body.get("run_id", "")))
            if ev:
                ev.set()
            return self._json({"cancelled": bool(ev)})
        self._json({"error": "not found"}, 404)

    def log_message(self, fmt, *args):  # keep Terminal quiet
        pass


def make_server(port_range=range(8000, 8011)) -> ThreadingHTTPServer:
    for port in port_range:
        try:
            return ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            continue
    sys.exit("Couldn't find a free port between 8000 and 8010.")


def main():
    server = make_server()
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"\n  Structura is running at {url}")
    print("  Your browser should open by itself. If not, copy that address into it.")
    print("  Press Ctrl+C here to stop.\n")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
