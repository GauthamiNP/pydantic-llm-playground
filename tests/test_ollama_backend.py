"""Ollama backend tests. Uses the real openai package with a mocked HTTP transport,
so request building and response parsing go through the SDK, with no network."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "schemas"))

openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx2")

from models import LookupArgs, PackageInfo, Packages  # noqa: E402

from structura_engine import StructuraAgent, ValidationLogger, tool  # noqa: E402
from structura_engine.ollama_backend import ChatCompletionsBackend, to_chat_messages  # noqa: E402

GOOD = '{"packages": [{"name": "pydantic", "author": "Samuel Colvin"}]}'


@tool(output_model=PackageInfo)
def lookup_package(args: LookupArgs) -> dict:
    """Look up a package."""
    return {"name": "pydantic", "author": "Samuel Colvin", "first_release": "2017-05-03"}


def completion(content=None, tool_calls=None, finish="stop", refusal=None):
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "qwen3:4b",
        "choices": [{
            "index": 0, "finish_reason": finish,
            "message": {"role": "assistant", "content": content, "refusal": refusal,
                        "tool_calls": tool_calls},
        }],
    }


def tc(id, name, args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


def make_backend(replies):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=replies.pop(0))

    client = openai.OpenAI(
        api_key="test", base_url="https://api.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return ChatCompletionsBackend("qwen3:4b", client=client), requests


def test_full_loop_with_tool_errors_and_retry(tmp_path):
    backend, requests = make_backend([
        completion(tool_calls=[tc("c1", "lookup_package", '{"nam": "x"}')], finish="tool_calls"),
        completion(tool_calls=[tc("c2", "lookup_package", '{"name": "pydantic"}')], finish="tool_calls"),
        completion('{"packages": [{"name": "Pydantic", "author": "S"}]}'),
        completion(GOOD),
    ])
    vlog = ValidationLogger(tmp_path / "f.jsonl")
    res = StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog).run("q", Packages)

    assert res.output.packages[0].name == "pydantic" and res.attempts == 2 and res.tool_calls == 2
    stages = [json.loads(l)["stage"] for l in vlog.path.read_text().splitlines()]
    assert stages == ["tool_input", "schema"]

    first = requests[0]
    assert first["model"] == "qwen3:4b"
    assert first["messages"][0]["role"] == "system"
    assert first["tools"][0]["function"]["name"] == "lookup_package"
    assert first["response_format"]["type"] == "json_schema"
    assert first["response_format"]["json_schema"]["name"] == "Packages"

    # history was translated: assistant tool_calls then role=tool results
    msgs = requests[2]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert msgs[3]["content"].startswith("ERROR: Invalid arguments")
    assert json.loads(msgs[5]["content"])["first_release"] == "2017-05-03"
    # re-ask goes back as a user message
    assert requests[3]["messages"][-1]["role"] == "user"
    assert "lowercase" in requests[3]["messages"][-1]["content"]


def test_invalid_json_arguments_become_tool_input_error(tmp_path):
    backend, requests = make_backend([
        completion(tool_calls=[tc("c1", "lookup_package", '{"name": ')], finish="tool_calls"),
        completion(GOOD),
    ])
    vlog = ValidationLogger(tmp_path / "f.jsonl")
    StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog).run("q", Packages)
    rec = json.loads(vlog.path.read_text().splitlines()[0])
    assert rec["stage"] == "tool_input" and rec["errors"][0]["type"] == "json_invalid"


def test_length_and_refusal_mapping():
    from structura_engine import ModelRefusal
    backend, _ = make_backend([completion('{"packages": [', finish="length"), completion(GOOD)])
    assert StructuraAgent(backend).run("q", Packages).attempts == 2

    backend, _ = make_backend([completion(None, refusal="I can't help with that")])
    with pytest.raises(ModelRefusal):
        StructuraAgent(backend).run("q", Packages)


def test_message_translation_plain_text():
    out = to_chat_messages("sys", [{"role": "user", "content": "hi"},
                                     {"role": "assistant", "content": [{"type": "text", "text": "x"}]}])
    assert out == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"},
                   {"role": "assistant", "content": "x"}]


def test_ollama_backend_uses_max_tokens_and_prompt_schema():
    from structura_engine import OllamaBackend
    requests = []

    def handler(request):
        requests.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json=completion(GOOD))

    client = openai.OpenAI(
        api_key="ollama", base_url="http://localhost:11434/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0,
    )
    backend = OllamaBackend(client=client, capabilities=["completion", "tools", "thinking"])
    res = StructuraAgent(backend).run("q", Packages)
    assert res.attempts == 1
    url, body = requests[0]
    assert url.startswith("http://localhost:11434/v1/chat/completions")
    assert body["model"] == "qwen3:4b" and body["max_tokens"] == 1024
    assert "max_completion_tokens" not in body
    assert body["response_format"]["type"] == "json_schema"   # Ollama constrains the shape
    assert body["reasoning_effort"] == "none"  # thinking switched off


def test_ollama_falls_back_when_response_format_rejected_and_skips_it_with_tools():
    from structura_engine import OllamaBackend
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "unsupported"}})
        return httpx.Response(200, json=completion(GOOD))

    client = openai.OpenAI(api_key="ollama", base_url="http://localhost:11434/v1",
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
    backend = OllamaBackend(client=client, capabilities=["completion", "tools"])
    assert StructuraAgent(backend).run("q", Packages).attempts == 1
    assert "response_format" in seen[0] and "response_format" not in seen[1]
    assert backend.native_schema is False

    seen.clear()
    backend = OllamaBackend(client=client, capabilities=["completion", "tools"])
    StructuraAgent(backend, tools=[lookup_package]).run("q", Packages)
    assert "response_format" not in seen[0]


def test_ollama_backend_leaves_non_thinking_models_alone():
    from structura_engine import OllamaBackend
    b = OllamaBackend(client=object(), capabilities=["completion"])
    assert b.reasoning_effort is None and not b.supports_tools
    b = OllamaBackend(client=object(), capabilities=["completion", "thinking"], think=True)
    assert b.reasoning_effort is None
