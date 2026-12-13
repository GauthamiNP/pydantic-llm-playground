"""Ollama backend: free models running on your own computer.

Ollama speaks the Chat Completions format, so this talks to it through the
``openai`` Python package pointed at Ollama's local address (no OpenAI account
or key involved).

The agent keeps its conversation in one neutral format (content
blocks: text / tool_use / tool_result). This backend translates that history
into Chat Completions messages on each call and translates the reply back, so
the agent, tools, retries and logging work unchanged.
"""
from __future__ import annotations

import json
from typing import Any

from .llm import LLMResponse, ToolCall

_FINISH_TO_STOP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def _block(b: Any) -> dict:
    """SDK objects or dicts -> dict."""
    if isinstance(b, dict):
        return b
    if hasattr(b, "model_dump"):
        return b.model_dump()
    return dict(vars(b))


def to_chat_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        blocks = [_block(b) for b in content]
        if role == "assistant":
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": b["input"] if isinstance(b["input"], str)
                        else json.dumps(b["input"]),
                    },
                }
                for b in blocks if b.get("type") == "tool_use"
            ]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:  # user: tool results become role=tool messages, text stays user
            texts = []
            for b in blocks:
                if b.get("type") == "tool_result":
                    c = b.get("content", "")
                    if not isinstance(c, str):
                        c = json.dumps(c, default=str)
                    if b.get("is_error"):
                        c = "ERROR: " + c
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": c})
                elif b.get("type") == "text":
                    texts.append(b["text"])
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def to_chat_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


class ChatCompletionsBackend:
    """The Chat Completions request/response handling that OllamaBackend builds on.

    * ``native_schema=True`` sends the Pydantic schema as
      ``response_format={"type": "json_schema", ...}``. ``strict`` is off by
      default because OpenAI's strict mode needs every field required and no
      defaults, which ordinary Pydantic models don't meet; Pydantic validation
      plus the retry loop covers the gap.
    * ``reasoning_effort`` is passed only if you set it.
    """

    def __init__(
        self,
        model: str,
        *,
        max_completion_tokens: int = 16000,
        reasoning_effort: str | None = None,
        native_schema: bool = True,
        strict_schema: bool = False,
        token_param: str = "max_completion_tokens",
        client: Any = None,
    ):
        if client is None:
            import openai  # lazy import: only needed when this backend is used

            client = openai.OpenAI()
        self.client = client
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.native_schema = native_schema
        self.strict_schema = strict_schema
        self.token_param = token_param

    def complete(self, *, system, messages, tools, output_schema) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=to_chat_messages(system, messages),
        )
        kwargs[self.token_param] = self.max_completion_tokens
        if tools:
            kwargs["tools"] = to_chat_tools(tools)
        if self.native_schema and output_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": str(output_schema.get("title", "response"))[:64],
                    "schema": output_schema,
                    "strict": self.strict_schema,
                },
            }
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message

        text = msg.content or ""
        calls: list[ToolCall] = []
        raw: list[dict] = [{"type": "text", "text": text}] if text else []
        for tc in msg.tool_calls or []:
            try:
                args: Any = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = tc.function.arguments  # let Pydantic report it as tool_input error
            calls.append(ToolCall(id=tc.id, name=tc.function.name, input=args))
            raw.append({"type": "tool_use", "id": tc.id, "name": tc.function.name, "input": args})

        refusal = getattr(msg, "refusal", None)
        stop = "refusal" if refusal else _FINISH_TO_STOP.get(choice.finish_reason, choice.finish_reason)
        return LLMResponse(
            stop_reason=stop,
            text=text,
            tool_calls=calls,
            raw_content=raw,
            refusal_details=refusal,
        )


OLLAMA_URL = "http://localhost:11434/v1"


def ollama_capabilities(model: str, base_url: str = OLLAMA_URL, timeout: float = 3.0) -> list[str]:
    """Ask Ollama what a model can do, e.g. ["completion", "tools", "thinking"].

    Returns [] if Ollama can't be reached or doesn't say.
    """
    import urllib.request

    host = base_url.rstrip("/").removesuffix("/v1")
    req = urllib.request.Request(
        f"{host}/api/show",
        data=json.dumps({"model": model}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return list(json.loads(r.read()).get("capabilities") or [])
    except Exception:  # noqa: BLE001 - capabilities are a nice-to-have
        return []


class OllamaBackend(ChatCompletionsBackend):
    """A free model running on your own computer through Ollama.

    Ollama speaks the OpenAI Chat Completions format, so this reuses
    ChatCompletionsBackend with Ollama's address. Small local models make more schema
    mistakes than hosted ones, which is exactly what the validate-and-retry
    loop is for. With ``native_schema=True`` (the default) the schema is also
    sent as ``response_format`` so Ollama constrains the reply to that shape;
    if Ollama rejects it, this backend quietly falls back to prompt-only.
    The constraint is skipped on turns that offer tools, so tool calls still work.

    ``think=False`` (the default) turns off "thinking" on models that have it
    (such as qwen3), which makes replies many times faster on a laptop.
    ``timeout`` is per model call, in seconds.
    """

    def __init__(
        self,
        model: str = "qwen3:4b",
        *,
        base_url: str = OLLAMA_URL,
        max_tokens: int = 1024,
        native_schema: bool = True,
        think: bool = False,
        capabilities: list[str] | None = None,
        client: Any = None,
        timeout: float = 90.0,
    ):
        if client is None:
            import openai

            client = openai.OpenAI(base_url=base_url, api_key="ollama", timeout=timeout, max_retries=0)
        if capabilities is None:
            capabilities = ollama_capabilities(model, base_url)
        self.capabilities = capabilities
        # "none" asks Ollama to switch thinking off; only send it to models that think.
        effort = "none" if (not think and "thinking" in capabilities) else None
        super().__init__(
            model,
            max_completion_tokens=max_tokens,
            native_schema=native_schema,
            reasoning_effort=effort,
            token_param="max_tokens",  # the only limit Ollama documents
            client=client,
        )

    def complete(self, *, system, messages, tools, output_schema) -> LLMResponse:
        kw = dict(system=system, messages=messages, tools=tools)
        if tools or not self.native_schema:
            return super().complete(**kw, output_schema=None)
        try:
            return super().complete(**kw, output_schema=output_schema)
        except Exception as err:  # noqa: BLE001
            # An older Ollama may not accept response_format: use the prompt alone from now on.
            if getattr(err, "status_code", None) == 400:
                self.native_schema = False
                return super().complete(**kw, output_schema=None)
            raise

    @property
    def supports_tools(self) -> bool:
        # If Ollama didn't tell us, assume yes and let the call report otherwise.
        return not self.capabilities or "tools" in self.capabilities
