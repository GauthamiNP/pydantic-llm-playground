"""The Structura agent loop.

    user prompt
      -> model (may call tools; tool args + tool results validated by Pydantic)
      -> final answer text -> extract JSON -> validate with response_model
      -> on failure: log it, tell the model exactly what was wrong, retry
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Generic, Sequence, TypeVar

from pydantic import BaseModel, ValidationError

from . import logging_utils as lu
from .errors import JSONExtractionError, MaxRetriesExceeded, ModelRefusal, RunStopped
from .llm import LLMBackend, LLMResponse, ToolCall
from .parsing import example_from_schema, extract_json, repair_schema_echo
from .tools import Tool

T = TypeVar("T", bound=BaseModel)

DEFAULT_SYSTEM = "You are a precise assistant that returns data in an exact format."

SCHEMA_INSTRUCTIONS = """\
When you have the final answer, reply with ONLY a JSON object (no prose, no
markdown fences) shaped exactly like this example, with the <...> parts and
choices replaced by your real values:

{example}"""

SCHEMA_DETAILS = """

The full rules are in this JSON Schema. Do not copy the schema itself; return
an object like the example above.

{schema}"""

REASK = """\
Your previous answer could not be accepted.

Problem ({stage}):
{errors}

Return a corrected answer as ONLY a JSON object shaped like this example:
{example}"""


@dataclass
class AgentResult(Generic[T]):
    output: T
    run_id: str
    attempts: int                     # final-answer attempts (1 = first try worked)
    tool_calls: int
    failures: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)


def _format_errors(err: Exception) -> str:
    lines = []
    for e in lu.summarize_error(err):
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        lines.append(f"- {loc}: {e['msg']}")
    return "\n".join(lines)


class StructuraAgent:
    def __init__(
        self,
        backend: LLMBackend,
        *,
        tools: Sequence[Tool] = (),
        system: str = DEFAULT_SYSTEM,
        max_retries: int = 3,
        max_tool_rounds: int = 10,
        validation_logger: lu.ValidationLogger | None = None,
        raise_on_tool_output_error: bool = False,
        time_limit: float | None = None,
        schema_in_prompt: bool = True,
    ):
        self.backend = backend
        self.tools = {t.name: t for t in tools}
        self.system = system
        self.max_retries = max_retries
        self.max_tool_rounds = max_tool_rounds
        self.vlog = validation_logger or lu.ValidationLogger()
        self.raise_on_tool_output_error = raise_on_tool_output_error
        self.time_limit = time_limit  # seconds for a whole run; None = no limit
        # Small local models sometimes copy a raw JSON schema instead of filling it in;
        # set False to show them only the filled-in example.
        self.schema_in_prompt = schema_in_prompt

    # ------------------------------------------------------------------ public
    def run(
        self,
        prompt: str | list[dict],
        response_model: type[T],
        *,
        cancel: threading.Event | None = None,
    ) -> AgentResult[T]:
        """Run until the model gives a valid ``response_model``.

        Stops early with ``RunStopped`` if ``time_limit`` passes or ``cancel``
        is set (both are checked before each model call).
        """
        run_id = uuid.uuid4().hex[:12]
        started = time.monotonic()
        schema = response_model.model_json_schema()
        example = json.dumps(example_from_schema(schema), indent=2, ensure_ascii=False)
        system = self.system + "\n\n" + SCHEMA_INSTRUCTIONS.format(example=example)
        if self.schema_in_prompt:
            system += SCHEMA_DETAILS.format(schema=json.dumps(schema, indent=2))
        messages: list[dict] = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        )
        tool_specs = [t.spec() for t in self.tools.values()]

        failures: list[dict] = []
        attempt = 1
        tool_rounds = 0
        n_tool_calls = 0

        while True:
            if cancel is not None and cancel.is_set():
                raise RunStopped("Stopped before a valid answer.", failures, messages)
            if self.time_limit is not None and time.monotonic() - started > self.time_limit:
                raise RunStopped(
                    f"Gave up after {self.time_limit:.0f} seconds without a valid answer.",
                    failures, messages,
                )
            resp = self.backend.complete(
                system=system, messages=messages, tools=tool_specs, output_schema=schema
            )
            messages.append({"role": "assistant", "content": resp.raw_content})

            if resp.stop_reason == "refusal":
                err = ModelRefusal(f"Model refused: {resp.refusal_details}")
                failures.append(self._log(run_id, lu.REFUSAL, attempt, response_model, err, resp.text))
                raise err

            if resp.tool_calls:
                tool_rounds += 1
                n_tool_calls += len(resp.tool_calls)
                if tool_rounds > self.max_tool_rounds:
                    raise MaxRetriesExceeded(
                        f"Exceeded {self.max_tool_rounds} tool rounds", failures, messages
                    )
                results = [self._run_tool(run_id, attempt, c, failures) for c in resp.tool_calls]
                messages.append({"role": "user", "content": results})
                continue

            try:
                if resp.stop_reason == "max_tokens":
                    raise JSONExtractionError(
                        "Answer was cut off by the token limit. Return a shorter JSON object."
                    )
                data = repair_schema_echo(extract_json(resp.text), schema)
                output = response_model.model_validate(data)
            except (JSONExtractionError, ValidationError) as err:
                stage = (
                    lu.TRUNCATED if resp.stop_reason == "max_tokens"
                    else lu.SCHEMA if isinstance(err, ValidationError)
                    else lu.PARSE
                )
                failures.append(self._log(run_id, stage, attempt, response_model, err, resp.text))
                if attempt > self.max_retries:
                    raise MaxRetriesExceeded(
                        f"{response_model.__name__} still invalid after {attempt} attempts",
                        failures,
                        messages,
                    ) from err
                attempt += 1
                messages.append(
                    {"role": "user", "content": REASK.format(stage=stage, errors=_format_errors(err), example=example)}
                )
                continue

            return AgentResult(
                output=output,
                run_id=run_id,
                attempts=attempt,
                tool_calls=n_tool_calls,
                failures=failures,
                messages=messages,
            )

    # ----------------------------------------------------------------- helpers
    def _log(self, run_id, stage, attempt, target, err, raw) -> dict:
        name = target if isinstance(target, str) else getattr(target, "__name__", str(target))
        return self.vlog.log(run_id=run_id, stage=stage, attempt=attempt, target=name, error=err, raw=raw)

    def _run_tool(self, run_id: str, attempt: int, call: ToolCall, failures: list) -> dict:
        def error_result(msg: str) -> dict:
            return {"type": "tool_result", "tool_use_id": call.id, "content": msg, "is_error": True}

        tool = self.tools.get(call.name)
        if tool is None:
            err = KeyError(f"Unknown tool {call.name!r}. Available: {sorted(self.tools)}")
            failures.append(self._log(run_id, lu.UNKNOWN_TOOL, attempt, call.name, err, call.input))
            return error_result(str(err))

        # 1) validate the model's arguments
        try:
            args = tool.validate_input(call.input)
        except ValidationError as err:
            failures.append(self._log(run_id, lu.TOOL_INPUT, attempt, f"{tool.name}.input", err, call.input))
            return error_result(f"Invalid arguments for {tool.name}:\n{_format_errors(err)}")

        # 2) run it (tool exceptions are returned to the model, not raised)
        try:
            raw_out = tool(args)
        except Exception as err:  # noqa: BLE001 - surface any tool failure to the model
            return error_result(f"{tool.name} failed: {type(err).__name__}: {err}")

        # 3) validate what the tool returned
        try:
            out = tool.validate_output(raw_out)
        except ValidationError as err:
            failures.append(self._log(run_id, lu.TOOL_OUTPUT, attempt, f"{tool.name}.output", err, raw_out))
            if self.raise_on_tool_output_error:
                raise
            return error_result(
                f"{tool.name} returned data that failed validation; do not rely on it.\n"
                f"{_format_errors(err)}"
            )

        return {"type": "tool_result", "tool_use_id": call.id, "content": tool.dump_output(out)}
