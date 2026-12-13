"""Validation-failure logging: stdlib ``logging`` plus an optional JSONL file."""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

logger = logging.getLogger("structura_engine")

# Stages a failure can happen at.
PARSE = "parse"              # final answer was not JSON
SCHEMA = "schema"            # final answer JSON failed the response model
TOOL_INPUT = "tool_input"    # model called a tool with bad arguments
TOOL_OUTPUT = "tool_output"  # a tool returned data that failed its output model
UNKNOWN_TOOL = "unknown_tool"
TRUNCATED = "truncated"      # hit max_tokens before finishing
REFUSAL = "refusal"


def summarize_error(err: Exception) -> list[dict[str, Any]]:
    """Turn an exception into a JSON-safe list of error dicts."""
    if isinstance(err, ValidationError):
        return [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
            for e in err.errors(include_url=False)
        ]
    return [{"loc": [], "msg": str(err), "type": type(err).__name__}]


class ValidationLogger:
    """Records every validation failure.

    Each record goes to the ``structura_engine`` logger at WARNING level and,
    if ``path`` is set, is appended as one JSON line to that file.
    """

    def __init__(self, path: str | Path | None = None, max_raw_chars: int = 2000):
        self.path = Path(path) if path else None
        self.max_raw_chars = max_raw_chars
        self._lock = threading.Lock()

    def log(
        self,
        *,
        run_id: str,
        stage: str,
        attempt: int,
        target: str,
        error: Exception,
        raw: Any = None,
    ) -> dict[str, Any]:
        raw_text = raw if isinstance(raw, str) else json.dumps(raw, default=str)
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "stage": stage,
            "attempt": attempt,
            "target": target,
            "errors": summarize_error(error),
            "raw": (raw_text or "")[: self.max_raw_chars],
        }
        logger.warning(
            "validation failure stage=%s target=%s attempt=%d errors=%s",
            stage, target, attempt, record["errors"],
        )
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return record
