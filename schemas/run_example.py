"""Example run of the Structura engine from Python code.

    python schemas/run_example.py                     # scripted offline model, no Ollama needed
    python schemas/run_example.py --ollama qwen3:4b   # a real local model through Ollama

Validation failures are written to validation_failures.jsonl.
"""
from __future__ import annotations

import datetime
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import LookupArgs, PackageInfo, Packages, SearchQuery  # noqa: E402

from structura_engine import StructuraAgent, ValidationLogger, tool  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# Pretend registry. "badpkg" returns a malformed record to show tool-output validation.
REGISTRY = {
    "pydantic": {"name": "pydantic", "author": "Samuel Colvin", "first_release": "2017-05-03"},
    "fastapi": {"name": "fastapi", "author": "Sebastián Ramírez", "first_release": "2018-12-08"},
    "requests": {"name": "requests", "author": "Kenneth Reitz", "first_release": "2011-02-14"},
    "flask": {"name": "flask", "author": "Armin Ronacher", "first_release": "2010-04-16"},
    "django": {"name": "django", "author": "Adrian Holovaty", "first_release": "2005-07-21"},
    "numpy": {"name": "numpy", "author": "Travis Oliphant", "first_release": "2006-10-25"},
    "badpkg": {"name": "badpkg", "author": "", "first_release": "not a date"},
}


@tool(output_model=PackageInfo)
def lookup_package(args: LookupArgs) -> dict:
    """Look up a Python package's author and first release date in the registry."""
    if args.name.lower() not in REGISTRY:
        raise LookupError(f"no package named {args.name!r}")
    return REGISTRY[args.name.lower()]


def offline_backend():
    from structura_engine.testing import ScriptedBackend, call, text

    return ScriptedBackend([
        # 1st task: one bad tool call, two good ones, then a bad answer, then a fixed one
        call("lookup_package", {"nam": "pydantic"}, id="t1"),          # tool_input failure
        call("lookup_package", {"name": "pydantic"}, id="t2"),
        call("lookup_package", {"name": "fastapi"}, id="t3"),
        text('Sure! ```json\n{"packages": [{"name": "Pydantic", "author": "Samuel Colvin"}]}\n```'),
        text('{"packages": [{"name": "pydantic", "author": "Samuel Colvin"},'
             ' {"name": "fastapi", "author": "Sebastián Ramírez"}]}'),
        # 2nd task: bad date range then fixed
        text('{"rewritten_query": "recent advancements ai", "published_daterange":'
             ' {"start": "2026-12-01", "end": "2025-01-01"}, "domains_allow_list": ["arxiv.org"]}'),
        text('{"rewritten_query": "novel developments advancements ai machine learning",'
             ' "published_daterange": {"start": "2025-12-07", "end": "2026-12-07"},'
             ' "domains_allow_list": ["arxiv.org"]}'),
    ])


def main() -> None:
    if "--ollama" in sys.argv:
        from structura_engine import OllamaBackend

        i = sys.argv.index("--ollama")
        model = sys.argv[i + 1] if len(sys.argv) > i + 1 else "qwen3:4b"
        backend = OllamaBackend(model)
    else:
        backend = offline_backend()

    vlog = ValidationLogger("validation_failures.jsonl")

    agent = StructuraAgent(backend, tools=[lookup_package], validation_logger=vlog)
    res = agent.run(
        "Pydantic and FastAPI? Use lookup_package to confirm each author.", Packages
    )
    print("\nPackages:", res.output.model_dump_json(indent=2))
    print(f"attempts={res.attempts} tool_calls={res.tool_calls} failures={len(res.failures)}")

    search_agent = StructuraAgent(
        backend,
        system=f"You're a query understanding system for a search engine. "
               f"Today's date is {datetime.date.today()}.",
        validation_logger=vlog,
    )
    res2 = search_agent.run("recent advancements in AI", SearchQuery)
    print("\nSearchQuery:", res2.output.model_dump_json(indent=2))
    print(f"attempts={res2.attempts} failures={len(res2.failures)}")


if __name__ == "__main__":
    main()
