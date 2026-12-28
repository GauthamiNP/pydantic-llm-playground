"""Structura's hosted demo for Streamlit Community Cloud.

    streamlit run demo/streamlit_app.py

It replays mock model responses through the real engine (see replay.py), so it
needs no model, API key or secrets. The full local app is still `python3 app.py`.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.replay import PLAYGROUND, SCENARIOS, SCHEMAS, Replay, check_answer, run_scenario  # noqa: E402
from models import DateRange, Packages, PersonProfile, PythonPackage, SearchQuery  # noqa: E402

REPO = "https://github.com/gauthaminp/pydantic-llm-playground"
MAX_ANSWER_CHARS = 4000
SOURCES = {
    "PersonProfile": [PersonProfile],
    "Packages": [PythonPackage, Packages],
    "SearchQuery": [DateRange, SearchQuery],
}
STAGES = {"parse": "no readable JSON", "schema": "doesn't match the schema", "truncated": "cut off"}


def schema_label(schema: str) -> str:
    return SCHEMAS[schema]["label"]


def show_code(content: str, language: str | None = None) -> None:
    # Model and visitor text always goes through st.code, so it is never rendered as Markdown or HTML.
    st.code(content, language=language, wrap_lines=True)


def error_lines(failure: dict) -> str:
    return "\n".join(
        f"{'.'.join(map(str, e['loc'])) or '(whole answer)'}: {e['msg']}" for e in failure["errors"])


def show_verdict(failure: dict | None) -> None:
    if failure:
        st.error(f"Rejected: {STAGES[failure['stage']]}", icon=":material/close:")
        show_code(error_lines(failure))
    else:
        st.success("Accepted: matches the schema", icon=":material/check:")


def show_step(step: dict, answer_title: str = "Model answer, attempt {}") -> None:
    kind = step["kind"]
    if kind == "answer":
        with st.container(border=True):
            st.markdown(f"**{answer_title.format(step['attempt'])}**")
            show_code(step["text"])
            show_verdict(step["failure"])
    elif kind == "correction":
        with st.expander("Correction message sent back to the model", icon=":material/reply:"):
            show_code(step["text"])
    elif kind == "tool_call":
        with st.container(border=True):
            st.markdown(f"**Tool call: `{step['name']}`**")
            show_code(json.dumps(step["input"], ensure_ascii=False), "json")
    elif kind == "tool_error":
        st.error("Tool call rejected. The model is told why:", icon=":material/close:")
        show_code(step["text"])
    elif kind == "tool_result":
        with st.expander("Tool result, checked with Pydantic", icon=":material/check:"):
            show_code(step["text"], "json")


def show_result(r: Replay, right_first_time: str) -> None:
    if not r.ok:
        st.error(f"No valid output. {r.error}.", icon=":material/block:")
        st.caption("Structura raises an error here instead of returning data that breaks the schema.")
        return
    if r.failures:
        fixed = len(r.failures)
        st.success(f"Valid after {r.attempts} attempts, {fixed} issue{'' if fixed == 1 else 's'} fixed",
                   icon=":material/check:")
    else:
        st.success(right_first_time, icon=":material/check:")
    show_code(json.dumps(r.output, indent=2, ensure_ascii=False), "json")


def replay_tab() -> None:
    pick, retries = st.columns([3, 2], gap="large")
    scenario_id = pick.selectbox("Scenario", list(SCENARIOS), key="scenario",
                                 format_func=lambda i: SCENARIOS[i]["title"])
    max_retries = retries.slider("Corrections allowed", 0, 3, 2, key="max_retries",
                                 help="How many times Structura may send an invalid answer back. "
                                      "Set it to 0 to see what happens without self-correction.")
    scenario = SCENARIOS[scenario_id]
    r = run_scenario(scenario_id, max_retries)

    st.write(scenario["about"])
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("What happened")
        st.markdown("**Prompt**")
        show_code(scenario["prompt"])
        for step in r.steps[1:]:
            show_step(step)
    with right:
        st.subheader("Output")
        st.caption(f"Schema: {schema_label(scenario['schema'])}")
        show_result(r, "Valid on the first try")


def playground_tab() -> None:
    st.write("Play the part of the model. Edit the answer and see whether Pydantic accepts it. "
             "If it doesn't, the mock model follows with a prepared fix.")
    a, b = st.columns(2, gap="large")
    schema = a.selectbox("Output schema", list(PLAYGROUND), key="play_schema", format_func=schema_label)
    starters = PLAYGROUND[schema]["starters"]
    start = b.selectbox("Start from", range(len(starters)), key=f"starter_{schema}",
                        format_func=lambda i: starters[i]["label"])
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Prompt**")
        show_code(PLAYGROUND[schema]["prompt"])
        with st.form(f"form_{schema}_{start}", border=False):
            answer = st.text_area("The model's answer", starters[start]["text"], height=260,
                                  max_chars=MAX_ANSWER_CHARS, key=f"answer_{schema}_{start}")
            st.form_submit_button("Validate", type="primary")
    r = check_answer(schema, answer)
    with right:
        if r.failures:
            st.markdown("**Your answer**")
            show_verdict(r.failures[0])
            for step in r.steps[2:]:  # after the prompt and the visitor's answer
                show_step(step, "Mock model's fix")
        else:
            show_result(r, "Your answer matches the schema")


def schema_tab() -> None:
    st.write("The Pydantic model is the single source of truth. Structura builds the JSON Schema and the "
             "example in the prompt from it, and uses it to check every answer.")
    schema = st.selectbox("Output schema", list(SOURCES), key="view_schema", format_func=schema_label)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Pydantic model**")
        show_code("\n\n".join(inspect.getsource(m) for m in SOURCES[schema]), "python")
    with right:
        st.markdown("**JSON Schema**")
        show_code(json.dumps(SCHEMAS[schema]["model"].model_json_schema(), indent=2), "json")


st.set_page_config(page_title="Structura demo", page_icon=":material/data_object:", layout="wide")
st.title("Structura")
st.write("Turn messy text into validated data, and let the model fix its own mistakes.")
st.info("The model replies in this demo are mock responses written in advance. The JSON extraction, Pydantic "
        f"validation and correction messages run live. To use a real local model, [run Structura with Ollama]({REPO}#quick-start).",
        icon=":material/info:")
watch, play, view = st.tabs(["Watch it self-correct", "Try your own answer", "Schemas"])
with watch:
    replay_tab()
with play:
    playground_tab()
with view:
    schema_tab()
