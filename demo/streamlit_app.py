"""Structura's hosted demo for Streamlit Community Cloud.

    streamlit run demo/streamlit_app.py

It shows the same page as the local app (web/index.html) and answers it with mock
model responses run through the real engine (see replay.py), so it needs no model,
API key or secrets. The full local app is still `python3 app.py`.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.replay import demo_config, run_turn  # noqa: E402

FULL_WINDOW = """<style>
[data-testid="stHeader"] { display: none }
[data-testid="stMainBlockContainer"] { padding: 0; max-width: none }
[data-testid="stMain"] { overflow: hidden }
[data-testid="stCustomComponentV1"] { display: block; height: 100dvh; border: 0 }
</style>"""
PAGE_EXTRAS = """<style>
.footer { padding-right: 120px }  /* Streamlit's own badge covers this corner */
@media (max-width: 860px) {
  .app, main { grid-template-columns: minmax(0, 1fr) }
  .toolbar .grow { display: none }
  .tabs { gap: 2px; padding: 0 16px 12px }
  .tab { padding: 7px 11px }
}
</style>
<script>
{bridge}</script>
</head>"""


def build_page() -> str:
    """The local app's page with the bridge added, ready to serve as a component."""
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    bridge = Path(__file__).with_name("bridge.js").read_text(encoding="utf-8")
    return page.replace("</head>", PAGE_EXTRAS.replace("{bridge}", bridge), 1)


@st.cache_resource
def page_folder() -> str:
    folder = tempfile.mkdtemp(prefix="structura-demo-")
    Path(folder, "index.html").write_text(build_page(), encoding="utf-8")
    return folder


st.set_page_config(page_title="Structura demo", page_icon=":material/data_object:", layout="wide")
st.html(FULL_WINDOW)

structura_page = components.declare_component("structura_page", path=page_folder())
request = st.session_state.get("page")  # the prompt the page just sent, if any
response = {"id": request["id"], "result": run_turn(request["body"])} if request else None
structura_page(config=demo_config(), response=response, key="page")
