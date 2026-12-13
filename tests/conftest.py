"""Tests use model="demo" for the scripted pretend model in demo_model.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app  # noqa: E402
from demo_model import DemoBackend  # noqa: E402


@pytest.fixture(autouse=True)
def demo_model(monkeypatch):
    real = app.make_backend
    monkeypatch.setattr(app, "make_backend", lambda m: DemoBackend() if m == "demo" else real(m))
