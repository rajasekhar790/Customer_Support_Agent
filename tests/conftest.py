"""Shared pytest fixtures: isolated DB per test, fake LLM, demo seed."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import pytest


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    """Point the DB at a fresh sqlite file per test."""
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DB_URL", f"sqlite:///{db_path}")
    # Reimport settings + db with the new env
    import importlib
    import settings as settings_mod
    importlib.reload(settings_mod)
    import db as db_mod
    importlib.reload(db_mod)
    # Reimport modules that captured the engine at import time
    import audit.logger
    import services.crm as crm_mod
    import services.billing as billing_mod
    import services.ticketing as ticketing_mod
    import api.models
    import api.session as session_mod
    for m in (audit.logger, crm_mod, billing_mod, ticketing_mod, api.models, session_mod):
        importlib.reload(m)
    # Also reload modules that import db indirectly
    import tools.registry
    importlib.reload(tools.registry)
    import agent.policy
    importlib.reload(agent.policy)
    import agent.graph
    importlib.reload(agent.graph)
    db_mod.init_db()
    crm_mod.seed_demo_data()
    billing_mod.seed_demo_data()
    yield
    # cleanup happens via tmp_path


class FakeLLM:
    """Scriptable LLM stub. Each call pops one scripted response."""

    def __init__(self) -> None:
        self.script: list[Any] = []
        self.calls: list[dict[str, Any]] = []

    def push(self, response: Any) -> "FakeLLM":
        self.script.append(response)
        return self

    def __call__(self, *, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024) -> str:
        self.calls.append({"model": model, "system": system, "messages": messages})
        if not self.script:
            raise AssertionError("FakeLLM ran out of scripted responses")
        resp = self.script.pop(0)
        if isinstance(resp, dict):
            return json.dumps(resp)
        return resp


@pytest.fixture
def fake_llm(monkeypatch):
    import agent.llm as llm_mod
    stub = FakeLLM()
    monkeypatch.setattr(llm_mod, "complete", stub)
    return stub
