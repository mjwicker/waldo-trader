"""Narrow conftest for WaldoTrader tests.

Only contains autouse fixtures that protect production state from test pollution.
"""

import os
import pytest

import logging_utils
import research_loop


@pytest.fixture(autouse=True)
def _isolate_data_dir(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect WALDOTRADER_DATA_DIR to a tmpdir during tests.

    Prevents tests from writing to real waldotrader_data/ (audit logs,
    session dirs, etc.). Any code that reads this env var gets a safe sandbox.
    """
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))


@pytest.fixture(autouse=True)
def _isolate_ops_logs(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect logging_utils' module-level log paths to a tmpdir during tests.

    Any test that exercises a real code path calling emit_event() /
    prepend_activity_log() / write_heartbeat() without an explicit path=
    override (e.g. via a mocked SDK client raising inside a real method)
    would otherwise write straight into the production logs/events.jsonl
    and logs/activity.md — polluting Gate 4's rolling alert window with
    synthetic test failures indistinguishable from real broker outages.
    """
    monkeypatch.setattr(logging_utils, "EVENTS_PATH", tmp_path / "events.jsonl")
    monkeypatch.setattr(logging_utils, "ACTIVITY_LOG_PATH", tmp_path / "activity.md")
    monkeypatch.setattr(logging_utils, "HEARTBEATS_DIR", tmp_path / "heartbeats")

    # research_loop imports ACTIVITY_LOG_PATH as a module-level alias
    # (WIKI_LOG_PATH) bound at import time, so patching logging_utils above
    # does not reach it — it needs its own override.
    monkeypatch.setattr(research_loop, "WIKI_LOG_PATH", tmp_path / "activity.md")
