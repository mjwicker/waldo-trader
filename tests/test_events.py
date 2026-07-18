"""Tests for structured ops events (logging_utils emit_event / heartbeats / job_context)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from logging_utils import (
    EVENT_CODES,
    emit_event,
    write_heartbeat,
    job_context,
    prepend_activity_log,
    read_events,
)


@pytest.fixture
def events_path(tmp_path: Path) -> Path:
    return tmp_path / "logs" / "events.jsonl"


@pytest.fixture
def heartbeat_path(tmp_path: Path) -> Path:
    return tmp_path / "logs" / "heartbeats" / "executor.json"


def _load_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


class TestEmitEvent:
    def test_appends_valid_json_line(self, events_path):
        emit_event(
            "BROKER_API_ERROR",
            job="executor",
            severity="ERROR",
            message="get_account failed",
            error_class="APIError",
            path=events_path,
        )
        rows = _load_events(events_path)
        assert len(rows) == 1
        r = rows[0]
        assert r["event_code"] == "BROKER_API_ERROR"
        assert r["job"] == "executor"
        assert r["severity"] == "ERROR"
        assert r["message"] == "get_account failed"
        assert r["error_class"] == "APIError"
        assert "ts" in r
        assert "host" in r

    def test_never_raises_on_bad_path(self, tmp_path):
        # Unwritable path (file where directory expected)
        bad = tmp_path / "not_a_dir"
        bad.write_text("x")
        # Should not raise
        emit_event(
            "JOB_START",
            job="test",
            message="x",
            path=bad / "events.jsonl",  # parent is a file → mkdir fails
        )

    def test_catalog_contains_core_codes(self):
        for code in (
            "JOB_START", "JOB_END", "JOB_FAIL",
            "BROKER_API_ERROR", "BROKER_ORDER_OK",
            "EXEC_ZERO_SIGNALS", "SWEEP_SUMMARY",
            "PREFLIGHT_OK", "PREFLIGHT_FAIL",
        ):
            assert code in EVENT_CODES

    def test_multiple_appends(self, events_path):
        emit_event("JOB_START", job="a", message="1", path=events_path)
        emit_event("JOB_END", job="a", message="2", path=events_path)
        assert len(_load_events(events_path)) == 2


class TestHeartbeat:
    def test_write_heartbeat(self, heartbeat_path):
        write_heartbeat("executor", ok=True, detail={"n": 1}, path=heartbeat_path)
        data = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        assert data["job"] == "executor"
        assert data["ok"] is True
        assert data["detail"]["n"] == 1
        assert "ts" in data


class TestJobContext:
    def test_success_emits_start_and_end(self, events_path, tmp_path):
        hb = tmp_path / "hb.json"
        # Patch EVENTS via path= on emit is internal — job_context accepts events_path
        with job_context("executor", phase="close", events_path=events_path, heartbeat=False) as ctx:
            assert ctx.corr_id
            ctx.metrics["n_orders"] = 0
        rows = _load_events(events_path)
        codes = [r["event_code"] for r in rows]
        assert codes[0] == "JOB_START"
        assert codes[-1] == "JOB_END"
        assert rows[-1].get("duration_ms") is not None
        assert rows[-1].get("corr_id") == ctx.corr_id

    def test_failure_emits_job_fail(self, events_path):
        with pytest.raises(RuntimeError):
            with job_context("executor", events_path=events_path, heartbeat=False):
                raise RuntimeError("boom")
        rows = _load_events(events_path)
        codes = [r["event_code"] for r in rows]
        assert "JOB_START" in codes
        assert "JOB_FAIL" in codes
        fail = [r for r in rows if r["event_code"] == "JOB_FAIL"][0]
        assert fail["error_class"] == "RuntimeError"
        assert "boom" in fail["message"]

    def test_ctx_ok_false_emits_fail(self, events_path):
        with job_context("executor", events_path=events_path, heartbeat=False) as ctx:
            ctx.ok = False
            ctx.metrics["error"] = "preflight failed"
        rows = _load_events(events_path)
        assert any(r["event_code"] == "JOB_FAIL" for r in rows)


class TestActivityStillWorks:
    def test_prepend_activity(self, tmp_path):
        p = tmp_path / "activity.md"
        prepend_activity_log("## [2026-07-14] test — one\n", path=p)
        prepend_activity_log("## [2026-07-14] test — two\n", path=p)
        text = p.read_text(encoding="utf-8")
        assert text.index("two") < text.index("one")
