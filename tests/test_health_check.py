"""Tests for scripts/health_check.py (Phase 2 conservative thresholds)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.health_check import (
    run_health_check,
    check_heartbeats,
    check_zero_signal_streak,
    check_sweep_crash_rate,
    check_champion_age,
    check_sync_conflicts,
    check_open_position_drawdown,
    EXECUTOR_WARN_HOURS,
    ZERO_SIGNAL_WARN,
    ZERO_SIGNAL_FAIL,
    CRASH_RATE_WARN,
    CHAMPION_WARN_DAYS,
    POSITION_DRAWDOWN_WARN_PCT,
    POSITION_DRAWDOWN_FAIL_PCT,
)


@pytest.fixture
def hb_dir(tmp_path: Path) -> Path:
    d = tmp_path / "heartbeats"
    d.mkdir()
    return d


def _write_hb(path: Path, job: str, hours_ago: float, ok: bool = True):
    ts = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    (path / f"{job}.json").write_text(json.dumps({
        "job": job,
        "ok": ok,
        "ts": ts.isoformat(),
        "host": "test",
        "detail": {},
    }))


def test_executor_heartbeat_stale_warn(hb_dir):
    _write_hb(hb_dir, "executor", hours_ago=EXECUTOR_WARN_HOURS + 1)
    now = datetime.now(timezone.utc)
    findings = check_heartbeats(now, hb_dir)
    assert any(f.level == "WARN" and f.code == "CRON_MISSED" for f in findings)


def test_executor_heartbeat_stale_fail(hb_dir):
    _write_hb(hb_dir, "executor", hours_ago=24 * 4)  # > 3 days
    now = datetime.now(timezone.utc)
    findings = check_heartbeats(now, hb_dir)
    assert any(f.level == "FAIL" and "executor" in f.message for f in findings)


def test_zero_signal_streak_warn():
    events = [
        {"event_code": "EXEC_ZERO_SIGNALS", "job": "executor"}
        for _ in range(ZERO_SIGNAL_WARN)
    ]
    findings = check_zero_signal_streak(events)
    assert any(f.level == "WARN" and f.code == "SOFT_ZERO_SIGNAL_STREAK" for f in findings)


def test_zero_signal_streak_fail():
    events = [
        {"event_code": "EXEC_ZERO_SIGNALS", "job": "executor"}
        for _ in range(ZERO_SIGNAL_FAIL)
    ]
    findings = check_zero_signal_streak(events)
    assert any(f.level == "FAIL" for f in findings)


def test_sweep_crash_rate_warn():
    events = [{
        "event_code": "SWEEP_SUMMARY",
        "metrics": {"runs": 10, "crash_count": 5},  # 50% > 40%
    }]
    findings = check_sweep_crash_rate(events)
    assert any(f.level == "WARN" and f.code == "SOFT_HIGH_CRASH_RATE" for f in findings)


def test_champion_age_warn(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    champ = results / "current_champion.json"
    champ.write_text("{}")
    # backdate mtime
    old = (datetime.now(timezone.utc) - timedelta(days=CHAMPION_WARN_DAYS + 2)).timestamp()
    import os
    os.utime(champ, (old, old))
    findings = check_champion_age(datetime.now(timezone.utc), results, [])
    assert any(f.level == "WARN" and f.code == "SOFT_STALE_CHAMPION" for f in findings)


def test_sync_conflict(tmp_path, monkeypatch):
    # check_sync_conflicts uses _REPO — patch by writing under real repo is bad.
    # Unit-test the logic via a local helper call after chdir... instead test empty.
    findings = check_sync_conflicts(tmp_path)
    assert findings == []
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "x.sync-conflict-123.json").write_text("{}")
    findings = check_sync_conflicts(tmp_path)
    assert any(f.code == "SYNC_CONFLICT" for f in findings)


def test_run_health_check_exit_codes(tmp_path, hb_dir):
    events = tmp_path / "events.jsonl"
    events.write_text("")
    results = tmp_path / "results"
    results.mkdir()
    # Fresh champion + fresh executor heartbeat → OK or at most missing-job WARNs
    _write_hb(hb_dir, "executor", hours_ago=1)
    _write_hb(hb_dir, "scheduled_research", hours_ago=24)
    champ = results / "current_champion.json"
    champ.write_text("{}")

    code, findings = run_health_check(
        events_path=events,
        hb_dir=hb_dir,
        results_dir=results,
        emit=False,
        skip_positions=True,
    )
    assert code in (0, 1)  # may WARN for missing optional jobs
    assert code != 2


def test_open_position_drawdown_none_skips():
    assert check_open_position_drawdown(None) == []


def test_open_position_drawdown_warn():
    # −7% between WARN (6) and FAIL (8)
    positions = [{
        "symbol": "AXON",
        "qty": 10,
        "avg_entry_price": 100.0,
        "market_value": 930.0,  # mark 93 → −7%
    }]
    findings = check_open_position_drawdown(positions)
    assert any(f.level == "WARN" and f.code == "SOFT_POSITION_DRAWDOWN" for f in findings)


def test_open_position_drawdown_fail():
    positions = [{
        "symbol": "MRNA",
        "qty": 5,
        "avg_entry_price": 100.0,
        "market_value": 400.0,  # mark 80 → −20%
    }]
    findings = check_open_position_drawdown(positions)
    assert any(f.level == "FAIL" and f.code == "SOFT_POSITION_DRAWDOWN" for f in findings)


def test_open_position_drawdown_flat_ok():
    positions = [{
        "symbol": "AAPL",
        "qty": 1,
        "avg_entry_price": 100.0,
        "market_value": 99.0,  # −1%
    }]
    assert check_open_position_drawdown(positions) == []
