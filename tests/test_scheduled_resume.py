"""Resume, SIGTERM, unfinished-job alarm and crontab-edit tests (T-TRADER-RESEARCH-SERVICE-1)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import logging_utils
import scheduled_research
from scheduled_research import ResearchInterrupted
from scripts.health_check import (
    RESEARCH_UNFINISHED_HOURS,
    check_unfinished_research_job,
    run_health_check,
)

REPO = Path(__file__).resolve().parent.parent
INSTALL = REPO / "scripts" / "install_research_timer.sh"


# --------------------------------------------------------------------------
# Harness: a fake ResearchLoop that writes deterministic index rows
# --------------------------------------------------------------------------
ROWS_PER_STRATEGY = 4


class FakeLoop:
    """Writes ROWS_PER_STRATEGY index rows; can SIGTERM the process part-way."""

    kill_after: dict[str, int] = {}

    def __init__(self, strategy_name, runs, output_dir, **_kw):
        self.strategy_name = strategy_name
        self.output_dir = Path(output_dir)
        self.session_id = datetime.now().strftime("%Y%m%d")
        self.is_meta = False

    def _go(self, tag):
        index = self.output_dir / f"index_{self.session_id}.jsonl"
        results = []
        for i in range(ROWS_PER_STRATEGY):
            run_id = f"{tag}_{i}"
            status = "keep" if i == 0 else "discard"
            with open(index, "a") as fh:
                fh.write(json.dumps({"run_id": run_id, "strategy": tag, "status": status}) + "\n")
            if status == "keep":
                (self.output_dir / f"backtest_{self.session_id}_{run_id}.json").write_text("{}")
            results.append({"status": status, "sharpe": 1.0, "composite_score": float(i)})
            if FakeLoop.kill_after.get(tag) == i + 1:
                # Real SIGTERM through the real handler installed by main().
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(1)  # the handler raises here
        return {
            "total_runs": ROWS_PER_STRATEGY, "keep_count": 1,
            "discard_count": ROWS_PER_STRATEGY - 1, "crash_count": 0,
            "all_results": results,
        }

    def run(self):
        return self._go(self.strategy_name)

    def run_meta(self):
        return self._go("meta")


@pytest.fixture
def cycle_env(tmp_path, monkeypatch):
    """Redirect every path the cycle writes to and stub phases 1-4."""
    results = tmp_path / "results"
    logs = tmp_path / "logs"
    results.mkdir()
    logs.mkdir()
    events = tmp_path / "events.jsonl"
    monkeypatch.setattr(scheduled_research, "RESULTS_DIR", results)
    monkeypatch.setattr(scheduled_research, "LOGS_DIR", logs)
    monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", "momentum,mean_reversion,meta")
    monkeypatch.setattr(logging_utils, "EVENTS_PATH", events)
    monkeypatch.setattr(logging_utils, "HEARTBEATS_DIR", tmp_path / "hb")
    FakeLoop.kill_after = {}
    with (
        patch.object(scheduled_research, "generate_state_summary", return_value={
            "alpaca": {"status": "success"}, "logs": {"total_experiments_count": 0}}),
        patch.object(scheduled_research, "save_state_summary", return_value=logs / "state.json"),
        patch.object(scheduled_research, "CodingAgent", return_value=MagicMock(
            process_all_instructions=MagicMock(return_value={"total_variants_implemented": 0}))),
        patch.object(scheduled_research, "run_all_experiments_parallel",
                     return_value={"total_experiments": 0, "best_performer": None}),
        patch.object(scheduled_research, "ResearchLoop", FakeLoop),
        patch.object(scheduled_research, "elect_live_champion",
                     return_value={"promoted": False, "winner": None}),
        patch.object(scheduled_research, "_refresh_command_center"),
        patch.object(scheduled_research, "log", lambda m: None),
    ):
        yield results, events


def _index_rows(results: Path) -> list[dict]:
    files = list(results.glob("index_*.jsonl"))
    assert len(files) == 1
    return [json.loads(line) for line in files[0].read_text().splitlines()]


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------
def test_killed_run_resumes_to_same_final_index_as_uninterrupted(cycle_env, tmp_path, monkeypatch):
    results, events = cycle_env

    # Reference: uninterrupted run in its own results dir.
    ref_results = tmp_path / "ref_results"
    ref_results.mkdir()
    monkeypatch.setattr(scheduled_research, "RESULTS_DIR", ref_results)
    assert scheduled_research.main() == 0
    expected = _index_rows(ref_results)
    assert len(expected) == 3 * ROWS_PER_STRATEGY

    # Interrupted run: SIGTERM lands after 2 rows of the second strategy.
    monkeypatch.setattr(scheduled_research, "RESULTS_DIR", results)
    FakeLoop.kill_after = {"mean_reversion": 2}
    with pytest.raises(SystemExit) as exc:
        scheduled_research.main()
    assert exc.value.code == scheduled_research.SIGTERM_EXIT_CODE

    partial = _index_rows(results)
    assert [r["strategy"] for r in partial] == ["momentum"] * ROWS_PER_STRATEGY  # in-flight rows dropped
    assert not (results / f"backtest_{datetime.now():%Y%m%d}_mean_reversion_0.json").exists()
    state = json.loads(next(results.glob("scheduled_resume_*.json")).read_text())
    assert list(state["completed"]) == ["momentum"] and state["interrupted"] is True

    # Resume: the finished strategy is not rerun, the rest completes.
    FakeLoop.kill_after = {}
    ran: list[str] = []
    real_go = FakeLoop._go
    monkeypatch.setattr(FakeLoop, "_go", lambda self, tag: (ran.append(tag), real_go(self, tag))[1])
    assert scheduled_research.main() == 0
    assert ran == ["mean_reversion", "meta"]
    assert _index_rows(results) == expected
    assert not list(results.glob("scheduled_resume_*.json"))  # cleared after a full run


def test_stale_or_mismatched_checkpoint_is_discarded(cycle_env):
    results, _ = cycle_env
    path = results / "scheduled_resume_20200101.json"
    path.write_text(json.dumps({"session_id": "20200101", "strategies": ["momentum"], "completed": {}}))
    assert scheduled_research._load_resume_state("20200101", ["meta"]) is None
    assert not path.exists()


# --------------------------------------------------------------------------
# SIGTERM
# --------------------------------------------------------------------------
def test_sigterm_handler_raises_and_restores():
    previous = scheduled_research._install_sigterm_handler()
    try:
        with pytest.raises(ResearchInterrupted):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert signal.getsignal(signal.SIGTERM) is previous


def test_sigterm_writes_interrupted_job_end_flushes_state_drops_in_flight(cycle_env):
    results, events = cycle_env
    FakeLoop.kill_after = {"momentum": 3}  # first strategy, third row in flight
    handler_before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit):
        scheduled_research.main()

    evs = _events(events)
    start = next(e for e in evs if e["event_code"] == "JOB_START" and e["job"] == "scheduled_research")
    ends = [
        e for e in evs
        if e["job"] == "scheduled_research" and e["event_code"] in ("JOB_END", "JOB_FAIL")
        and e.get("phase") is None
    ]
    assert len(ends) == 1, "exactly one job-level terminal event"
    assert ends[0]["event_code"] == "JOB_END"
    assert ends[0]["status"] == "interrupted"
    assert ends[0]["corr_id"] == start["corr_id"]
    # In-flight results dropped, state flushed.
    assert not list(results.glob("index_*.jsonl")) or _index_rows(results) == []
    state = json.loads(next(results.glob("scheduled_resume_*.json")).read_text())
    assert state["interrupted"] is True and state["completed"] == {}
    # No handler left behind for later tests.
    assert signal.getsignal(signal.SIGTERM) is handler_before


# --------------------------------------------------------------------------
# health_check: 12 h unfinished-job alarm
# --------------------------------------------------------------------------
def _ev(code, hours_ago, corr="c1", phase=None, now=None):
    now = now or datetime.now(timezone.utc)
    e = {
        "ts": (now - timedelta(hours=hours_ago)).isoformat(),
        "job": "scheduled_research", "event_code": code, "corr_id": corr,
    }
    if phase:
        e["phase"] = phase
    return e


def test_unfinished_alarm_fires_after_12h_without_job_end():
    now = datetime.now(timezone.utc)
    f = check_unfinished_research_job([_ev("JOB_START", 13)], now)
    assert len(f) == 1 and f[0].level == "WARN" and f[0].code == "SOFT_JOB_UNFINISHED"


def test_unfinished_alarm_silent_under_12h_or_with_job_end():
    now = datetime.now(timezone.utc)
    assert RESEARCH_UNFINISHED_HOURS == 12
    assert check_unfinished_research_job([_ev("JOB_START", 11)], now) == []
    assert check_unfinished_research_job([_ev("JOB_START", 20), _ev("JOB_END", 19)], now) == []
    assert check_unfinished_research_job([_ev("JOB_START", 20), _ev("JOB_FAIL", 19)], now) == []


def test_phase_level_job_end_does_not_close_the_job():
    now = datetime.now(timezone.utc)
    evs = [_ev("JOB_START", 20), _ev("JOB_END", 19, phase="state_reader")]
    assert len(check_unfinished_research_job(evs, now)) == 1


def test_unfinished_alarm_is_wired_into_run_health_check(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(_ev("JOB_START", 14)) + "\n")
    code, findings = run_health_check(
        events_path=events, hb_dir=tmp_path / "hb", results_dir=tmp_path / "r",
        emit=False, skip_positions=True,
    )
    assert any(f.code == "SOFT_JOB_UNFINISHED" for f in findings)
    assert code >= 1


def test_unfinished_alarm_is_emitted_under_its_own_event_code(tmp_path):
    """The real emit path must write SOFT_JOB_UNFINISHED (not CRON_MISSED), at WARN."""
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(_ev("JOB_START", 14)) + "\n")
    emitted = []
    with patch("scripts.health_check.emit_event",
               side_effect=lambda code, **kw: emitted.append((code, kw))):
        run_health_check(
            events_path=events, hb_dir=tmp_path / "hb", results_dir=tmp_path / "r",
            emit=True, skip_positions=True,
        )
    unfinished = [kw for code, kw in emitted if code == "SOFT_JOB_UNFINISHED"]
    assert len(unfinished) == 1 and unfinished[0]["severity"] == "WARN"
    assert unfinished[0]["alarm_class"]


def test_backfill_5y_done_is_registered_event_code():
    assert "BACKFILL_5Y_DONE" in logging_utils.EVENT_CODES
    assert "SOFT_JOB_UNFINISHED" in logging_utils.EVENT_CODES


# --------------------------------------------------------------------------
# install script crontab edit (filter mode only; never touches the live crontab)
# --------------------------------------------------------------------------
CRONTAB = """\
0 16 * * * cd ~ && python3 ~/waldo_email_digest.py
# WaldoTrader weekly stability screener
30 17 * * 0 cd /x/WaldoTrader && venv/bin/python screener.py >> logs/screener_$(date +\\%Y\\%m\\%d).log 2>&1
# WaldoTrader weekly champion refresh - Sunday 18:00
0 18 * * 0 cd /x/WaldoTrader && NUMBA_NUM_THREADS=1 venv/bin/python scheduled_research.py >> logs/scheduled_$(date +\\%Y\\%m\\%d).log 2>&1
#0 18 * * 0 cd /x/WaldoTrader && venv/bin/python scheduled_research.py
30 9 * * 1-5 cd /x/WaldoTrader && venv/bin/python live_executor.py --phase open
0 18 * * 0 /usr/bin/python3 /x/other_sunday_job.py
"""


def _filter(text: str) -> str:
    return subprocess.run(
        ["bash", str(INSTALL), "--filter-crontab"], input=text, capture_output=True, text=True, check=True
    ).stdout


def test_filter_removes_only_the_sunday_research_line():
    out = _filter(CRONTAB)
    removed = [ln for ln in CRONTAB.splitlines() if ln not in out.splitlines()]
    assert len(removed) == 1
    assert "scheduled_research.py" in removed[0] and removed[0].startswith("0 18 * * 0")
    assert "screener.py" in out  # Sunday 17:30 screener untouched
    assert "other_sunday_job.py" in out  # another 18:00 Sunday job untouched
    assert "#0 18 * * 0" in out  # commented copy untouched
    assert "live_executor.py" in out and "waldo_email_digest.py" in out


def test_filter_is_idempotent_and_safe_without_the_line():
    once = _filter(CRONTAB)
    assert _filter(once) == once
