"""Narrow conftest for WaldoTrader tests.

Only contains autouse fixtures that protect production state from test pollution.
"""

import os
import pytest

import logging_utils
import research_loop
import scheduled_research
from research_loop import ResearchLoop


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


@pytest.fixture(autouse=True)
def _isolate_results_dir(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect RESULTS_DIR to a tmpdir during tests.

    Without this, scheduled_research.py:225-232 constructs
    `ResearchLoop(output_dir=RESULTS_DIR)` against the real `results/`
    directory — any test that exercises that real (unmocked) code path
    (test_scheduled_research_phase5_retired.py's 3 slow tests do exactly
    this via scheduled_research.main()) can overwrite
    results/current_champion*.json, the file live_executor.py actually
    trades from.

    Same "separate constant per module" gotcha as WIKI_LOG_PATH above:
    scheduled_research.py defines its OWN `RESULTS_DIR = Path("results")`
    (its own module-level constant, not imported from research_loop), so it
    needs its own override — patching research_loop.RESULTS_DIR alone would
    not reach the actual call site. research_loop.RESULTS_DIR is also
    patched here for any test constructing ResearchLoop(output_dir=
    research_loop.RESULTS_DIR) explicitly, though note this does NOT change
    ResearchLoop.__init__'s own default parameter value (`output_dir: Path =
    RESULTS_DIR`, research_loop.py:637) — that default was bound once at
    module-import time, before any fixture runs, and reassigning the module
    attribute afterward does not retroactively change it. No current test
    relies on that bare default (all pass output_dir= explicitly), so this
    is documented as a known gap rather than solved here.
    """
    monkeypatch.setattr(research_loop, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(scheduled_research, "RESULTS_DIR", tmp_path / "results")


@pytest.fixture(autouse=True)
def _shrink_sweep_schedule(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink ResearchLoop's preserve/explore/exploit schedule during tests.

    `cd9f678` (2026-07-25) fixed the schedule to a flat 16 iterations
    (_PRESERVE_RUNS=1, _EXPLORE_RUNS=5, _EXPLOIT_RUNS=10) — correct for
    production, but it silently made every test that used to control cost
    via the now-inert `runs=` constructor arg 8-16x more expensive without
    any test actually changing behavior. That's what regressed the "fast"
    tier from ~77s to ~21 min on 2026-07-25 (run_per_candidate()-family
    tests), and it's also what makes scheduled_research.main() expensive in
    test_scheduled_research_phase5_retired.py: Phase 5 calls loop.run() /
    loop.run_meta(), which read these same three class attrs.

    Most tests only need structural verification (key presence, shape,
    status codes) — not 16 iterations of statistical breadth. Shrink to the
    minimum schedule that still exercises preserve+explore+exploit as
    distinct code paths (1 of each) by default. Two tests need the real
    schedule to make their specific assertions meaningful (iteration count,
    variant-hash diversity across repetition) — they opt out with
    @pytest.mark.full_schedule.
    """
    if request.node.get_closest_marker("full_schedule"):
        return
    monkeypatch.setattr(ResearchLoop, "_PRESERVE_RUNS", 1, raising=False)
    monkeypatch.setattr(ResearchLoop, "_EXPLORE_RUNS", 1, raising=False)
    monkeypatch.setattr(ResearchLoop, "_EXPLOIT_RUNS", 1, raising=False)
