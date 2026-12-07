"""Tests for scheduled_research.py Phase 5 rebalancer retirement.

Validates that:
  - Phase 5 (Rebalancer) is retired and no longer calls ResearchDirector._run_rebalancer()
  - cycle_summary["status"] reports "success" at the end of a complete run
  - The rebalancer phase is marked as "retired" in the cycle summary
  - No TypeError from stale Champion schema occurs

2 of 4 tests share one real call to scheduled_research.main() (Phases 1-4 mocked,
Phase 5's real ResearchLoop.run() unmocked — same real backtest math, real
champion-promotion comparison as production), bounded to a single strategy, a
single variant, and 2 real cached tickers instead of production's full
~1637-symbol universe x 3-strategy sweep. This used to be 3 independent,
unbounded @pytest.mark.slow tests at ~15-20 min each (stale even at the time:
two later, unrelated production commits — 2026-07-13 wiring Phase 5 to real
ResearchLoop, 2026-07-24 expanding to 3 strategies — turned "~15-20 min" into
2.5-7 hours per test without this file changing at all). Bounding the input
(same principle as test_real_pipeline_produces_round_trips in
test_integration_pipeline.py: same real code path, smaller real data, not a
mock of the thing under test) plus merging the 3 checks into one real run
drops this file from hours to seconds, so it now runs in the fast tier
(no @pytest.mark.slow).

2026-08-23 (T-TEST-SLOW-TRADER-CYCLE-1): the remaining ~22s was the module-
scoped fixture paying production's 16-iteration schedule. Function-scoped
autouse `_shrink_sweep_schedule` (tests/conftest.py) never reaches a module
fixture's setup, so Phase 5 ran preserve=1/explore=5/exploit=10 instead of
the 1/1/1 bound every other test gets. Profile of
test_cycle_summary_status_success_on_completion: 22.10s setup, <5ms call,
Total Iterations: 16. The named test is now a cheap unit check of the
cycle_summary status assignment with ResearchLoop mocked (same pattern as
tests/test_scheduled_research_phase5.py). The two remaining fixture
consumers keep one real e2e path, with the 1/1/1 shrink applied inside the
module fixture itself. Do not re-mark this file slow: v0.5.14 already
tried that, and WaldoTrader's default `uv run pytest` does not deselect
`slow`.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import research_loop
import scheduled_research

# A bounded copy of the real momentum_v1_fast_cross.json variant (strategies/
# variants/) — one variant is enough to exercise the real backtest/promotion
# code path without the full multi-family grid.
_MOMENTUM_VARIANT = {
    "name": "momentum_v1_fast_cross",
    "strategy": "momentum",
    "changes": {
        "fast_ma": 10,
        "slow_ma": 50,
        "momentum_period": 10,
        "min_momentum": 1.02,
        "exit_cooldown_days": 3,
        "trailing_stop_pct": 3.0,
    },
    "description": "Bounded copy for test_scheduled_research_phase5_retired.py",
}

# 2 real, already-cached tickers (data/*_5y.csv) — same cache
# test_integration_pipeline.py uses. Real download_data() runs against these,
# unmocked: no network, no dependency on the full production universe.
_SAMPLE_TICKERS = ["AAPL", "AGG"]


def _phase_1_to_4_patches():
    """Mock Phases 1-4 plus the Command Center indexer (not under test here)."""
    mock_state = {
        "alpaca": {"status": "connected"},
        "logs": {"total_experiments_count": 1},
    }
    mock_coding_results = {"total_variants_implemented": 1}
    mock_experiment_summary = {"total_experiments": 1, "best_performer": None}
    mock_coding_instance = MagicMock()
    mock_coding_instance.process_all_instructions.return_value = mock_coding_results
    return (
        patch("scheduled_research.generate_state_summary", return_value=mock_state),
        patch("scheduled_research.save_state_summary", return_value=Path("test_state.json")),
        patch("scheduled_research.CodingAgent", return_value=mock_coding_instance),
        patch(
            "scheduled_research.run_all_experiments_parallel",
            return_value=mock_experiment_summary,
        ),
        patch("scheduled_research._refresh_command_center"),
    )


@pytest.fixture(scope="module")
def phase5_cycle_summary(tmp_path_factory: pytest.TempPathFactory):
    """Run scheduled_research.main() once for the whole module.

    Phases 1-4 (state_reader, financial_research, coding_agent,
    experiment_runner) are mocked — this file only cares about Phase 5
    (research_loop) and the cycle summary shape around it. Phase 5 itself
    runs for real.

    Cost: 1 strategy x 1 variant x 2 cached tickers x 3 schedule slots
    (preserve/explore/exploit). The 1/1/1 shrink MUST be applied here:
    this fixture is module-scoped, and conftest's autouse
    `_shrink_sweep_schedule` is function-scoped, so it does not wrap this
    main() call. Cycle 62 profile without this patch: 16 iterations, 22.10s
    setup.
    """
    tmp_path = tmp_path_factory.mktemp("phase5")
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    variants_dir = tmp_path / "variants"
    variants_dir.mkdir()
    (variants_dir / "momentum_v1_fast_cross.json").write_text(json.dumps(_MOMENTUM_VARIANT))

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(scheduled_research, "LOGS_DIR", logs_dir)
        mp.setattr(scheduled_research, "RESULTS_DIR", results_dir)
        # _DEFAULT_RESEARCH_STRATEGIES / _DEFAULT_RESEARCH_RUNS are read once
        # from os.environ at module-import time (scheduled_research.py:50-53)
        # — same binding gotcha as tests/conftest.py's _isolate_results_dir
        # docstring describes for RESULTS_DIR. monkeypatch.setenv() after
        # import would not reach them; patch the module attributes directly.
        mp.setattr(scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", "momentum")
        mp.setattr(scheduled_research, "_DEFAULT_RESEARCH_RUNS", 1)
        mp.setattr(research_loop, "VARIANTS_DIR", variants_dir)
        mp.setattr(research_loop, "RESULTS_DIR", results_dir)
        # Bypass the real ~1637-symbol screener/trend universe:
        # _load_market_data() prefers load_screened_tickers() over the
        # GROWTH/STABLE constants fallback, so patch it directly to 2 real
        # tickers. The real download_data() then runs against those 2,
        # unmocked, hitting the real data/*_5y.csv cache.
        mp.setattr(research_loop, "load_screened_tickers", lambda: (list(_SAMPLE_TICKERS), []))
        mp.setattr(research_loop.ResearchLoop, "_PRESERVE_RUNS", 1, raising=False)
        mp.setattr(research_loop.ResearchLoop, "_EXPLORE_RUNS", 1, raising=False)
        mp.setattr(research_loop.ResearchLoop, "_EXPLOIT_RUNS", 1, raising=False)

        p_state, p_save, p_coding, p_exp, p_refresh = _phase_1_to_4_patches()
        with p_state, p_save, p_coding, p_exp, p_refresh:
            result = scheduled_research.main()

        assert result == 0, "main() should return 0 on success"

        saved_summaries = list(logs_dir.glob("cycle_*.json"))
        assert len(saved_summaries) == 1, "One cycle summary should be saved"

        with open(saved_summaries[0]) as f:
            summary = json.load(f)
        yield summary
    finally:
        mp.undo()


class TestScheduledResearchPhase5Retired:
    """Tests for Phase 5 rebalancer retirement in scheduled_research.py"""

    def test_cycle_summary_status_success_on_completion(self, tmp_path, monkeypatch):
        """Verify cycle_summary["status"] is 'success' after a complete run.

        ResearchLoop is mocked: this assertion is the summary-status
        assignment in scheduled_research._run_scheduled_cycle, not the
        backtest math. Real Phase 5 backtests stay on
        test_rebalancer_phase_marked_retired_not_executed and
        test_all_phases_present_in_summary (shared module fixture).
        """
        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        monkeypatch.setattr(scheduled_research, "LOGS_DIR", logs_dir)
        monkeypatch.setattr(scheduled_research, "RESULTS_DIR", results_dir)
        monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", "momentum")
        monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_RUNS", 1)

        mock_loop = MagicMock()
        mock_loop.run.return_value = {
            "total_runs": 1,
            "keep_count": 1,
            "discard_count": 0,
            "crash_count": 0,
            "all_results": [
                {"status": "keep", "sharpe": 1.0, "composite_score": 1.0},
            ],
        }

        p_state, p_save, p_coding, p_exp, p_refresh = _phase_1_to_4_patches()
        with p_state, p_save, p_coding, p_exp, p_refresh, \
             patch("scheduled_research.ResearchLoop", return_value=mock_loop), \
             patch("scheduled_research._numba_warmup"):
            result = scheduled_research.main()

        assert result == 0, "main() should return 0 on success"
        saved_summaries = list(logs_dir.glob("cycle_*.json"))
        assert len(saved_summaries) == 1, "One cycle summary should be saved"
        with open(saved_summaries[0]) as f:
            summary = json.load(f)
        assert summary["status"] == "success", "Cycle status must be 'success'"

    def test_rebalancer_phase_marked_retired_not_executed(self, phase5_cycle_summary):
        """Verify Phase 5 (research_loop) runs real backtests instead of retired rebalancer.

        Phase 5 was repurposed from a retired rebalancer into a live ResearchLoop
        phase. It should produce a ``research_loop`` entry in the phase summary
        with a real status (``completed``, ``partial_failure``, or ``failed``),
        not the old ``rebalancer`` / ``retired`` pair.

        This is the remaining real e2e: Phase 5 ResearchLoop.run() is unmocked.
        """
        phases = phase5_cycle_summary["phases"]

        phase5 = None
        for phase in phases:
            if phase.get("phase") == "research_loop":
                phase5 = phase
                break

        assert phase5 is not None, "research_loop phase must exist in summary"
        assert phase5["status"] in ("completed", "partial_failure", "failed"), \
            f"research_loop must have a real status, got {phase5['status']!r}"

    def test_research_director_not_imported(self):
        """Verify ResearchDirector is not imported in scheduled_research module."""
        # Check the module's source code to ensure ResearchDirector is not imported
        module_source = scheduled_research.__file__
        with open(module_source) as f:
            source_code = f.read()

        # ResearchDirector should not be imported anywhere in the file
        assert "from research_director import" not in source_code, \
            "ResearchDirector should not be imported in scheduled_research.py"
        assert "import research_director" not in source_code, \
            "research_director module should not be imported in scheduled_research.py"

    def test_all_phases_present_in_summary(self, phase5_cycle_summary):
        """Verify all 5 phases are present in the cycle summary (Phase 5 = research_loop)."""
        phases = phase5_cycle_summary["phases"]
        phase_names = [p["phase"] for p in phases]

        expected_phases = [
            "state_reader",
            "financial_research",
            "coding_agent",
            "experiment_runner",
            "research_loop",
        ]

        assert phase_names == expected_phases, \
            f"Expected phases {expected_phases}, got {phase_names}"
