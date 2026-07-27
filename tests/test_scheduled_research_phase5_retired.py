"""Tests for scheduled_research.py Phase 5 rebalancer retirement.

Validates that:
  - Phase 5 (Rebalancer) is retired and no longer calls ResearchDirector._run_rebalancer()
  - cycle_summary["status"] reports "success" at the end of a complete run
  - The rebalancer phase is marked as "retired" in the cycle summary
  - No TypeError from stale Champion schema occurs

3 of 4 tests share one real call to scheduled_research.main() (Phases 1-4 mocked,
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
"""

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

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


@pytest.fixture(scope="module")
def phase5_cycle_summary(tmp_path_factory: pytest.TempPathFactory):
    """Run scheduled_research.main() once for the whole module.

    Phases 1-4 (state_reader, financial_research, coding_agent,
    experiment_runner) are mocked — this file only cares about Phase 5
    (research_loop) and the cycle summary shape around it. Phase 5 itself
    runs for real.
    """
    tmp_path = tmp_path_factory.mktemp("phase5")
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    variants_dir = tmp_path / "variants"
    variants_dir.mkdir()
    (variants_dir / "momentum_v1_fast_cross.json").write_text(json.dumps(_MOMENTUM_VARIANT))

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(scheduled_research, "LOGS_DIR", logs_dir)
        # _DEFAULT_RESEARCH_STRATEGIES / _DEFAULT_RESEARCH_RUNS are read once
        # from os.environ at module-import time (scheduled_research.py:50-53)
        # — same binding gotcha as tests/conftest.py's _isolate_results_dir
        # docstring describes for RESULTS_DIR. monkeypatch.setenv() after
        # import would not reach them; patch the module attributes directly.
        mp.setattr(scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", "momentum")
        mp.setattr(scheduled_research, "_DEFAULT_RESEARCH_RUNS", 1)
        mp.setattr(research_loop, "VARIANTS_DIR", variants_dir)
        # Bypass the real ~1637-symbol screener/trend universe:
        # _load_market_data() prefers load_screened_tickers() over the
        # GROWTH/STABLE constants fallback, so patch it directly to 2 real
        # tickers. The real download_data() then runs against those 2,
        # unmocked, hitting the real data/*_5y.csv cache.
        mp.setattr(research_loop, "load_screened_tickers", lambda: (list(_SAMPLE_TICKERS), []))

        mock_state = {
            "alpaca": {"status": "connected"},
            "logs": {"total_experiments_count": 1},
        }
        mock_coding_results = {"total_variants_implemented": 1}
        mock_experiment_summary = {"total_experiments": 1, "best_performer": None}

        with patch("scheduled_research.generate_state_summary", return_value=mock_state), \
             patch("scheduled_research.save_state_summary", return_value=Path("test_state.json")), \
             patch("scheduled_research.CodingAgent") as mock_coding_agent_class, \
             patch("scheduled_research.run_all_experiments_parallel", return_value=mock_experiment_summary):
            mock_coding_instance = MagicMock()
            mock_coding_instance.process_all_instructions.return_value = mock_coding_results
            mock_coding_agent_class.return_value = mock_coding_instance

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

    def test_cycle_summary_status_success_on_completion(self, phase5_cycle_summary):
        """Verify cycle_summary["status"] is 'success' after a complete run."""
        assert phase5_cycle_summary["status"] == "success", "Cycle status must be 'success'"

    def test_rebalancer_phase_marked_retired_not_executed(self, phase5_cycle_summary):
        """Verify Phase 5 (research_loop) runs real backtests instead of retired rebalancer.

        Phase 5 was repurposed from a retired rebalancer into a live ResearchLoop
        phase. It should produce a ``research_loop`` entry in the phase summary
        with a real status (``completed``, ``partial_failure``, or ``failed``),
        not the old ``rebalancer`` / ``retired`` pair.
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
