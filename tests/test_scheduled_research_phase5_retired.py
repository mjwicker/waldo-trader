"""Tests for scheduled_research.py Phase 5 rebalancer retirement.

Validates that:
  - Phase 5 (Rebalancer) is retired and no longer calls ResearchDirector._run_rebalancer()
  - cycle_summary["status"] reports "success" at the end of a complete run
  - The rebalancer phase is marked as "retired" in the cycle summary
  - No TypeError from stale Champion schema occurs

3 of 4 tests call the real scheduled_research.main(), which runs Phase 5's
actual ResearchLoop backtest (unmocked, ~15-20 min per test with the default
WALDO_TRADER_RESEARCH_RUNS=12) — marked @pytest.mark.slow so the fast tier
doesn't run them.
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
from datetime import datetime

import scheduled_research


@pytest.fixture
def temp_logs_dir(tmp_path: Path):
    """Isolated logs dir per test."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(exist_ok=True)
    return logs_dir


class TestScheduledResearchPhase5Retired:
    """Tests for Phase 5 rebalancer retirement in scheduled_research.py"""

    @pytest.mark.slow
    def test_cycle_summary_status_success_on_completion(self, temp_logs_dir):
        """Verify cycle_summary["status"] is 'success' after a complete run."""
        mock_state = {
            "alpaca": {"status": "connected"},
            "logs": {"total_experiments_count": 10}
        }

        mock_coding_results = {
            "total_variants_implemented": 5
        }

        mock_experiment_summary = {
            "total_experiments": 3,
            "best_performer": {
                "experiment_id": "test_exp_1",
                "composite_score": 1.5
            }
        }

        with patch("scheduled_research.LOGS_DIR", temp_logs_dir):
            with patch("scheduled_research.generate_state_summary") as mock_gen_state:
                with patch("scheduled_research.save_state_summary") as mock_save_state:
                    with patch("scheduled_research.CodingAgent") as mock_coding_agent_class:
                        with patch("scheduled_research.run_all_experiments_parallel") as mock_run_exp:
                            mock_gen_state.return_value = mock_state
                            mock_save_state.return_value = Path("test_state.json")

                            mock_coding_instance = MagicMock()
                            mock_coding_instance.process_all_instructions.return_value = mock_coding_results
                            mock_coding_agent_class.return_value = mock_coding_instance

                            mock_run_exp.return_value = mock_experiment_summary

                            # Run the main function
                            result = scheduled_research.main()

                            # Should exit successfully
                            assert result == 0, "main() should return 0 on success"

                            # Verify cycle summary was saved
                            saved_summaries = list(temp_logs_dir.glob("cycle_*.json"))
                            assert len(saved_summaries) == 1, "One cycle summary should be saved"

                            # Load and verify the summary
                            with open(saved_summaries[0]) as f:
                                summary = json.load(f)

                            assert summary["status"] == "success", "Cycle status must be 'success'"

    @pytest.mark.slow
    def test_rebalancer_phase_marked_retired_not_executed(self, temp_logs_dir):
        """Verify Phase 5 (research_loop) runs real backtests instead of retired rebalancer.

        Phase 5 was repurposed from a retired rebalancer into a live ResearchLoop
        phase.  It should produce a ``research_loop`` entry in the phase summary
        with a real status (``completed``, ``partial_failure``, or ``failed``),
        not the old ``rebalancer`` / ``retired`` pair.
        """
        mock_state = {
            "alpaca": {"status": "connected"},
            "logs": {"total_experiments_count": 5}
        }

        mock_coding_results = {
            "total_variants_implemented": 3
        }

        mock_experiment_summary = {
            "total_experiments": 2,
            "best_performer": None
        }

        with patch("scheduled_research.LOGS_DIR", temp_logs_dir):
            with patch("scheduled_research.generate_state_summary") as mock_gen_state:
                with patch("scheduled_research.save_state_summary") as mock_save_state:
                    with patch("scheduled_research.CodingAgent") as mock_coding_agent_class:
                        with patch("scheduled_research.run_all_experiments_parallel") as mock_run_exp:
                            mock_gen_state.return_value = mock_state
                            mock_save_state.return_value = Path("test_state.json")

                            mock_coding_instance = MagicMock()
                            mock_coding_instance.process_all_instructions.return_value = mock_coding_results
                            mock_coding_agent_class.return_value = mock_coding_instance

                            mock_run_exp.return_value = mock_experiment_summary

                            # Run the main function
                            result = scheduled_research.main()

                            # Should exit successfully
                            assert result == 0, "main() should return 0 on success"

                            # Verify cycle summary was saved
                            saved_summaries = list(temp_logs_dir.glob("cycle_*.json"))
                            assert len(saved_summaries) == 1, "One cycle summary should be saved"

                            # Load and verify the summary
                            with open(saved_summaries[0]) as f:
                                summary = json.load(f)

                            # Verify Phase 5 exists as research_loop with a real status
                            assert "phases" in summary, "Summary must contain phases list"
                            phases = summary["phases"]

                            # Find the research_loop phase (was: rebalancer, repurposed)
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

    @pytest.mark.slow
    def test_all_phases_present_in_summary(self, temp_logs_dir):
        """Verify all 5 phases are present in the cycle summary (Phase 5 = research_loop)."""
        mock_state = {
            "alpaca": {"status": "connected"},
            "logs": {"total_experiments_count": 1}
        }

        mock_coding_results = {
            "total_variants_implemented": 1
        }

        mock_experiment_summary = {
            "total_experiments": 1,
            "best_performer": None
        }

        with patch("scheduled_research.LOGS_DIR", temp_logs_dir):
            with patch("scheduled_research.generate_state_summary") as mock_gen_state:
                with patch("scheduled_research.save_state_summary") as mock_save_state:
                    with patch("scheduled_research.CodingAgent") as mock_coding_agent_class:
                        with patch("scheduled_research.run_all_experiments_parallel") as mock_run_exp:
                            mock_gen_state.return_value = mock_state
                            mock_save_state.return_value = Path("test_state.json")

                            mock_coding_instance = MagicMock()
                            mock_coding_instance.process_all_instructions.return_value = mock_coding_results
                            mock_coding_agent_class.return_value = mock_coding_instance

                            mock_run_exp.return_value = mock_experiment_summary

                            # Run the main function
                            result = scheduled_research.main()

                            # Should exit successfully
                            assert result == 0, "main() should return 0 on success"

                            # Verify cycle summary was saved
                            saved_summaries = list(temp_logs_dir.glob("cycle_*.json"))
                            assert len(saved_summaries) == 1, "One cycle summary should be saved"

                            # Load and verify the summary
                            with open(saved_summaries[0]) as f:
                                summary = json.load(f)

                            # Verify all 5 phases are present
                            phases = summary["phases"]
                            phase_names = [p["phase"] for p in phases]

                            expected_phases = [
                                "state_reader",
                                "financial_research",
                                "coding_agent",
                                "experiment_runner",
                                "research_loop"
                            ]

                            assert phase_names == expected_phases, \
                                f"Expected phases {expected_phases}, got {phase_names}"
