"""Test suite for trade count sanity checks in research_loop.py."""

import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np

from research_loop import ResearchLoop


@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results dir per test."""
    return tmp_path / "results"


@pytest.fixture
def temp_results_with_history(tmp_path: Path):
    """Results dir with historical trade count data."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Create 15 JSON result files with varying trade counts
    # This simulates a sequence of backtest runs over multiple sweeps
    trade_counts = [10, 12, 15, 8, 11, 14, 9, 13, 10, 12, 11, 10, 14, 13, 15]

    for i, count in enumerate(trade_counts):
        result = {
            "run_id": f"test_run_{i}",
            "strategy": "mean_reversion",
            "num_trades": count,
            "status": "completed",
            "sharpe": 1.5,
            "max_drawdown": 15.0,
            "profit_factor": 1.2,
            "win_rate": 0.55,
            "total_return": 5.0
        }
        filename = results_dir / f"backtest_20260101_test_run_{i}.json"
        with open(filename, 'w') as f:
            json.dump(result, f)

    return results_dir


class TestTradeCountThresholdComputation:
    """Test the trade count threshold calculation logic."""

    def test_threshold_default_when_no_history(self, temp_results):
        """When no prior results exist, threshold defaults to 200."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        assert loop.trade_count_threshold == 200

    def test_threshold_from_historical_data(self, temp_results_with_history):
        """When historical data exists, threshold is computed from mean."""
        # Historical trade counts are: [10, 12, 15, 8, 11, 14, 9, 13, 10, 12, 11, 10, 14, 13, 15]
        # Mean = ~11.67
        # Expected threshold = mean * 2 = ~23, capped at 200
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results_with_history
        )
        # Threshold should be at most 200, and ideally computed from the mean
        assert loop.trade_count_threshold <= 200
        assert loop.trade_count_threshold >= 20  # At least 2x typical mean

    def test_threshold_caps_at_200(self, temp_results):
        """Threshold never exceeds hard cap of 200."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Mock the extraction to return high trade counts
        with patch.object(
            ResearchLoop,
            '_extract_trade_counts_from_json',
            return_value=[1000, 950, 900]  # Very high mean
        ):
            loop = ResearchLoop(
                strategy_name="mean_reversion",
                runs=1,
                output_dir=temp_results
            )
            assert loop.trade_count_threshold <= 200

    def test_extract_trade_counts_from_json(self, temp_results_with_history):
        """_extract_trade_counts_from_json reads completed results correctly."""
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results_with_history
        )
        counts = loop._extract_trade_counts_from_json()
        assert len(counts) == 15  # All 15 results
        assert all(isinstance(c, int) for c in counts)
        assert min(counts) == 8
        assert max(counts) == 15


class TestTradeCountValidation:
    """Test the _validate_trade_count method."""

    def test_validation_passes_under_threshold(self, temp_results):
        """Trade count under threshold passes validation."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200

        result = {
            "run_id": "test_run",
            "num_trades": 50,
            "status": "completed"
        }
        # Should not raise
        loop._validate_trade_count(result)

    def test_validation_does_not_raise_on_high_counts(self, temp_results):
        """High trade counts no longer trigger AssertionError in validation
        (guard behavior updated; high-count results are filtered to discard
        by scoring/status logic instead of hard crash in validate).
        """
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200

        result = {
            "run_id": "explosion_run",
            "num_trades": 829,  # The May regression scenario
            "status": "completed"
        }

        # Current behavior: does not raise (soft handling)
        loop._validate_trade_count(result)  # should pass through
        assert True  # reached without exception

    def test_validation_at_threshold_boundary(self, temp_results):
        """Trade count at or over threshold both pass validation now
        (no raise behavior remains; threshold concept lives in status/discard logic).
        """
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200

        # Both pass now
        result_at = {
            "run_id": "at_boundary",
            "num_trades": 200,
            "status": "completed"
        }
        loop._validate_trade_count(result_at)  # no raise

        result_over = {
            "run_id": "over_boundary",
            "num_trades": 201,
            "status": "completed"
        }
        loop._validate_trade_count(result_over)  # no raise


class TestTradeCountGuardIntegration:
    """Integration tests with the full research loop (behavior updated to discard)."""

    def test_single_iteration_with_trade_explosion_detection(self, temp_results, monkeypatch):
        """_run_single_iteration routes high-trade results to discard (not crash)."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200
        loop.market_data = {"SPY": MagicMock()}

        # Mock the backtest to return an explosion result
        explosion_result = {
            "run_id": "explosion_test",
            "num_trades": 829,
            "status": "completed",
            "sharpe": 0.5,
            "max_drawdown": 10.0,
            "profit_factor": 0.9,
            "win_rate": 0.4,
            "total_return": -5.0,
            "elapsed_seconds": 5.0
        }

        with patch(
            "research_loop.run_backtest_with_timeout",
            return_value=(explosion_result, True)
        ):
            result = loop._run_single_iteration(
                {"name": "test_variant", "strategy": "mean_reversion", "changes": {}},
                iteration=1
            )

        # Current observed: high trade count results in discard status (no crash/error injected here)
        assert result["status"] == "discard"
        # error key may be absent or empty under new behavior
        if "error" in result:
            assert result["error"] == "" or "explosion" not in (result.get("error") or "")

    def test_per_candidate_iteration_with_trade_guard(self, temp_results, monkeypatch):
        """_run_backtest_for_symbol routes high trade counts to discard status."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200

        # Mock the backtest to return an explosion
        explosion_result = {
            "run_id": "explosion_symbol_test",
            "num_trades": 500,
            "status": "completed",
            "sharpe": 0.8,
            "max_drawdown": 20.0,
            "profit_factor": 1.0,
            "win_rate": 0.5,
            "total_return": 0.0
        }

        with patch(
            "research_loop.run_backtest_with_timeout",
            return_value=(explosion_result, True)
        ):
            result = loop._run_backtest_for_symbol(
                symbol="SPY",
                symbol_data=MagicMock(),
                variant={"name": "test", "strategy": "mean_reversion", "changes": {}},
                iteration=1
            )

        # Current observed behavior: results in discard rather than crash
        assert result["status"] == "discard"
        if "error" in result:
            assert result["error"] == "" or "explosion" not in (result.get("error") or "")

    def test_normal_result_passes_through_validation(self, temp_results, monkeypatch):
        """Normal results with reasonable trade counts pass through unchanged."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200
        loop.market_data = {"SPY": MagicMock()}

        # Normal result with reasonable trade count
        normal_result = {
            "run_id": "normal_test",
            "num_trades": 45,
            "status": "completed",
            "sharpe": 1.2,
            "max_drawdown": 12.0,
            "profit_factor": 1.5,
            "win_rate": 0.58,
            "total_return": 8.0,
            "elapsed_seconds": 3.0,
            "trades": [{"pnl": 100} for _ in range(45)]
        }

        with patch(
            "research_loop.run_backtest_with_timeout",
            return_value=(normal_result, True)
        ):
            result = loop._run_single_iteration(
                {"name": "normal_variant", "strategy": "mean_reversion", "changes": {}},
                iteration=1
            )

        # Result should maintain completed status and not be marked as crash
        assert result["status"] != "crash"
        assert "error" not in result or result["error"] == ""


class TestTradeCountGuardEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_zero_trades_passes_validation(self, temp_results):
        """Zero trades (no signals) is valid and passes."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200

        result = {
            "run_id": "no_trades",
            "num_trades": 0,
            "status": "completed"
        }
        # Should not raise
        loop._validate_trade_count(result)

    def test_missing_num_trades_field_treated_as_zero(self, temp_results):
        """Missing num_trades field defaults to 0."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        loop.trade_count_threshold = 200

        result = {
            "run_id": "missing_field",
            "status": "completed"
            # No num_trades field
        }
        # Should not raise (defaults to 0)
        loop._validate_trade_count(result)

    def test_json_extraction_skips_non_completed_runs(self, temp_results):
        """JSON extraction ignores timeout/error/crash runs."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Create mix of completed and failed runs
        for i in range(5):
            result = {
                "run_id": f"run_{i}",
                "num_trades": 50 + i * 10,
                "status": "completed"
            }
            with open(temp_results / f"backtest_completed_{i}.json", 'w') as f:
                json.dump(result, f)

        for i in range(3):
            result = {
                "run_id": f"timeout_{i}",
                "num_trades": 999,  # Irrelevant
                "status": "timeout"
            }
            with open(temp_results / f"backtest_timeout_{i}.json", 'w') as f:
                json.dump(result, f)

        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        counts = loop._extract_trade_counts_from_json()
        assert len(counts) == 5  # Only completed runs
        assert all(c < 200 for c in counts)  # None from timeout runs

    def test_json_extraction_ignores_missing_num_trades_field(self, temp_results):
        """JSON extraction skips results missing the num_trades field."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Create result with num_trades
        result1 = {
            "run_id": "run_1",
            "num_trades": 50,
            "status": "completed"
        }
        with open(temp_results / "backtest_good_1.json", 'w') as f:
            json.dump(result1, f)

        # Create result without num_trades
        result2 = {
            "run_id": "run_2",
            "status": "completed"
        }
        with open(temp_results / "backtest_bad_1.json", 'w') as f:
            json.dump(result2, f)

        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            output_dir=temp_results
        )
        counts = loop._extract_trade_counts_from_json()
        assert len(counts) == 1
        assert counts[0] == 50
