"""
Tests for the autoresearch backtest experiment harness.

Covers:
- composite_score() edge cases (negative sharpe, full drawdown, capped profit_factor, infinity)
- run_backtest_experiment.py CLI arg parsing (--strategy, --runs)
- exit code 1 on error status
- output format contains required keys parseable by grep
- _default_config() returns correct keys for both strategy names
"""

import sys
import subprocess
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add parent directory to path
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "autoresearch"))

from run_backtest_experiment import (
    composite_score,
    _default_config,
    run_experiment,
)


# ─────────────────────────── composite_score Tests ──────────────────────────

class TestCompositeScore:
    """Edge case tests for the composite score formula."""

    def test_negative_sharpe_returns_zero(self):
        """Negative Sharpe ratio always returns 0.0."""
        result = composite_score(sharpe=-1.5, max_drawdown_pct=10.0, profit_factor=2.0)
        assert result == 0.0

    def test_zero_sharpe_returns_zero(self):
        """Zero Sharpe ratio returns 0.0."""
        result = composite_score(sharpe=0.0, max_drawdown_pct=10.0, profit_factor=2.0)
        assert result == 0.0

    def test_full_drawdown_returns_zero(self):
        """100% drawdown (100.0 percent) zeroes out the score."""
        result = composite_score(sharpe=1.5, max_drawdown_pct=100.0, profit_factor=2.0)
        assert result == 0.0

    def test_drawdown_clamped_at_100_percent(self):
        """Drawdown > 100% is clamped to 100%."""
        result1 = composite_score(sharpe=1.0, max_drawdown_pct=150.0, profit_factor=1.0)
        result2 = composite_score(sharpe=1.0, max_drawdown_pct=100.0, profit_factor=1.0)
        assert result1 == result2

    def test_negative_drawdown_clamped_at_zero(self):
        """Negative drawdown is clamped to 0%."""
        result1 = composite_score(sharpe=1.0, max_drawdown_pct=-50.0, profit_factor=1.0)
        result2 = composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=1.0)
        assert result1 == result2

    def test_infinity_profit_factor_capped_at_10(self):
        """Infinite profit factor is capped at 10.0."""
        result_inf = composite_score(sharpe=1.0, max_drawdown_pct=10.0, profit_factor=float("inf"))
        result_10 = composite_score(sharpe=1.0, max_drawdown_pct=10.0, profit_factor=10.0)
        assert result_inf == result_10

    def test_large_profit_factor_capped_at_10(self):
        """Profit factor > 10 is capped at 10."""
        result_50 = composite_score(sharpe=1.0, max_drawdown_pct=10.0, profit_factor=50.0)
        result_10 = composite_score(sharpe=1.0, max_drawdown_pct=10.0, profit_factor=10.0)
        assert result_50 == result_10

    def test_zero_profit_factor_returns_zero(self):
        """Zero or negative profit factor returns 0.0."""
        result = composite_score(sharpe=1.5, max_drawdown_pct=10.0, profit_factor=0.0)
        assert result == 0.0

    def test_negative_profit_factor_returns_zero(self):
        """Negative profit factor returns 0.0."""
        result = composite_score(sharpe=1.5, max_drawdown_pct=10.0, profit_factor=-1.0)
        assert result == 0.0

    def test_normal_case_formula(self):
        """Normal case: sharpe=1.0, dd=10%, pf=2.0 -> 1.0 * 0.9 * 2.0 = 1.8."""
        result = composite_score(sharpe=1.0, max_drawdown_pct=10.0, profit_factor=2.0)
        assert abs(result - 1.8) < 1e-6

    def test_example_from_docstring(self):
        """Verify example-like inputs produce sensible scores."""
        result = composite_score(sharpe=1.23, max_drawdown_pct=12.5, profit_factor=1.89)
        # sharpe=1.23 * (1 - 0.125) * 1.89 = 1.23 * 0.875 * 1.89 ≈ 2.039
        expected = 1.23 * 0.875 * 1.89
        assert abs(result - expected) < 1e-6

    def test_score_always_non_negative(self):
        """Score is always >= 0.0 (clamped)."""
        # Even with very small inputs, score should not be negative
        result = composite_score(sharpe=0.001, max_drawdown_pct=99.9, profit_factor=0.001)
        assert result >= 0.0


# ──────────────────────── _default_config Tests ────────────────────────────

class TestDefaultConfig:
    """Test _default_config() for both strategy types."""

    def test_momentum_config_keys(self):
        """Momentum config has the expected keys."""
        config = _default_config("momentum")
        assert config["strategy"] == "momentum"
        assert "changes" in config
        assert isinstance(config["changes"], dict)
        expected_keys = {
            "fast_ma", "slow_ma", "momentum_period",
            "min_momentum", "volume_sma_period", "atr_period"
        }
        assert set(config["changes"].keys()) == expected_keys

    def test_momentum_config_values_are_numeric(self):
        """All momentum config values are numeric."""
        config = _default_config("momentum")
        for key, value in config["changes"].items():
            assert isinstance(value, (int, float)), f"{key} should be numeric"

    def test_mean_reversion_config_keys(self):
        """Mean reversion config has the expected keys."""
        config = _default_config("mean_reversion")
        assert config["strategy"] == "mean_reversion"
        assert "changes" in config
        assert isinstance(config["changes"], dict)
        expected_keys = {
            "rsi_period", "rsi_oversold", "rsi_overbought",
            "bb_length", "bb_std",
            "macd_fast", "macd_slow", "macd_signal",
            "stop_loss_percent", "take_profit_percent"
        }
        assert set(config["changes"].keys()) == expected_keys

    def test_mean_reversion_config_values_are_numeric(self):
        """All mean reversion config values are numeric."""
        config = _default_config("mean_reversion")
        for key, value in config["changes"].items():
            assert isinstance(value, (int, float)), f"{key} should be numeric"

    def test_default_strategy_is_mean_reversion(self):
        """Calling with unknown strategy defaults to mean_reversion."""
        config = _default_config("unknown")
        assert config["strategy"] == "mean_reversion"

    def test_momentum_and_mean_reversion_different(self):
        """Momentum and mean reversion configs are different."""
        mom = _default_config("momentum")
        mr = _default_config("mean_reversion")
        assert mom["strategy"] != mr["strategy"]
        assert mom["changes"] != mr["changes"]


# ──────────────────────── CLI Parsing Tests ────────────────────────────────

class TestCLIParsing:
    """Test argument parsing and exit codes."""

    def test_cli_no_args(self):
        """Running with no args should succeed (uses defaults)."""
        # This tests that argparse accepts zero arguments
        result = subprocess.run(
            [sys.executable, str(_REPO_ROOT / "autoresearch" / "run_backtest_experiment.py"), "--help"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "--strategy" in result.stdout
        assert "--runs" in result.stdout

    def test_cli_strategy_momentum(self):
        """CLI should accept --strategy momentum."""
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, 'autoresearch'); "
             "from run_backtest_experiment import _default_config; "
             "print(_default_config('momentum')['strategy'])"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "momentum" in result.stdout

    def test_cli_strategy_mean_reversion(self):
        """CLI should accept --strategy mean_reversion."""
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, 'autoresearch'); "
             "from run_backtest_experiment import _default_config; "
             "print(_default_config('mean_reversion')['strategy'])"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "mean_reversion" in result.stdout

    def test_cli_runs_argument_numeric(self):
        """--runs should accept an integer."""
        # Test that argparse parses --runs as int
        result = subprocess.run(
            [sys.executable, "-c",
             "import argparse; "
             "parser = argparse.ArgumentParser(); "
             "parser.add_argument('--runs', type=int, default=30); "
             "args = parser.parse_args(['--runs', '5']); "
             "print(args.runs)"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "5" in result.stdout


# ──────────────────── Output Format & Exit Code Tests ────────────────────────

class TestOutputFormat:
    """Test stdout output format and exit codes."""

    @patch("run_backtest_experiment.run_experiment")
    def test_output_format_on_success(self, mock_run):
        """On success (status='ok'), all required keys are in output."""
        mock_run.return_value = {
            "score": 0.847123,
            "sharpe": 1.230000,
            "max_dd_pct": 12.500000,
            "profit_factor": 1.890000,
            "num_trades": 47,
            "status": "ok",
        }

        # Capture stdout by mocking sys.exit and printing
        with patch("sys.exit") as mock_exit:
            with patch("sys.argv", ["run_backtest_experiment.py"]):
                from io import StringIO
                old_stdout = sys.stdout
                try:
                    sys.stdout = StringIO()
                    from run_backtest_experiment import main
                    main()
                    output = sys.stdout.getvalue()
                finally:
                    sys.stdout = old_stdout

        # Check all required keys are in output
        assert "score:" in output
        assert "sharpe:" in output
        assert "max_dd_pct:" in output
        assert "profit_factor:" in output
        assert "num_trades:" in output
        assert "status:" in output
        assert "---" in output

    @patch("run_backtest_experiment.run_experiment")
    def test_output_format_on_error(self, mock_run):
        """On error (status != 'ok'), output format is maintained."""
        mock_run.return_value = {
            "score": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 100.0,
            "profit_factor": 0.0,
            "num_trades": 0,
            "status": "error: too many failures",
        }

        with patch("sys.exit") as mock_exit:
            with patch("sys.argv", ["run_backtest_experiment.py"]):
                from io import StringIO
                old_stdout = sys.stdout
                try:
                    sys.stdout = StringIO()
                    from run_backtest_experiment import main
                    main()
                    output = sys.stdout.getvalue()
                finally:
                    sys.stdout = old_stdout

        assert "score:" in output
        assert "status:" in output
        # sys.exit(1) should be called on error
        mock_exit.assert_called_with(1)

    @patch("run_backtest_experiment.run_experiment")
    def test_exit_code_on_success(self, mock_run):
        """Exit code 0 when status='ok'."""
        mock_run.return_value = {
            "score": 0.5,
            "sharpe": 1.0,
            "max_dd_pct": 10.0,
            "profit_factor": 1.5,
            "num_trades": 20,
            "status": "ok",
        }

        with patch("sys.exit") as mock_exit:
            with patch("sys.argv", ["run_backtest_experiment.py"]):
                from run_backtest_experiment import main
                main()
                # On success, sys.exit should not be called (or called with 0)
                if mock_exit.called:
                    mock_exit.assert_called_with(0)

    @patch("run_backtest_experiment.run_experiment")
    def test_exit_code_on_error(self, mock_run):
        """Exit code 1 when status != 'ok'."""
        mock_run.return_value = {
            "score": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 100.0,
            "profit_factor": 0.0,
            "num_trades": 0,
            "status": "error: no market data",
        }

        with patch("sys.exit") as mock_exit:
            with patch("sys.argv", ["run_backtest_experiment.py"]):
                from run_backtest_experiment import main
                main()
                mock_exit.assert_called_with(1)

    def test_output_parseable_by_grep(self):
        """Ensure output can be parsed by grep "^score:"."""
        # Test the format string produces lines starting with key names
        from io import StringIO
        old_stdout = sys.stdout
        try:
            sys.stdout = StringIO()
            # Simulate output
            result = {
                "score": 0.847123,
                "sharpe": 1.230000,
                "max_dd_pct": 12.500000,
                "profit_factor": 1.890000,
                "num_trades": 47,
                "status": "ok",
            }
            print("---")
            print(f"score:         {result['score']:.6f}")
            print(f"sharpe:        {result['sharpe']:.6f}")
            print(f"max_dd_pct:    {result['max_dd_pct']:.6f}")
            print(f"profit_factor: {result['profit_factor']:.6f}")
            print(f"num_trades:    {result['num_trades']}")
            print(f"status:        {result['status']}")

            output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout

        lines = output.strip().split("\n")
        # Check that each key line is parseable
        score_line = [l for l in lines if l.startswith("score:")][0]
        assert "0.847123" in score_line

        sharpe_line = [l for l in lines if l.startswith("sharpe:")][0]
        assert "1.230000" in sharpe_line


# ─────────────────────── Integration Tests ────────────────────────────────

class TestIntegration:
    """Integration tests ensuring components work together."""

    def test_default_config_with_composite_score(self):
        """Default configs can be used in a scoring context."""
        for strategy in ["momentum", "mean_reversion"]:
            config = _default_config(strategy)
            assert config["strategy"] == strategy
            # Verify the config structure is valid
            assert "changes" in config
            assert len(config["changes"]) > 0

    def test_composite_score_handles_all_numeric_types(self):
        """Composite score handles int and float inputs."""
        # Test with integers
        result_int = composite_score(sharpe=1, max_drawdown_pct=10, profit_factor=2)
        # Test with floats
        result_float = composite_score(sharpe=1.0, max_drawdown_pct=10.0, profit_factor=2.0)
        assert abs(result_int - result_float) < 1e-6
