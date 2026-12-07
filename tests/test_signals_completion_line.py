"""Completion line must not invent Signals: 0 (T-TRADER-SIGNALS-FIELD-1)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from research_loop import ResearchLoop


def test_completion_line_does_not_read_missing_signal_count_as_zero(tmp_path: Path, capsys):
    """Trades exist and num_signals_generated was never stored. Do not print Signals: 0."""
    output_dir = tmp_path / "results"
    output_dir.mkdir()
    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=1,
        output_dir=output_dir,
    )
    loop.market_data = {"SPY": MagicMock()}

    finished = {
        "run_id": "signals_field",
        "num_trades": 3,
        "status": "completed",
        "sharpe": 1.1,
        "max_drawdown": 5.0,
        "profit_factor": 1.4,
        "win_rate": 0.6,
        "total_return": 4.0,
        "trades": [{"pnl": 10.0}, {"pnl": -2.0}, {"pnl": 4.0}],
    }
    assert "num_signals_generated" not in finished

    with patch(
        "research_loop.run_backtest_with_timeout",
        return_value=(finished, True),
    ):
        result = loop._run_single_iteration(
            {"name": "signals_variant", "strategy": "mean_reversion", "changes": {}},
            iteration=1,
        )

    captured = capsys.readouterr().out
    assert len(result.get("trades", [])) == 3
    assert "Signals: 0" not in captured
    assert "Signals:" not in captured
    assert "Trades: 3" in captured
    # Keep/discard is unchanged. A missing signal count is not a failed strategy.
    assert result["status"] in ("keep", "discard")
