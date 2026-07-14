"""exp_* Sharpe must share portfolio scale; UNIT_ERROR guards impossible values."""

from __future__ import annotations

import pandas as pd
import pytest

from experiment_runner import (
    SHARPE_UNIT_SANITY_BOUND,
    _tag_unit_error,
    run_single_experiment,
)


def test_tag_unit_error_flags_impossible_sharpe():
    result = _tag_unit_error({"experiment_id": "exp_test", "sharpe": 994.0})
    assert result["status"] == "UNIT_ERROR"
    assert "994" in result["status_reason"]
    assert "sanity bound" in result["status_reason"]


def test_tag_unit_error_passes_portfolio_scale_sharpe():
    result = _tag_unit_error({"experiment_id": "exp_test", "sharpe": 1.42, "status": "ok"})
    assert result["status"] == "ok"
    assert "status_reason" not in result or "UNIT_ERROR" not in str(result.get("status_reason", ""))


def test_tag_unit_error_bound_is_20():
    assert SHARPE_UNIT_SANITY_BOUND == 20.0
    just_under = _tag_unit_error({"experiment_id": "x", "sharpe": 20.0, "status": "ok"})
    assert just_under["status"] == "ok"
    just_over = _tag_unit_error({"experiment_id": "x", "sharpe": 20.01})
    assert just_over["status"] == "UNIT_ERROR"


def _tiny_market_data(n: int = 80) -> dict:
    """Synthetic OHLCV with real variance so Backtester can compute a finite Sharpe."""
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    # Mild random walk — not a linear ramp
    prices = [100.0]
    for i in range(1, n):
        prices.append(prices[-1] * (1.0 + (0.002 if i % 3 else -0.0015)))
    df = pd.DataFrame(
        {
            "Close": prices,
            "Volume": [1_000_000] * n,
        },
        index=idx,
    )
    return {"AAA": df}


def test_run_single_experiment_uses_backtester_not_linear_stub():
    """Real path must not produce the old 500–1300 linear-curve Sharpes."""
    market = _tiny_market_data()
    variant = {
        "name": "v1_rsi_25",
        "strategy": "mean_reversion",
        "changes": {"rsi_oversold": 25},
        "description": "test",
    }
    result = run_single_experiment(variant, market, "exp_unit_test_001")
    assert result["experiment_id"] == "exp_unit_test_001"
    assert abs(result["sharpe"]) <= SHARPE_UNIT_SANITY_BOUND or result.get("status") == "UNIT_ERROR"
    # Linear stub always produced max_drawdown==0 and win_rate==1.0 with inf PF.
    # Real backtests may still hit edge cases; the hard requirement is scale.
    if result.get("status") != "error":
        assert abs(float(result["sharpe"])) < 100.0, (
            f"Sharpe {result['sharpe']} still looks like the synthetic-curve bug"
        )


def test_run_single_experiment_empty_market_is_error_not_unit():
    result = run_single_experiment(
        {"name": "x", "strategy": "mean_reversion", "changes": {}},
        {},
        "exp_empty",
    )
    assert result["status"] == "error"
    assert result["sharpe"] == 0.0
