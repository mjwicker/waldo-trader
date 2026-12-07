"""exp_* Sharpe must share portfolio scale; UNIT_ERROR guards impossible values."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from backtest import Backtester
from experiment_runner import (
    SHARPE_UNIT_SANITY_BOUND,
    _market_data_to_historical,
    _tag_unit_error,
    run_single_experiment,
)
from prepare import CHAMPION_ALLOCATION, SIMULATED_CAPITAL
from strategies.base import BaseStrategy, TradeSignal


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


class _RoundTripStrategy(BaseStrategy):
    """Buy once, then sell the position, so the real backtester closes a trade."""

    def __init__(self):
        super().__init__("RoundTrip", {})
        self._bars = 0

    def generate_signals(self, market_data):
        self._bars += 1
        symbol = ""
        price = 0.0
        bar_time = datetime(2024, 1, 1)
        for key, payload in market_data.items():
            if not isinstance(payload, dict) or not payload.get("prices"):
                continue
            symbol = str(key)
            price = float(payload["prices"][-1])
            raw_time = payload.get("bar_time")
            if isinstance(raw_time, datetime):
                bar_time = raw_time
            break
        if not symbol or price <= 0:
            return []
        action = ""
        if self._bars == 6:
            action = "buy"
        elif self._bars == 14:
            action = "sell"
        if not action:
            return []
        return [
            TradeSignal(
                symbol=symbol,
                action=action,
                quantity=0,
                price=price,
                reason=f"test {action}",
                timestamp=bar_time,
            )
        ]


def test_run_single_experiment_stores_backtest_total_trades(monkeypatch):
    """A new exp result stores BacktestMetrics.total_trades, not a missed num_trades of 0."""
    monkeypatch.setattr(
        "experiment_runner._strategy_from_variant",
        lambda _cfg: _RoundTripStrategy(),
    )
    market = _tiny_market_data(40)
    variant = {
        "name": "v1_rsi_25",
        "strategy": "mean_reversion",
        "changes": {},
        "description": "trade count",
    }
    result = run_single_experiment(variant, market, "exp_trade_count_001")

    capital = SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION)
    direct = Backtester(
        strategy=_RoundTripStrategy(),
        dry_run=True,
        initial_capital=capital,
    ).run(_market_data_to_historical(market))
    expected = int(direct["metrics"]["total_trades"])

    assert expected > 0
    assert result["metadata"]["total_trades"] == expected
    assert "num_trades" not in result["metadata"]
    assert "composite_score" in result
    saved = json.loads(json.dumps(result, default=str))
    assert saved["experiment_id"].startswith("exp_")
    assert saved["metadata"]["total_trades"] == expected
