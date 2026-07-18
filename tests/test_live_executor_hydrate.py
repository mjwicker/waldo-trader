"""Regression: fresh strategy instance + broker-seeded entry must fire hard stop.

Mirrors live_executor's per-run pattern (new instance each cycle, only
current_positions used to historically seed) — the pre-hydration bug made
entry default to current_price so stops never fired.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from live_executor import (
    avg_entry_from_positions,
    dataframe_to_strategy_format,
    hydrate_strategy_exits,
    last_close_from_market_data,
    load_position_state,
    save_position_state,
)
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy


def _price_frame(prices: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="B")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices,
            "Low": prices,
            "Close": prices,
            "Volume": [1_000_000] * len(prices),
        },
        index=idx,
    )


def test_avg_entry_from_positions():
    raw = [
        {"symbol": "AXON", "qty": 2, "avg_entry_price": 400.0},
        {"symbol": "SKIP", "qty": 1, "avg_entry_price": 0},
    ]
    assert avg_entry_from_positions(raw) == {"AXON": 400.0}


def test_momentum_fresh_instance_hard_stop_with_hydrate():
    # Need enough bars for slow_ma default 200 — use shorter MA via config
    prices = [100.0] * 60 + [85.0]  # last bar −15% vs entry 100
    market = {"TEST": _price_frame(prices)}
    avg_entry = {"TEST": 100.0}

    strat = MomentumStrategy({
        "fast_ma": 5,
        "slow_ma": 20,
        "momentum_period": 5,
        "stop_loss_percent": 8.0,
        "trailing_stop_pct": 50.0,  # wide trail so hard stop is the trigger
    })
    strat.current_positions = {"TEST": 10.0}
    peaks = hydrate_strategy_exits(
        strat,
        positions=strat.current_positions,
        avg_entry=avg_entry,
        peaks={},
        market_data=market,
    )
    assert strat.entry_prices["TEST"] == 100.0
    assert peaks["TEST"] >= 100.0

    fmt = dataframe_to_strategy_format(market, entry_prices=avg_entry)
    signals = strat.generate_signals(fmt)
    sells = [s for s in signals if s.action == "sell"]
    assert sells, "expected hard stop sell on fresh hydrated instance"
    assert any("Stop-loss" in s.reason or "stop" in s.reason.lower() for s in sells)


def test_momentum_without_hydrate_would_miss_stop():
    """Document the pre-fix bug: no entry seed → no hard stop at same last price."""
    prices = [100.0] * 60 + [85.0]
    market = {"TEST": _price_frame(prices)}
    strat = MomentumStrategy({
        "fast_ma": 5,
        "slow_ma": 20,
        "momentum_period": 5,
        "stop_loss_percent": 8.0,
        "trailing_stop_pct": 50.0,
    })
    strat.current_positions = {"TEST": 10.0}
    # deliberately do NOT hydrate entry_prices
    fmt = dataframe_to_strategy_format(market)
    signals = strat.generate_signals(fmt)
    sells = [s for s in signals if s.action == "sell" and "Stop-loss" in s.reason]
    assert sells == [], "without hydrate, hard stop should not fire (defaults to current)"


def test_mean_reversion_uses_injected_entry_price():
    # Need len(prices) >= 50 and non-zero MACD hist (skip guard at macd_hist==0)
    base = [50.0 + (i % 7) * 0.3 for i in range(55)]
    prices = base + [40.0]  # −20% vs entry 50; stop at 5%
    market = {"MRNA": _price_frame(prices)}
    avg_entry = {"MRNA": 50.0}
    strat = MeanReversionStrategy({"stop_loss_percent": 5.0})
    strat.current_positions = {"MRNA": 5.0}
    fmt = dataframe_to_strategy_format(market, entry_prices=avg_entry)
    assert fmt["MRNA"]["entry_price"] == 50.0
    signals = strat.generate_signals(fmt)
    sells = [s for s in signals if s.action == "sell"]
    assert sells, "MR stop should fire with injected entry_price"
    assert any("Stop loss" in s.reason or "stop" in s.reason.lower() for s in sells)


def test_position_state_roundtrip(tmp_path: Path):
    path = tmp_path / "position_state.json"
    save_position_state({"AXON": 420.0, "GONE": 10.0}, {"AXON": 1.0}, path=path)
    state = load_position_state(path)
    assert "AXON" in state["peaks"]
    assert "GONE" not in state["peaks"]


def test_last_close_from_market_data():
    market = {"X": _price_frame([1.0, 2.0, 3.5])}
    assert last_close_from_market_data(market, "X") == pytest.approx(3.5)
    assert last_close_from_market_data(market, "Y") is None
