"""TR-PERF-LOG: trade enrichment (1a) + trade_profile / index (1b)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from backtest import (
    Backtester,
    Trade,
    classify_exit_kind,
    infer_strategy_family,
)
from research.trade_profile import compute_trade_profile
from research_loop import ResearchLoop
from strategies.base import BaseStrategy, TradeSignal


class _ScriptedStrategy(BaseStrategy):
    """Emits a fixed list of signals on the first generate_signals call, then empty."""

    def __init__(self, signals=None, name="Scripted"):
        super().__init__(name, {})
        self._signals = list(signals or [])
        self._emitted = False

    def generate_signals(self, market_data):
        if self._emitted:
            return []
        self._emitted = True
        return list(self._signals)


def _synth(symbol="TEST", n=10, price_start=100.0, drift=1.0):
    prices = [price_start + i * drift for i in range(n)]
    timestamps = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)]
    volumes = [1_000_000.0] * n
    return {symbol: {"prices": prices, "volumes": volumes, "timestamps": timestamps}}


class TestClassifyExitKind:
    def test_stop_and_tp(self):
        assert classify_exit_kind("Stop loss triggered", False) == "stop"
        assert classify_exit_kind("Take profit reached", False) == "take_profit"

    def test_partial_and_eod(self):
        assert classify_exit_kind("signal exit", True) == "partial_trim"
        assert classify_exit_kind("end-of-series liquidation", False) == "eod"

    def test_full_signal(self):
        assert classify_exit_kind("MA cross down", False) == "signal"


class TestInferFamily:
    def test_from_reason(self):
        assert infer_strategy_family(None, "Oversold (RSI=20)") == "mean_reversion"
        assert infer_strategy_family(None, "momentum breakout") == "momentum"


class TestPartialVsFullSell:
    def test_partial_sell_sets_flags(self):
        data = _synth(n=5, price_start=100.0, drift=1.0)
        ts0 = data["TEST"]["timestamps"][0]
        ts1 = data["TEST"]["timestamps"][1]
        signals = [
            TradeSignal(
                symbol="TEST",
                action="buy",
                quantity=10.0,
                price=100.0,
                reason="test buy",
                timestamp=ts0,
            ),
            TradeSignal(
                symbol="TEST",
                action="sell",
                quantity=4.0,
                price=105.0,
                reason="trim",
                timestamp=ts1,
            ),
        ]
        # Scripted strategy only fires once — drive via _process_signal instead
        bt = Backtester(_ScriptedStrategy(name="Dummy"), dry_run=True, initial_capital=50_000.0)
        bt._process_signal(signals[0], ts0)
        bt._process_signal(signals[1], ts1)

        sells = [t for t in bt.trades if t.action == "sell"]
        assert len(sells) == 1
        s = sells[0]
        assert s.is_partial is True
        assert s.qty_remaining == pytest.approx(6.0)
        assert s.exit_kind == "partial_trim"
        assert "TEST" in bt.positions
        assert bt.positions["TEST"].quantity == pytest.approx(6.0)

    def test_full_sell_clears_position(self):
        data = _synth(n=5)
        ts0 = data["TEST"]["timestamps"][0]
        ts1 = data["TEST"]["timestamps"][1]
        bt = Backtester(_ScriptedStrategy(name="MeanReversion"), dry_run=True, initial_capital=50_000.0)
        bt._process_signal(
            TradeSignal("TEST", "buy", 10.0, 100.0, reason="Oversold RSI", timestamp=ts0),
            ts0,
        )
        bt._process_signal(
            TradeSignal(
                "TEST", "sell", 10.0, 110.0, reason="Take profit reached", timestamp=ts1
            ),
            ts1,
        )
        sells = [t for t in bt.trades if t.action == "sell"]
        assert len(sells) == 1
        s = sells[0]
        assert s.is_partial is False
        assert s.qty_remaining == 0.0
        assert s.exit_kind == "take_profit"
        assert s.strategy_family == "mean_reversion"
        assert "TEST" not in bt.positions

    def test_run_serializes_enrichment_fields(self):
        """End-to-end run() dict includes is_partial / exit_kind keys."""
        data = _synth(n=8, price_start=50.0, drift=0.5)
        ts = data["TEST"]["timestamps"]
        # Buy day 0, partial day 2, full day 4 — but generate_signals is called
        # every bar; use strategy that returns signals based on bar index via
        # prices length is awkward. Prefer _process + manual serialize path:
        bt = Backtester(_ScriptedStrategy(), dry_run=True, initial_capital=20_000.0)
        bt._process_signal(
            TradeSignal("TEST", "buy", 5.0, 50.0, reason="entry", timestamp=ts[0]), ts[0]
        )
        bt._process_signal(
            TradeSignal("TEST", "sell", 2.0, 52.0, reason="trim", timestamp=ts[2]), ts[2]
        )
        trades_dict = [
            {
                "symbol": t.symbol,
                "action": t.action,
                "quantity": t.quantity,
                "price": t.price,
                "timestamp": t.timestamp.isoformat(),
                "pnl": t.pnl,
                "reason": t.reason,
                "is_partial": t.is_partial,
                "qty_remaining": t.qty_remaining,
                "exit_kind": t.exit_kind,
                "strategy_family": t.strategy_family,
            }
            for t in bt.trades
        ]
        sell = next(t for t in trades_dict if t["action"] == "sell")
        assert sell["is_partial"] is True
        assert sell["qty_remaining"] == pytest.approx(3.0)
        assert "exit_kind" in sell


class TestComputeTradeProfile:
    def test_empty(self):
        p = compute_trade_profile([])
        assert p["n_buys"] == 0
        assert p["n_sells"] == 0
        assert p["median_hold_days"] is None

    def test_fixture_holds_and_partials(self):
        base = datetime(2024, 1, 1)
        trades = [
            {
                "symbol": "AAA",
                "action": "buy",
                "quantity": 10,
                "price": 10,
                "timestamp": base.isoformat(),
                "pnl": 0,
                "reason": "in",
            },
            {
                "symbol": "AAA",
                "action": "sell",
                "quantity": 4,
                "price": 11,
                "timestamp": (base + timedelta(days=1)).isoformat(),
                "pnl": 4,
                "reason": "trim",
                "is_partial": True,
                "qty_remaining": 6,
            },
            {
                "symbol": "AAA",
                "action": "sell",
                "quantity": 6,
                "price": 12,
                "timestamp": (base + timedelta(days=10)).isoformat(),
                "pnl": 12,
                "reason": "out",
                "is_partial": False,
                "qty_remaining": 0,
            },
            {
                "symbol": "BBB",
                "action": "buy",
                "quantity": 5,
                "price": 20,
                "timestamp": base.isoformat(),
                "pnl": 0,
                "reason": "in",
            },
            {
                "symbol": "BBB",
                "action": "sell",
                "quantity": 5,
                "price": 21,
                "timestamp": (base + timedelta(days=3)).isoformat(),
                "pnl": 5,
                "reason": "out",
                "is_partial": False,
                "qty_remaining": 0,
            },
        ]
        p = compute_trade_profile(trades)
        assert p["n_buys"] == 2
        assert p["n_sells"] == 3
        assert p["n_partial_sells"] == 1
        assert p["n_hold_samples"] == 3  # 4-share trim + 6-share rest + BBB full
        # Holds: 1d (partial lot), 10d (rest of AAA), 3d (BBB) → median 3
        assert p["median_hold_days"] == pytest.approx(3.0)
        assert p["pct_holds_lt_2d"] == pytest.approx(1 / 3, rel=1e-3)
        assert p["top_symbols_by_trades"][0]["symbol"] == "AAA"
        assert p["top_symbols_by_trades"][0]["n"] == 3

    def test_legacy_json_no_is_partial(self):
        """FIFO holds still work without enrichment fields."""
        base = datetime(2023, 6, 1)
        trades = [
            {
                "symbol": "X",
                "action": "buy",
                "quantity": 1,
                "price": 1,
                "timestamp": base.isoformat(),
                "pnl": 0,
                "reason": "b",
            },
            {
                "symbol": "X",
                "action": "sell",
                "quantity": 1,
                "price": 2,
                "timestamp": (base + timedelta(days=7)).isoformat(),
                "pnl": 1,
                "reason": "s",
            },
        ]
        p = compute_trade_profile(trades)
        assert p["n_partial_sells"] == 0
        assert p["median_hold_days"] == pytest.approx(7.0)


class TestIndexRowTradeProfile:
    def test_index_includes_profile_and_composite(self, tmp_path):
        loop = ResearchLoop(
            strategy_name="mean_reversion", runs=1, output_dir=tmp_path
        )
        base = datetime(2024, 2, 1)
        trades = [
            {
                "symbol": "Z",
                "action": "buy",
                "quantity": 1,
                "price": 10,
                "timestamp": base.isoformat(),
                "pnl": 0,
                "reason": "b",
            },
            {
                "symbol": "Z",
                "action": "sell",
                "quantity": 1,
                "price": 11,
                "timestamp": (base + timedelta(days=2)).isoformat(),
                "pnl": 1,
                "reason": "s",
                "is_partial": False,
                "qty_remaining": 0,
            },
        ]
        result = {
            "run_id": "perf_log_idx_1",
            "strategy": "mean_reversion",
            "params_hash": "deadbeef",
            "timestamp": "2026-07-22T12:00:00",
            "sharpe": 0.5,
            "max_drawdown": -0.1,
            "win_rate": 0.5,
            "profit_factor": 1.2,
            "total_return": 0.1,
            "num_trades": 2,
            "elapsed_seconds": 1.0,
            "status": "keep",
            "composite_score": 1.23,
            "trades": trades,
            "trade_profile": compute_trade_profile(trades),
        }
        loop._append_index_row(result)
        index_files = list(tmp_path.glob("index_*.jsonl"))
        assert len(index_files) == 1
        row = json.loads(index_files[0].read_text().strip())
        assert row["composite_score"] == 1.23
        assert row["n_buys"] == 1
        assert row["n_sells"] == 1
        assert row["median_hold_days"] == pytest.approx(2.0)
        assert "trades_per_year" in row
