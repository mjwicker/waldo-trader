"""TR-META-SPLIT-CASH-1: 5% MR min ticket, n=1 share, sequential family clips."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from strategies.base import TradeSignal
from strategies.meta import MetaStrategy
from strategies.meta_config import default_meta_config, normalize_meta_config
from strategies.meta_sizing import (
    apply_family_cash_clips,
    attach_portfolio,
    mr_cash_floor,
)


def _buy(symbol: str, price: float, family: str, reason: str = "test") -> TradeSignal:
    return TradeSignal(
        symbol=symbol,
        action="buy",
        quantity=0.0,
        price=price,
        reason=reason,
        timestamp=datetime(2024, 1, 2),
        strategy_family=family,
    )


def test_five_percent_ticket_is_fifty_percent_cash_floor():
    assert mr_cash_floor(0.10, 0.05) == 0.5
    assert mr_cash_floor(0.10, 0.02) == pytest.approx(0.2)
    assert mr_cash_floor(0.10, 0.09) == pytest.approx(0.9)


def test_default_genome_is_split_cash():
    meta = default_meta_config()
    assert meta["use_family_cash_clips"] is True
    assert meta["mr_cash_clip"] == 0.10
    assert meta["momentum_cash_clip"] == 0.70
    assert meta["mr_min_ticket_frac"] == 0.05
    assert meta["min_shares"] == 1.0
    assert mr_cash_floor(meta["mr_cash_clip"], meta["mr_min_ticket_frac"]) == 0.5


def test_mr_stops_when_cash_would_fall_through_fifty_percent():
    # $100k all cash, $50 names so 1-share is not the binding floor.
    cash, equity, price = 100_000.0, 100_000.0, 50.0
    buys = [_buy(f"S{i}", price, "mean_reversion") for i in range(20)]
    out = apply_family_cash_clips(
        buys,
        cash=cash,
        equity=equity,
        mr_cash_clip=0.10,
        momentum_cash_clip=0.70,
        mr_min_ticket_frac=0.05,
        min_shares=1.0,
    )
    spent = sum(s.quantity * s.price for s in out)
    leftover = cash - spent
    assert leftover / equity >= 0.50 - 1e-9
    assert leftover / equity < 0.60
    assert all(s.qty_is_shares for s in out)
    assert all(s.quantity >= 1.0 for s in out)
    # 0.9**6 ≈ 0.53 still above the floor; 0.9**7 ≈ 0.48 would pierce it
    assert 5 <= len(out) <= 7


def test_one_share_floor_skips_dust_on_expensive_name():
    # 0.1 * $1000 = $100, stock is $250 → cannot buy 1 share
    sig = _buy("EXP", 250.0, "mean_reversion")
    out = apply_family_cash_clips(
        [sig],
        cash=1_000.0,
        equity=100_000.0,
        mr_cash_clip=0.10,
        mr_min_ticket_frac=0.05,
        min_shares=1.0,
    )
    assert out == []


def test_momentum_may_spend_into_the_cash_floor():
    mom = _buy("HOOK", 50.0, "momentum", reason="MA crossover bullish")
    mrs = [_buy(f"P{i}", 50.0, "mean_reversion") for i in range(10)]
    out = apply_family_cash_clips(
        mrs + [mom],
        cash=100_000.0,
        equity=100_000.0,
        mr_cash_clip=0.10,
        momentum_cash_clip=0.70,
        mr_min_ticket_frac=0.05,
        min_shares=1.0,
    )
    families = [s.strategy_family for s in out]
    assert families[0] == "momentum"
    mom_sig = out[0]
    assert mom_sig.quantity * mom_sig.price == 70_000.0
    # After the 70% bite, 0.1 * remaining $30k = $3k < 5% of $100k → no MR
    assert all(s.strategy_family == "momentum" for s in out)


def test_same_bar_sell_credits_cash_before_mr_buy():
    sell = TradeSignal(
        symbol="OUT",
        action="sell",
        quantity=100.0,
        price=50.0,  # frees $5,000
        reason="Take profit reached",
        timestamp=datetime(2024, 1, 2),
        strategy_family="mean_reversion",
    )
    # Without the sell, 0.1 * $51k spend leaves cash under the 50% floor.
    # After +$5k proceeds, the same clip leaves cash just above 50%.
    buy = _buy("IN", 50.0, "mean_reversion")
    out = apply_family_cash_clips(
        [sell, buy],
        cash=51_000.0,
        equity=100_000.0,
        mr_cash_clip=0.10,
        mr_min_ticket_frac=0.05,
        min_shares=1.0,
    )
    actions = [s.action for s in out]
    assert actions[0] == "sell"
    assert "buy" in actions
    buy_sig = next(s for s in out if s.action == "buy")
    assert buy_sig.quantity >= 1.0


def test_meta_generate_signals_sizes_from_attached_portfolio():
    from datetime import datetime as dt

    class _Leaf:
        def generate_signals(self, data):
            return [
                TradeSignal(
                    symbol="AAA",
                    action="buy",
                    quantity=0.0,
                    price=50.0,
                    timestamp=dt.now(),
                    reason="Oversold (RSI=20)",
                )
            ]

        def record_trade(self, signal):
            return None

    meta = MetaStrategy(
        {
            "use_family_cash_clips": True,
            "mr_cash_clip": 0.10,
            "mr_min_ticket_frac": 0.05,
            "min_shares": 1.0,
            "confidence_floor": 0.5,
        }
    )
    meta._momentum = _Leaf()  # type: ignore[assignment]
    meta._mean_rev = _Leaf()  # type: ignore[assignment]

    def _split(market_data, index_vote):
        meta._current_regimes = {"AAA": "ranging"}
        meta._current_confidences = {"AAA": 1.0}
        return {}, {"AAA": market_data["AAA"]}

    meta._split_market_data = _split  # type: ignore[method-assign]
    market = attach_portfolio(
        {"AAA": {"prices": [50.0] * 80, "volumes": [1.0] * 80}},
        cash=100_000.0,
        equity=100_000.0,
    )
    signals = meta.generate_signals(market)
    assert len(signals) == 1
    assert signals[0].qty_is_shares is True
    assert signals[0].strategy_family == "mean_reversion"
    assert signals[0].quantity == 200.0  # $10,000 / $50
    assert signals[0].quantity * signals[0].price == 10_000.0


def test_normalize_fills_split_cash_on_legacy_genome():
    meta = normalize_meta_config({"deviation_sigma_mult": 1.5})
    assert meta["mr_min_ticket_frac"] == 0.05
    assert meta["use_family_cash_clips"] is True
    assert meta["min_shares"] == 1.0


def test_backtester_does_not_resize_qty_is_shares():
    from backtest import Backtester
    from strategies.base import BaseStrategy

    class _Once(BaseStrategy):
        def __init__(self):
            super().__init__("Once", {})
            self.fired = False

        def generate_signals(self, market_data):
            if self.fired:
                return []
            self.fired = True
            return [
                TradeSignal(
                    symbol="TEST",
                    action="buy",
                    quantity=5.0,
                    price=100.0,
                    reason="MA crossover bullish",
                    timestamp=datetime(2024, 1, 2),
                    strategy_family="momentum",
                    qty_is_shares=True,
                )
            ]

    data = {
        "TEST": {
            "prices": [100.0 + i for i in range(15)],
            "volumes": [1_000_000.0] * 15,
            "timestamps": [datetime(2024, 1, 2) + timedelta(days=i) for i in range(15)],
        }
    }
    bt = Backtester(_Once(), dry_run=True, initial_capital=10_000.0)
    result = bt.run(data)
    buys = [t for t in result["trades"] if t["action"] == "buy"]
    assert len(buys) == 1
    assert buys[0]["quantity"] == 5.0
    assert buys[0]["strategy_family"] == "momentum"
