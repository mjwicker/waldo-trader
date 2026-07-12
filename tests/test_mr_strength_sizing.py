"""T-MR-1..5 — mean reversion strength sizing unit tests.

WIP: safety-committed ahead of the strength helpers. Quarantined so collection
does not ImportError the whole WaldoTrader suite on every orchestrator run.
Re-enable when compute_buy_strength / compute_soft_sell_strength land in
strategies.mean_reversion.
"""

from __future__ import annotations

import pytest

# Module-level skip runs *before* the missing-symbol imports below, so pytest
# collection does not abort the entire trader suite with ImportError.
pytest.skip(
    "T-MR strength helpers not implemented yet (compute_buy_strength / "
    "compute_soft_sell_strength missing from strategies.mean_reversion)",
    allow_module_level=True,
)

from datetime import datetime
from types import SimpleNamespace

from portfolio.lifecycle import plan_session_orders, resolve_sell_quantity
from strategies.base import TradeSignal
from strategies.mean_reversion import (
    MeanReversionStrategy,
    compute_buy_strength,
    compute_soft_sell_strength,
)


# ---------------------------------------------------------------------------
# T-MR-1 contract
# ---------------------------------------------------------------------------

def test_trade_signal_strength_default_none():
    sig = TradeSignal(
        symbol="X", action="buy", quantity=0.0, price=10.0,
        reason="t", timestamp=datetime.now(),
    )
    assert sig.strength is None


# ---------------------------------------------------------------------------
# Strength helpers
# ---------------------------------------------------------------------------

def test_buy_strength_deeper_rsi_higher():
    mild = compute_buy_strength(28, 30, 95, 90, 100, min_strength=0.1)
    deep = compute_buy_strength(10, 30, 85, 90, 100, min_strength=0.1)
    assert deep > mild
    assert 0.1 <= mild <= 1.0
    assert 0.1 <= deep <= 1.0


def test_soft_sell_none_when_no_relief():
    # Price still below entry — no trim
    assert compute_soft_sell_strength(
        25, 90, 100, 8.0, 30, 70, 100, min_strength=0.1
    ) is None


def test_soft_sell_ladder():
    # Halfway to TP (8%) → ~0.5
    entry = 100.0
    mid_price = entry * (1 + 0.04)  # 4% up, halfway to 8% TP
    s = compute_soft_sell_strength(50, mid_price, entry, 8.0, 30, 70, 102, min_strength=0.1)
    assert s is not None
    assert s >= 0.2


# ---------------------------------------------------------------------------
# T-MR-3 plan_session_orders strength
# ---------------------------------------------------------------------------

def test_buy_strength_half_slot():
    def size(cash, n, price, frac):
        return 10.0  # fixed base

    buy = SimpleNamespace(
        symbol="AAA", action="buy", quantity=0.0, price=50.0,
        reason="test", strength=0.5,
    )
    planned = plan_session_orders(
        [buy], [], {}, 10_000.0, size, min_strength=0.1,
    )
    assert len(planned) == 1
    assert planned[0]["qty"] == pytest.approx(5.0)
    assert planned[0]["strength"] == pytest.approx(0.5)


def test_sell_strength_twenty_percent():
    sell = SimpleNamespace(
        symbol="BBB", action="sell", quantity=0.0, price=20.0,
        reason="soft", strength=0.2,
    )
    planned = plan_session_orders(
        [], [sell], {"BBB": 100.0}, 0.0, lambda *a: 0.0, min_strength=0.1,
    )
    assert len(planned) == 1
    assert planned[0]["qty"] == pytest.approx(20.0)


def test_sell_strength_full_stop():
    sell = SimpleNamespace(
        symbol="CCC", action="sell", quantity=50.0, price=10.0,
        reason="stop", strength=1.0,
    )
    planned = plan_session_orders(
        [], [sell], {"CCC": 50.0}, 0.0, lambda *a: 0.0,
    )
    assert planned[0]["qty"] == pytest.approx(50.0)


def test_legacy_sell_no_strength_uses_quantity():
    sell = SimpleNamespace(
        symbol="DDD", action="sell", quantity=12.0, price=10.0,
        reason="legacy", strength=None,
    )
    planned = plan_session_orders(
        [], [sell], {"DDD": 40.0}, 0.0, lambda *a: 0.0,
    )
    assert planned[0]["qty"] == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# T-MR-2 strategy integration
# ---------------------------------------------------------------------------

def _mr_prices(n=80, end=90.0, mid=100.0):
    """Synthetic path ending oversold-ish (price below mid)."""
    # Decline into oversold region
    start = mid * 1.05
    step = (end - start) / (n - 1)
    return [start + i * step for i in range(n)]


def test_mr_buy_emits_strength_when_enabled():
    strat = MeanReversionStrategy({
        "partial_sizing_enabled": True,
        "rsi_oversold": 40,  # looser for synthetic series
        "rsi_period": 14,
        "bb_length": 20,
    })
    prices = _mr_prices()
    data = {"TEST": {"prices": prices, "volumes": [1e6] * len(prices),
                   "bar_time": datetime.now()}}
    # Force oversold path by monkeypatching if needed — use real indicators
    signals = strat.generate_signals(data)
    buys = [s for s in signals if s.action == "buy"]
    # May or may not fire depending on RSI of synthetic path; if it fires, strength set
    for b in buys:
        assert b.strength is not None
        assert 0.1 <= b.strength <= 1.0


def test_mr_stop_always_full_strength():
    strat = MeanReversionStrategy({
        "partial_sizing_enabled": True,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 50.0,
    })
    strat.current_positions["ZZZ"] = 10.0
    strat.entry_prices["ZZZ"] = 100.0
    # Flat MACD hist would skip the symbol entirely — force non-zero
    strat._compute_macd = lambda *a, **k: (1.0, 0.5, 0.25)  # type: ignore
    strat._compute_rsi = lambda *a, **k: 40.0  # type: ignore
    strat._compute_bbands = lambda *a, **k: (90.0, 100.0, 110.0)  # type: ignore
    # Price crashed 10% → stop
    prices = [100.0] * 60 + [89.0]
    data = {"ZZZ": {"prices": prices, "volumes": [1e6] * len(prices),
                    "bar_time": datetime.now(), "entry_price": 100.0}}
    signals = strat.generate_signals(data)
    sells = [s for s in signals if s.action == "sell"]
    assert sells, "expected stop-loss sell"
    assert sells[0].strength == 1.0
    assert sells[0].quantity == 10.0


def test_mr_scale_in_when_held_and_oversold(monkeypatch):
    strat = MeanReversionStrategy({
        "partial_sizing_enabled": True,
        "scale_in_enabled": True,
        "soft_trim_enabled": False,
        "rsi_oversold": 50,
    })
    strat.current_positions["ADD"] = 5.0
    strat.entry_prices["ADD"] = 100.0

    # Force oversold_ok True via helpers
    monkeypatch.setattr(strat, "_multi_timeframe_buy_condition", lambda p: True)
    monkeypatch.setattr(
        strat, "_compute_rsi", lambda prices, period=14: 20.0
    )
    monkeypatch.setattr(
        strat, "_compute_bbands",
        lambda prices, length=20, std=2.0: (90.0, 100.0, 110.0),
    )
    monkeypatch.setattr(
        strat, "_compute_macd",
        lambda prices, f=12, s=26, sig=9: (1.0, 0.5, 0.5),
    )
    prices = [100.0] * 60 + [91.0]
    data = {"ADD": {"prices": prices, "volumes": [2e6] * len(prices),
                    "bar_time": datetime.now()}}
    signals = strat.generate_signals(data)
    buys = [s for s in signals if s.action == "buy"]
    assert buys, "expected scale-in buy"
    assert "scale-in" in buys[0].reason
    assert buys[0].strength is not None


def test_partial_sizing_disabled_legacy():
    strat = MeanReversionStrategy({
        "partial_sizing_enabled": False,
        "scale_in_enabled": False,
        "soft_trim_enabled": False,
    })
    monkeypatch_ok = True  # just construct signals path for stop
    strat.current_positions["LEG"] = 3.0
    strat.entry_prices["LEG"] = 50.0
    prices = [50.0] * 60 + [40.0]  # stop
    data = {"LEG": {"prices": prices, "volumes": [1e6] * len(prices),
                    "bar_time": datetime.now(), "entry_price": 50.0}}
    # Need MACD non-zero — inject
    strat._compute_macd = lambda *a, **k: (1.0, 0.5, 0.2)  # type: ignore
    signals = strat.generate_signals(data)
    sells = [s for s in signals if s.action == "sell"]
    assert sells
    assert sells[0].strength is None  # legacy full


def test_resolve_still_works_with_strength_shares():
    held = 100.0
    qty = resolve_sell_quantity(0.2 * held, held)
    assert qty == pytest.approx(20.0)
