"""
tests/test_tr2_meta_dispatch.py — TR-2 contract tests

Covers:
  1. RegimeStateStore.update_index_signal() persistence after classify_candidates()
  2. classify_candidates() stores "abstain" when no index_data is provided
  3. Regime change mid-backtest re-routes MetaStrategy to a different leaf
  4. SPY/QQQ index vote changes classify_regime_with_confidence() verdict vs.
     pure per-stock signal on an ambiguous series
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from regime_classifier import (
    RegimeStateStore,
    classify_candidates,
    classify_regime_with_confidence,
)
from strategies.meta import MetaStrategy


# ── helpers ────────────────────────────────────────────────────────────────

def make_in_memory_store() -> RegimeStateStore:
    """Return a RegimeStateStore backed by a temp file; save() is a no-op."""
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.write(b"{}")
    tmp.close()
    store = RegimeStateStore(path=Path(tmp.name))
    store.save = lambda: None  # no disk I/O in tests
    return store


def make_df(prices: List[float]) -> pd.DataFrame:
    """Wrap a close-price list in a minimal DataFrame."""
    return pd.DataFrame({"Close": prices})


def trending_prices(n: int = 120, start: float = 100.0, drift: float = 0.4) -> List[float]:
    """Monotonically rising prices — classified as 'trending'."""
    return [start + i * drift for i in range(n)]


def ranging_prices(n: int = 120, start: float = 100.0) -> List[float]:
    """Oscillating prices — classified as 'ranging'."""
    prices = [start]
    for i in range(1, n):
        step = 1.0 if i % 2 == 0 else -1.0
        prices.append(prices[-1] + step)
    return prices


def make_market_data(symbol: str, prices: List[float]) -> Dict:
    """MetaStrategy market_data format."""
    return {symbol: {"prices": prices, "volumes": [1_000_000] * len(prices)}}


def make_index_data_trending(n: int = 100) -> Dict[str, pd.DataFrame]:
    """Both SPY and QQQ in a clear uptrend (fast MA > slow MA)."""
    prices = trending_prices(n=n, start=400.0, drift=1.0)
    return {
        "SPY": make_df(prices),
        "QQQ": make_df(prices),
    }


def make_index_data_ranging(n: int = 100) -> Dict[str, pd.DataFrame]:
    """Both SPY and QQQ oscillating (fast MA ≈ slow MA, ranging)."""
    prices = ranging_prices(n=n, start=400.0)
    return {
        "SPY": make_df(prices),
        "QQQ": make_df(prices),
    }


# ── index_signal storage tests ─────────────────────────────────────────────

def test_index_signal_stored_after_classify_candidates():
    """
    After classify_candidates() with index_data, every symbol in the result
    should have 'last_index_signal' set to "trending", "ranging", or "abstain"
    in the state store — not missing.
    """
    store = make_in_memory_store()
    symbol = "AAPL"
    market_data = {symbol: make_df(trending_prices())}
    index_data = make_index_data_trending()

    classify_candidates(market_data, state_store=store, index_data=index_data)

    entry = store.get(symbol)
    assert "last_index_signal" in entry, (
        f"Expected last_index_signal in state entry, got: {entry}"
    )
    assert entry["last_index_signal"] in ("trending", "ranging", "abstain"), (
        f"Unexpected value: {entry['last_index_signal']}"
    )


def test_index_signal_abstain_without_index_data():
    """
    When index_data is omitted, classify_candidates() should store
    last_index_signal == "abstain" for every symbol (macro vote is None → abstain).
    """
    store = make_in_memory_store()
    symbol = "MSFT"
    market_data = {symbol: make_df(ranging_prices())}

    classify_candidates(market_data, state_store=store, index_data=None)

    entry = store.get(symbol)
    assert entry.get("last_index_signal") == "abstain", (
        f"Expected 'abstain' without index_data, got: {entry.get('last_index_signal')}"
    )


def test_index_signal_stored_for_multiple_symbols():
    """
    All symbols in a multi-symbol batch get the same macro vote recorded.
    """
    store = make_in_memory_store()
    market_data = {
        "AAPL": make_df(trending_prices()),
        "NVDA": make_df(ranging_prices()),
    }
    index_data = make_index_data_ranging()

    classify_candidates(market_data, state_store=store, index_data=index_data)

    for sym in ("AAPL", "NVDA"):
        entry = store.get(sym)
        assert "last_index_signal" in entry, f"{sym} missing last_index_signal"


# ── mid-backtest regime switch test ────────────────────────────────────────

def test_regime_switch_mid_backtest_routes_to_different_leaf():
    """
    MetaStrategy.generate_signals() re-classifies regime on every call.
    Calling it first with trending prices, then with ranging prices for the
    same symbol should flip current_regimes between the two calls.

    This confirms the dispatcher re-routes mid-backtest when conditions change.
    """
    meta = MetaStrategy({"regime_window": 120})
    symbol = "TEST"

    # --- First bar: clearly trending series ---
    call1_data = make_market_data(symbol, trending_prices(n=120))
    meta.generate_signals(call1_data)
    regime_after_trending = meta.current_regimes.get(symbol)

    # --- Second bar: clearly ranging series (replace prices entirely) ---
    call2_data = make_market_data(symbol, ranging_prices(n=120))
    meta.generate_signals(call2_data)
    regime_after_ranging = meta.current_regimes.get(symbol)

    assert regime_after_trending == "trending", (
        f"Expected 'trending' on first call, got '{regime_after_trending}'"
    )
    assert regime_after_ranging == "ranging", (
        f"Expected 'ranging' on second call, got '{regime_after_ranging}'"
    )
    assert regime_after_trending != regime_after_ranging, (
        "Regime should have switched between trending and ranging series"
    )


# ── SPY/QQQ index vote vs pure per-stock signal ────────────────────────────

def test_spy_qqq_vote_vs_pure_stock_signal():
    """
    On a borderline ambiguous price series (random walk, H ≈ 0.5),
    adding a definitive index vote (both SPY and QQQ clearly trending)
    should produce higher confidence than calling without an index vote.

    Contract: classify_regime_with_confidence(prices, index_vote="trending")
    returns confidence >= classify_regime_with_confidence(prices) when the
    index vote agrees with the majority direction.
    """
    # Random walk — autocorr ≈ 0, H ≈ 0.5 → genuinely ambiguous
    rng = np.random.default_rng(seed=7)
    prices = list(100.0 + np.cumsum(rng.standard_normal(200) * 0.3))

    label_no_index, conf_no_index = classify_regime_with_confidence(prices)
    label_with_index, conf_with_index = classify_regime_with_confidence(
        prices, index_vote="trending"
    )

    # With index_vote="trending" the result should either be trending with
    # higher confidence OR the label should be trending when it wasn't before.
    index_helped = (
        conf_with_index > conf_no_index
        or (label_with_index == "trending" and label_no_index != "trending")
        or (label_with_index == "trending" and conf_with_index >= conf_no_index)
    )
    assert index_helped, (
        f"Index vote 'trending' should increase confidence or flip label. "
        f"No-index: ({label_no_index}, {conf_no_index:.3f}), "
        f"With-index: ({label_with_index}, {conf_with_index:.3f})"
    )


def test_spy_qqq_ranging_vote_nudges_toward_ranging():
    """
    On the same borderline series, passing index_vote="ranging" should
    produce a 'ranging' label OR lower trending confidence vs. no vote.
    Symmetrical counterpart to the trending test above.
    """
    rng = np.random.default_rng(seed=7)
    prices = list(100.0 + np.cumsum(rng.standard_normal(200) * 0.3))

    label_no_index, conf_no_index = classify_regime_with_confidence(prices)
    label_with_index, conf_with_index = classify_regime_with_confidence(
        prices, index_vote="ranging"
    )

    index_helped = (
        label_with_index == "ranging"
        or (label_with_index == label_no_index and conf_with_index <= conf_no_index + 0.01)
    )
    assert index_helped, (
        f"Index vote 'ranging' should nudge toward ranging. "
        f"No-index: ({label_no_index}, {conf_no_index:.3f}), "
        f"With-index: ({label_with_index}, {conf_with_index:.3f})"
    )
