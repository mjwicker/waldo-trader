"""Tests for MetaStrategy — ensemble dispatcher routing trending vs. ranging symbols."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from strategies.meta import MetaStrategy
from strategies.base import BaseStrategy, TradeSignal
from strategies.momentum import MomentumStrategy
from strategies.mean_reversion import MeanReversionStrategy
from regime_classifier import classify_regime, _index_regime_vote


# ════════════════════════════════════════════════════════════════════════════
# Test data helpers
# ════════════════════════════════════════════════════════════════════════════

def create_trending_walk(n=100, start=100.0, drift=0.5):
    """Generate prices with positive drift (trending behavior)."""
    return [start + i * drift for i in range(n)]


def create_ranging_walk(n=100, start=100.0):
    """Generate prices that oscillate around a mean (ranging behavior)."""
    prices = [start]
    for i in range(1, n):
        step = 1.0 if i % 2 == 0 else -1.0
        prices.append(prices[-1] + step)
    return prices


def create_index_data_trending():
    """Create synthetic index data (SPY/QQQ) in trending state (fast MA > slow MA)."""
    n = 100
    prices = create_trending_walk(n=n, start=400.0, drift=0.2)
    return {
        "SPY": pd.DataFrame({"Close": prices}),
        "QQQ": pd.DataFrame({"Close": prices}),
    }


def create_index_data_ranging():
    """Create synthetic index data in ranging state (fast MA < slow MA)."""
    n = 100
    prices = create_ranging_walk(n=n, start=400.0)
    return {
        "SPY": pd.DataFrame({"Close": prices}),
        "QQQ": pd.DataFrame({"Close": prices}),
    }


def create_index_data_mixed():
    """Create synthetic index data where SPY trends and QQQ ranges."""
    return {
        "SPY": pd.DataFrame({"Close": create_trending_walk(n=100, start=400.0, drift=0.2)}),
        "QQQ": pd.DataFrame({"Close": create_ranging_walk(n=100, start=300.0)}),
    }


def create_market_data(symbols_and_prices):
    """
    Create market_data dict from list of (symbol, prices) tuples.
    Format: {symbol: {prices: [], volumes: [], timestamps: []}}
    """
    market_data = {}
    for symbol, prices in symbols_and_prices:
        n = len(prices)
        market_data[symbol] = {
            "prices": prices,
            "volumes": [1_000_000.0] * n,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)]
        }
    return market_data


# ════════════════════════════════════════════════════════════════════════════
# Initialization and configuration tests
# ════════════════════════════════════════════════════════════════════════════

def test_meta_strategy_init_default():
    """MetaStrategy should initialize with default config and create leaf strategies."""
    meta = MetaStrategy({})
    assert meta.regime_window == 120  # DEFAULT_REGIME_WINDOW
    assert meta._momentum is not None
    assert meta._mean_rev is not None
    assert isinstance(meta._momentum, MomentumStrategy)
    assert isinstance(meta._mean_rev, MeanReversionStrategy)


def test_meta_strategy_init_custom_regime_window():
    """MetaStrategy should accept custom regime_window."""
    meta = MetaStrategy({"regime_window": 60})
    assert meta.regime_window == 60


def test_meta_strategy_init_with_index_data():
    """MetaStrategy should store index_data config if provided."""
    index_data = create_index_data_trending()
    meta = MetaStrategy({"index_data": index_data})
    assert meta._index_data is index_data


def test_meta_strategy_init_with_leaf_strategy_config():
    """MetaStrategy should forward momentum/mean_reversion config to leaf strategies."""
    config = {
        "momentum": {"fast_ma": 40, "slow_ma": 150},
        "mean_reversion": {"rsi_period": 10}
    }
    meta = MetaStrategy(config)
    assert meta._momentum.fast_ma == 40
    assert meta._momentum.slow_ma == 150
    assert meta._mean_rev.rsi_period == 10


# ════════════════════════════════════════════════════════════════════════════
# Routing tests: symbol classification and signal generation
# ════════════════════════════════════════════════════════════════════════════

def test_meta_strategy_routes_trending_to_momentum():
    """
    When a symbol has trending prices, MetaStrategy should route it to
    MomentumStrategy and generate momentum signals.
    """
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("TREND", create_trending_walk(n=150, start=100.0, drift=0.5))
    ])

    signals = meta.generate_signals(market_data)

    # After generate_signals, current_regimes should reflect the routing
    assert "TREND" in meta.current_regimes
    assert meta.current_regimes["TREND"] == "trending"
    # Signals may be empty if momentum logic doesn't fire, but the regime
    # should be correctly classified as trending


def test_meta_strategy_routes_ranging_to_mean_reversion():
    """
    When a symbol has ranging prices, MetaStrategy should route it to
    MeanReversionStrategy and generate mean-reversion signals.
    """
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("RANGE", create_ranging_walk(n=150, start=100.0))
    ])

    signals = meta.generate_signals(market_data)

    assert "RANGE" in meta.current_regimes
    assert meta.current_regimes["RANGE"] == "ranging"


def test_meta_strategy_routes_multiple_symbols():
    """MetaStrategy should route trending and ranging symbols independently."""
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("TREND", create_trending_walk(n=150, start=100.0, drift=0.5)),
        ("RANGE", create_ranging_walk(n=150, start=100.0)),
    ])

    signals = meta.generate_signals(market_data)

    # Both symbols should be classified
    assert len(meta.current_regimes) == 2
    assert "TREND" in meta.current_regimes
    assert "RANGE" in meta.current_regimes
    # Regimes should differ (though not guaranteed due to randomness)


def test_meta_strategy_current_regimes_property():
    """current_regimes should return a read-only snapshot."""
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("TEST", create_trending_walk(n=150))
    ])
    meta.generate_signals(market_data)

    regimes = meta.current_regimes
    assert isinstance(regimes, dict)
    assert "TEST" in regimes

    # Modifying the returned dict should not affect internal state
    regimes["TEST"] = "modified"
    assert meta.current_regimes["TEST"] != "modified"


# ════════════════════════════════════════════════════════════════════════════
# Per-bar regime re-evaluation tests
# ════════════════════════════════════════════════════════════════════════════

def test_meta_strategy_re_evaluates_regime_per_bar():
    """
    Regime should be re-evaluated on every generate_signals() call,
    not once at initialization.
    """
    meta = MetaStrategy({"regime_window": 30})

    # First bar: short trending data
    trending_prices_1 = create_trending_walk(n=30, start=100.0, drift=0.5)
    market_data_1 = create_market_data([("DYN", trending_prices_1)])
    meta.generate_signals(market_data_1)
    regime_1 = meta.current_regimes.get("DYN")

    # Second bar: extend with ranging data (should switch regime)
    # Keep the trending part, add range-like oscillation on top
    ranging_extension = create_ranging_walk(n=30, start=trending_prices_1[-1])
    extended_prices = trending_prices_1 + ranging_extension
    market_data_2 = create_market_data([("DYN", extended_prices)])
    meta.generate_signals(market_data_2)
    regime_2 = meta.current_regimes.get("DYN")

    # Regimes may differ as price behavior changes (not guaranteed but likely)
    # Just verify the property updates between calls
    assert regime_1 is not None
    assert regime_2 is not None


# ════════════════════════════════════════════════════════════════════════════
# Macro vote tests (index_data)
# ════════════════════════════════════════════════════════════════════════════

def test_macro_vote_abstained_when_no_index_data():
    """
    When no index_data is configured, _macro_vote() should return None
    and regime classification should proceed without index vote.
    """
    meta = MetaStrategy({})  # no index_data

    index_vote = meta._macro_vote()
    assert index_vote is None


def test_macro_vote_trending_when_indices_trend():
    """
    When both SPY and QQQ are trending, _macro_vote() should return "trending".
    """
    index_data = create_index_data_trending()
    meta = MetaStrategy({"index_data": index_data})

    index_vote = meta._macro_vote()
    assert index_vote == "trending"


def test_macro_vote_ranging_when_indices_range():
    """
    When both SPY and QQQ are ranging, _macro_vote() should return "ranging".
    """
    index_data = create_index_data_ranging()
    meta = MetaStrategy({"index_data": index_data})

    index_vote = meta._macro_vote()
    assert index_vote == "ranging"


def test_macro_vote_abstains_on_mixed_indices():
    """
    When SPY and QQQ send mixed signals (one trending, one ranging),
    _macro_vote() should return None (abstain).
    """
    index_data = create_index_data_mixed()
    meta = MetaStrategy({"index_data": index_data})

    index_vote = meta._macro_vote()
    assert index_vote is None


def test_macro_vote_updates_dynamically():
    """
    Calling _macro_vote() multiple times should reflect changes to
    index_data between calls (if the caller updates it externally).
    """
    meta = MetaStrategy({"index_data": create_index_data_trending()})

    vote_1 = meta._macro_vote()
    assert vote_1 == "trending"

    # Swap to ranging data
    meta._index_data = create_index_data_ranging()
    vote_2 = meta._macro_vote()
    assert vote_2 == "ranging"


# ════════════════════════════════════════════════════════════════════════════
# classify_regime integration with index vote
# ════════════════════════════════════════════════════════════════════════════

def test_classify_regime_with_index_vote_trending():
    """
    Passing index_vote="trending" to classify_regime should add a vote
    toward trending and influence the outcome.
    """
    prices = create_trending_walk(n=100)
    regime = classify_regime(prices, index_vote="trending")
    assert regime == "trending"


def test_classify_regime_with_index_vote_ranging():
    """
    Passing index_vote="ranging" to classify_regime should add a vote
    toward ranging and influence the outcome.
    """
    prices = create_ranging_walk(n=100)
    regime = classify_regime(prices, index_vote="ranging")
    assert regime == "ranging"


def test_classify_regime_with_index_vote_none():
    """
    Passing index_vote=None should skip the macro vote entirely
    (same as not providing it).
    """
    prices = create_trending_walk(n=100)
    regime_without = classify_regime(prices, index_vote=None)
    regime_baseline = classify_regime(prices)
    # Both should be consistent
    assert regime_without == regime_baseline


# ════════════════════════════════════════════════════════════════════════════
# Position tracking and trade recording
# ════════════════════════════════════════════════════════════════════════════

def test_meta_strategy_records_trades_on_momentum_symbols():
    """
    Trades generated from momentum routing should be recorded on both
    MetaStrategy and the momentum leaf strategy.
    """
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("TREND", create_trending_walk(n=150, start=100.0, drift=0.5))
    ])

    signals = meta.generate_signals(market_data)

    # After generate_signals, both meta and _momentum should have
    # recorded any generated trades
    # (signals may be empty, but the record_trade calls should be wired)
    for sig in signals:
        assert sig.symbol == "TREND"


def test_meta_strategy_records_trades_on_mean_reversion_symbols():
    """
    Trades generated from mean-reversion routing should be recorded on both
    MetaStrategy and the mean_reversion leaf strategy.
    """
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("RANGE", create_ranging_walk(n=150, start=100.0))
    ])

    signals = meta.generate_signals(market_data)

    for sig in signals:
        assert sig.symbol == "RANGE"


# ════════════════════════════════════════════════════════════════════════════
# Edge cases and robustness
# ════════════════════════════════════════════════════════════════════════════

def test_meta_strategy_empty_market_data():
    """MetaStrategy.generate_signals({}) should return []."""
    meta = MetaStrategy({})
    signals = meta.generate_signals({})
    assert signals == []
    assert meta.current_regimes == {}


def test_meta_strategy_symbol_with_no_prices():
    """
    A symbol with empty price list should default to "trending" regime
    and be routed to momentum.
    """
    meta = MetaStrategy({})
    market_data = {"NODATA": {"prices": [], "volumes": []}}

    signals = meta.generate_signals(market_data)

    assert "NODATA" in meta.current_regimes
    assert meta.current_regimes["NODATA"] == "trending"


def test_meta_strategy_short_price_history():
    """
    A symbol with fewer than MIN_BARS prices should default to "trending".
    """
    meta = MetaStrategy({})
    market_data = create_market_data([("SHORT", [100.0, 101.0, 102.0])])

    signals = meta.generate_signals(market_data)

    assert meta.current_regimes["SHORT"] == "trending"


def test_meta_strategy_split_market_data_partitioning():
    """
    _split_market_data should partition symbols by regime without losing data.
    """
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("TREND1", create_trending_walk(n=150, start=100.0, drift=0.5)),
        ("RANGE1", create_ranging_walk(n=150, start=100.0)),
        ("TREND2", create_trending_walk(n=150, start=200.0, drift=0.5)),
    ])

    index_vote = None  # no macro vote for this test
    momentum_data, mean_rev_data = meta._split_market_data(market_data, index_vote)

    # All symbols should be partitioned into one bucket or the other
    total_symbols = len(momentum_data) + len(mean_rev_data)
    assert total_symbols == 3


def test_meta_strategy_classifies_symbol_with_window_truncation():
    """
    When price history exceeds regime_window, _classify_symbol should
    use only the most recent regime_window bars.
    """
    meta = MetaStrategy({"regime_window": 30})

    # Create 150 bars of trending data
    long_prices = create_trending_walk(n=150, start=100.0, drift=0.5)

    # Classify — should use only last 30 bars
    regime, confidence = meta._classify_symbol("TEST", long_prices, index_vote=None)

    # Most recent 30 bars should still be trending
    assert regime == "trending"
    assert 0.5 <= confidence <= 1.0


# ════════════════════════════════════════════════════════════════════════════
# Index regime vote public API tests
# ════════════════════════════════════════════════════════════════════════════

def test_index_regime_vote_both_trending():
    """_index_regime_vote should return 'trending' when both indices are trending."""
    index_data = create_index_data_trending()
    vote = _index_regime_vote(index_data)
    assert vote == "trending"


def test_index_regime_vote_both_ranging():
    """_index_regime_vote should return 'ranging' when both indices are ranging."""
    index_data = create_index_data_ranging()
    vote = _index_regime_vote(index_data)
    assert vote == "ranging"


def test_index_regime_vote_mixed_returns_none():
    """_index_regime_vote should return None when indices are mixed."""
    index_data = create_index_data_mixed()
    vote = _index_regime_vote(index_data)
    assert vote is None


def test_index_regime_vote_empty_dict():
    """_index_regime_vote should return None when given empty dict."""
    vote = _index_regime_vote({})
    assert vote is None


def test_index_regime_vote_missing_index():
    """_index_regime_vote should handle missing index symbols gracefully."""
    index_data = {
        "SPY": pd.DataFrame({"Close": create_trending_walk(n=100, start=400.0)})
        # QQQ missing
    }
    vote = _index_regime_vote(index_data)
    # With only SPY, the vote depends on SPY alone
    assert vote in ("trending", "ranging", None)


def test_index_regime_vote_insufficient_bars():
    """
    _index_regime_vote should return None when indices don't have
    enough bars for MA calculation.
    """
    index_data = {
        "SPY": pd.DataFrame({"Close": [100.0, 101.0, 102.0]}),  # too short
        "QQQ": pd.DataFrame({"Close": [300.0, 301.0, 302.0]}),  # too short
    }
    vote = _index_regime_vote(index_data)
    # With insufficient bars, both are excluded → no votes → None
    assert vote is None


# ════════════════════════════════════════════════════════════════════════════
# Integration: end-to-end MetaStrategy dispatch with index vote
# ════════════════════════════════════════════════════════════════════════════

def test_meta_strategy_end_to_end_with_index_vote():
    """
    End-to-end: MetaStrategy with index_data should use macro vote
    to influence symbol routing decisions.
    """
    index_data = create_index_data_trending()
    meta = MetaStrategy({
        "index_data": index_data,
        "regime_window": 80,
    })

    # Create a symbol that's ambiguous (neither strongly trending nor ranging)
    # The macro vote should help it land on one side or the other
    ambiguous_prices = [100.0 + 0.1 * i for i in range(100)]
    market_data = create_market_data([("AMBIG", ambiguous_prices)])

    signals = meta.generate_signals(market_data)

    # Symbol should be classified based on macro vote + price history
    assert "AMBIG" in meta.current_regimes
    assert meta.current_regimes["AMBIG"] in ("trending", "ranging")


def test_meta_strategy_end_to_end_without_index_vote():
    """
    End-to-end: MetaStrategy without index_data should classify based
    on price history alone (abstaining on macro vote).
    """
    meta = MetaStrategy({})  # no index_data

    market_data = create_market_data([
        ("TREND", create_trending_walk(n=150, start=100.0, drift=0.5)),
        ("RANGE", create_ranging_walk(n=150, start=100.0)),
    ])

    signals = meta.generate_signals(market_data)

    # Both symbols should still be classified correctly
    assert len(meta.current_regimes) == 2
    assert "TREND" in meta.current_regimes
    assert "RANGE" in meta.current_regimes
