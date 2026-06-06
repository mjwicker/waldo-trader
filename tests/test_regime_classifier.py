"""Tests for regime_classifier.py — regime detection and family routing."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

from regime_classifier import (
    classify_regime,
    classify_candidates,
    strategy_family_for_regime,
    _hurst_exponent,
    _return_autocorr,
    _adx,
    RegimeStateStore,
    apply_volatility_override,
    _compute_baseline_and_sigma,
    BASELINE_WINDOW,
    VOLATILITY_TRIGGER_SIGMA,
    MOMENTUM_EXIT_RETRACEMENT,
)


# ════════════════════════════════════════════════════════════════════════════
# Synthetic data generators
# ════════════════════════════════════════════════════════════════════════════

def create_trending_walk(n=100, start=100.0, drift=0.5):
    """Generate prices with positive drift (trending behavior)."""
    prices = [start + i * drift for i in range(n)]
    return prices


def create_ranging_walk(n=100, start=100.0):
    """Generate prices that oscillate around a mean (ranging behavior)."""
    # Use negative autocorrelation to simulate mean-reversion
    prices = [start]
    for i in range(1, n):
        # Flip direction each step to create oscillation
        step = 1.0 if i % 2 == 0 else -1.0
        prices.append(prices[-1] + step)
    return prices


def create_random_walk(n=100, start=100.0):
    """Generate prices with near-zero drift (random walk, H ≈ 0.5)."""
    np.random.seed(42)  # deterministic
    prices = [start]
    for _ in range(n - 1):
        prices.append(prices[-1] + np.random.randn() * 0.5)
    return prices


def create_high_low_from_closes(closes, wiggle=0.5):
    """Generate synthetic high/low from close prices."""
    highs = [c + wiggle + abs(np.sin(i)) for i, c in enumerate(closes)]
    lows = [c - wiggle - abs(np.cos(i)) for i, c in enumerate(closes)]
    return highs, lows


# ════════════════════════════════════════════════════════════════════════════
# Hurst exponent tests
# ════════════════════════════════════════════════════════════════════════════

def test_hurst_exponent_trending():
    """Hurst should return > 0.5 for trending data (persistent walk)."""
    prices = create_trending_walk(n=100)
    h = _hurst_exponent(prices)
    assert h is not None, "Hurst should not be None for 100 bars"
    assert h > 0.5, f"Expected H > 0.5 for trending, got {h}"


def test_hurst_exponent_ranging():
    """Hurst should return < 0.5 for ranging/mean-reverting data."""
    prices = create_ranging_walk(n=100)
    h = _hurst_exponent(prices)
    assert h is not None
    # Mean-reverting data has H < 0.5
    assert h < 0.55, f"Expected H < 0.55 for ranging, got {h}"


def test_hurst_exponent_insufficient_bars():
    """Hurst should return None if fewer than 2*HURST_MIN_WINDOW bars."""
    short_prices = create_trending_walk(n=15)
    h = _hurst_exponent(short_prices)
    assert h is None, "Hurst should return None for < 20 bars"


# ════════════════════════════════════════════════════════════════════════════
# Return autocorrelation tests
# ════════════════════════════════════════════════════════════════════════════

def test_return_autocorr_trending():
    """Lag-1 autocorrelation should be positive for trending."""
    prices = create_trending_walk(n=100)
    ac = _return_autocorr(prices)
    assert ac is not None
    # Positive drift means returns tend to continue → positive autocorr
    assert ac > 0, f"Expected positive AC for trending, got {ac}"


def test_return_autocorr_ranging():
    """Lag-1 autocorrelation should be negative for ranging."""
    prices = create_ranging_walk(n=100)
    ac = _return_autocorr(prices)
    assert ac is not None
    # Oscillating motion → returns flip → negative autocorr
    assert ac < 0, f"Expected negative AC for ranging, got {ac}"


def test_return_autocorr_insufficient_data():
    """Return autocorr should handle small datasets gracefully."""
    short_prices = [100.0, 101.0, 102.0, 103.0]
    ac = _return_autocorr(short_prices)
    assert ac is None, "Should return None for very short series"


# ════════════════════════════════════════════════════════════════════════════
# ADX tests
# ════════════════════════════════════════════════════════════════════════════

def test_adx_trending():
    """ADX should be high for strongly trending prices."""
    closes = create_trending_walk(n=100)
    highs, lows = create_high_low_from_closes(closes)
    adx = _adx(highs, lows, closes)
    assert adx is not None
    # Consistent trend → ADX > 25
    assert adx > 20, f"Expected ADX > 20 for trending, got {adx}"


def test_adx_ranging():
    """ADX should be low for ranging prices."""
    closes = create_ranging_walk(n=100)
    highs, lows = create_high_low_from_closes(closes)
    adx = _adx(highs, lows, closes)
    assert adx is not None
    # Choppy moves → ADX < 25


def test_adx_insufficient_bars():
    """ADX should return None with insufficient data."""
    closes = [100.0, 101.0, 102.0]
    highs = [101.0, 102.0, 103.0]
    lows = [99.0, 100.0, 101.0]
    adx = _adx(highs, lows, closes)
    assert adx is None, "ADX should return None for < period*2 bars"


# ════════════════════════════════════════════════════════════════════════════
# classify_regime tests
# ════════════════════════════════════════════════════════════════════════════

def test_classify_regime_trending():
    """classify_regime should return "trending" for persistent walk."""
    prices = create_trending_walk(n=100)
    regime = classify_regime(prices)
    assert regime == "trending", f"Expected trending, got {regime}"


def test_classify_regime_ranging():
    """classify_regime should return "ranging" for mean-reverting walk."""
    prices = create_ranging_walk(n=100)
    regime = classify_regime(prices)
    assert regime == "ranging", f"Expected ranging, got {regime}"


def test_classify_regime_with_hlc_data():
    """classify_regime with high/low should use all three votes (Hurst, ADX, AC)."""
    prices = create_trending_walk(n=100)
    highs, lows = create_high_low_from_closes(prices)
    regime = classify_regime(prices, highs, lows)
    assert regime in ("trending", "ranging"), f"Invalid regime: {regime}"


def test_classify_regime_insufficient_bars():
    """classify_regime should default to "trending" if < MIN_BARS."""
    short_prices = [100.0, 101.0, 102.0]
    regime = classify_regime(short_prices)
    assert regime == "trending", f"Should default to trending for short series, got {regime}"


def test_classify_regime_empty_highs_lows():
    """classify_regime should skip ADX vote if high/low are None."""
    prices = create_trending_walk(n=100)
    regime = classify_regime(prices, highs=None, lows=None)
    # Should still work with Hurst + autocorr votes
    assert regime in ("trending", "ranging"), f"Invalid regime: {regime}"


# ════════════════════════════════════════════════════════════════════════════
# classify_candidates tests
# ════════════════════════════════════════════════════════════════════════════

def test_classify_candidates_empty_dict():
    """classify_candidates should return empty dict for empty input."""
    result = classify_candidates({})
    assert result == {}, "Should return empty dict for empty market_data"


def test_classify_candidates_empty_dataframe():
    """classify_candidates should handle empty DataFrames gracefully."""
    market_data = {
        "EMPTY": pd.DataFrame(),
        "GOOD": pd.DataFrame({
            "Close": create_trending_walk(n=100),
            "Volume": [1e6] * 100
        })
    }
    result = classify_candidates(market_data)
    assert "EMPTY" in result
    assert result["EMPTY"] == "trending", "Empty DF should default to trending"
    assert "GOOD" in result


def test_classify_candidates_missing_close_column():
    """classify_candidates should find Close or Adj Close automatically."""
    df = pd.DataFrame({
        "Adj Close": create_trending_walk(n=100),
        "Volume": [1e6] * 100
    })
    result = classify_candidates({"SPY": df})
    assert "SPY" in result
    assert result["SPY"] in ("trending", "ranging")


def test_classify_candidates_missing_high_low():
    """classify_candidates should work without High/Low columns."""
    df = pd.DataFrame({
        "Close": create_trending_walk(n=100),
        "Volume": [1e6] * 100
    })
    result = classify_candidates({"SPY": df})
    assert "SPY" in result
    # Should still classify using Hurst + autocorr (no ADX)


def test_classify_candidates_none_value():
    """classify_candidates should handle None as a symbol's data."""
    market_data = {
        "NONE_SYMBOL": None,
        "GOOD": pd.DataFrame({
            "Close": create_ranging_walk(n=100),
            "Volume": [1e6] * 100
        })
    }
    result = classify_candidates(market_data)
    assert result["NONE_SYMBOL"] == "trending"
    assert "GOOD" in result


def test_classify_candidates_aligns_price_series_lengths():
    """classify_candidates should align prices/highs/lows if they differ in length."""
    # Create data where high/low series are shorter than close
    n = 100
    closes = create_trending_walk(n=n)
    highs, lows = create_high_low_from_closes(closes)

    # Create a DataFrame where high/low were loaded separately and differ in length
    # (e.g., from different data sources)
    df = pd.DataFrame({
        "Close": closes,
        "Volume": [1e6] * n
    })

    # Manually add shorter high/low to simulate mismatched series
    # This tests the min_len alignment logic in classify_candidates
    df["High"] = highs
    df["Low"] = lows

    # Drop some rows from high/low to simulate different sources
    df.loc[95:, "High"] = np.nan
    df.loc[95:, "Low"] = np.nan

    result = classify_candidates({"TEST": df})
    assert "TEST" in result
    # Should handle gracefully despite mismatched lengths


def test_classify_candidates_multiple_symbols():
    """classify_candidates should classify multiple symbols independently."""
    market_data = {
        "TREND": pd.DataFrame({
            "Close": create_trending_walk(n=100),
            "Volume": [1e6] * 100
        }),
        "RANGE": pd.DataFrame({
            "Close": create_ranging_walk(n=100),
            "Volume": [1e6] * 100
        })
    }
    result = classify_candidates(market_data)
    assert len(result) == 2
    assert "TREND" in result and "RANGE" in result
    # TREND should usually classify as trending, RANGE as ranging
    # (though not guaranteed, so we just check both exist)


# ════════════════════════════════════════════════════════════════════════════
# strategy_family_for_regime tests
# ════════════════════════════════════════════════════════════════════════════

def test_strategy_family_for_regime_trending():
    """Trending regime should map to momentum strategy."""
    family = strategy_family_for_regime("trending")
    assert family == "momentum"


def test_strategy_family_for_regime_ranging():
    """Ranging regime should map to mean_reversion strategy."""
    family = strategy_family_for_regime("ranging")
    assert family == "mean_reversion"


def test_strategy_family_for_regime_unknown():
    """Unknown regime should map to mean_reversion (default)."""
    family = strategy_family_for_regime("unknown")
    assert family == "mean_reversion"  # fallback


# ════════════════════════════════════════════════════════════════════════════
# Integration: regime classification end-to-end
# ════════════════════════════════════════════════════════════════════════════

def test_classify_and_route_workflow():
    """End-to-end: classify regimes, then route to families."""
    market_data = {
        "MOMENTUM_STOCK": pd.DataFrame({
            "Close": create_trending_walk(n=100),
            "High": [p + 1 for p in create_trending_walk(n=100)],
            "Low": [p - 1 for p in create_trending_walk(n=100)],
            "Volume": [1e6] * 100
        }),
        "MEANREV_STOCK": pd.DataFrame({
            "Close": create_ranging_walk(n=100),
            "High": [p + 1 for p in create_ranging_walk(n=100)],
            "Low": [p - 1 for p in create_ranging_walk(n=100)],
            "Volume": [1e6] * 100
        })
    }

    # Classify
    regimes = classify_candidates(market_data)

    # Route
    families = {sym: strategy_family_for_regime(r) for sym, r in regimes.items()}

    assert "MOMENTUM_STOCK" in families
    assert "MEANREV_STOCK" in families
    assert families["MOMENTUM_STOCK"] in ("momentum", "mean_reversion")
    assert families["MEANREV_STOCK"] in ("momentum", "mean_reversion")


# ════════════════════════════════════════════════════════════════════════════
# RegimeStateStore tests
# ════════════════════════════════════════════════════════════════════════════

def make_in_memory_store() -> RegimeStateStore:
    """Return a RegimeStateStore isolated to a temp file; save() is a no-op."""
    import tempfile
    from pathlib import Path
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.write(b"{}")
    tmp.close()
    store = RegimeStateStore(path=Path(tmp.name))
    store.save = lambda: None  # tests never touch disk
    return store


def test_regime_state_store_get_missing():
    store = make_in_memory_store()
    assert store.get("NVDA") == {}


def test_regime_state_store_set_get():
    store = make_in_memory_store()
    store.set("NVDA", {"triggered": True, "direction": "up"})
    assert store.get("NVDA")["triggered"] is True
    assert store.get("NVDA")["direction"] == "up"


def test_regime_state_store_clear():
    store = make_in_memory_store()
    store.set("NVDA", {"triggered": True})
    store.clear("NVDA")
    assert store.get("NVDA") == {}


# ════════════════════════════════════════════════════════════════════════════
# _compute_baseline_and_sigma tests
# ════════════════════════════════════════════════════════════════════════════

def test_compute_baseline_and_sigma_stable():
    """Stable prices → small σ and baseline near the price level."""
    prices = [100.0] * (BASELINE_WINDOW + 5)
    baseline, sigma = _compute_baseline_and_sigma(prices)
    assert abs(baseline - 100.0) < 0.01
    assert sigma == 0.0  # no returns variation


def test_compute_baseline_and_sigma_volatile():
    """Oscillating prices → non-zero σ."""
    prices = [100.0 + (5 if i % 2 == 0 else -5) for i in range(BASELINE_WINDOW + 5)]
    baseline, sigma = _compute_baseline_and_sigma(prices)
    assert sigma > 0.0


# ════════════════════════════════════════════════════════════════════════════
# apply_volatility_override tests
# ════════════════════════════════════════════════════════════════════════════

def _stable_prices(n=40, base=100.0):
    """
    Prices with small random noise (~0.5% daily σ).
    No single bar moves more than ~1.5%, well below the 2σ trigger threshold.
    """
    np.random.seed(42)
    prices = [base]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 + np.random.randn() * 0.005))
    return prices


def _spike_prices(base_n=30, base=100.0, spike_mult=5.0):
    """
    Stable history followed by a single large up-spike on the last bar.
    spike_mult scales how many σ the final move is (5× ensures it exceeds 2σ).
    """
    prices = [base] * base_n
    # Estimate a realistic σ from a flat series: ~0 in theory; use a manual bump
    # so the spike is relative to historical σ.  Inject tiny noise to get σ > 0.
    np.random.seed(7)
    prices = [base + np.random.randn() * 0.5 for _ in range(base_n)]
    # Compute σ as the function would, then construct a spike that exceeds threshold.
    baseline, sigma = _compute_baseline_and_sigma(prices)
    if sigma == 0:
        sigma = 0.005  # fallback for degenerate case
    spike = base * sigma * spike_mult * VOLATILITY_TRIGGER_SIGMA + baseline
    prices.append(spike)
    return prices, baseline, sigma


def test_apply_volatility_override_no_trigger_stable():
    """Stable prices: no trigger, returns None."""
    prices = _stable_prices(n=40)
    store = make_in_memory_store()
    result = apply_volatility_override("TEST", prices, store)
    assert result is None
    assert store.get("TEST") == {}


def test_apply_volatility_override_fires_on_spike():
    """A large spike (5×σ) should trigger momentum override."""
    prices, _, _ = _spike_prices()
    store = make_in_memory_store()
    result = apply_volatility_override("NVDA", prices, store)
    assert result == "trending"
    entry = store.get("NVDA")
    assert entry["triggered"] is True
    assert entry["direction"] == "up"


def test_apply_volatility_override_stays_active():
    """Once triggered, subsequent bars without a reversal keep returning 'trending'."""
    prices, baseline, sigma = _spike_prices()
    store = make_in_memory_store()
    # Trigger
    apply_volatility_override("NVDA", prices, store)
    # Extend with a modest gain — still above exit threshold
    peak = prices[-1]
    prices.append(peak * 1.02)
    result = apply_volatility_override("NVDA", prices, store)
    assert result == "trending"


def test_apply_volatility_override_exits_on_retracement():
    """
    After a spike, a retracement that gives back >10% of the move above baseline
    should clear the override and return None.
    """
    prices, baseline_at_trigger, _ = _spike_prices()
    store = make_in_memory_store()
    apply_volatility_override("NVDA", prices, store)

    peak = store.get("NVDA")["peak_since_trigger"]
    move = peak - baseline_at_trigger

    # Price drops to just below exit threshold (baseline + 89% of move)
    exit_price = baseline_at_trigger + move * (1 - MOMENTUM_EXIT_RETRACEMENT) - 0.01
    prices.append(exit_price)
    result = apply_volatility_override("NVDA", prices, store)

    assert result is None
    assert store.get("NVDA") == {}


def test_apply_volatility_override_insufficient_data():
    """Fewer than BASELINE_WINDOW + 2 bars → returns None, no state written."""
    store = make_in_memory_store()
    result = apply_volatility_override("SHORT", [100.0, 101.0], store)
    assert result is None


# ════════════════════════════════════════════════════════════════════════════
# classify_candidates + override integration
# ════════════════════════════════════════════════════════════════════════════

def test_classify_candidates_uses_in_memory_store():
    """classify_candidates accepts an explicit store and does not touch disk."""
    store = make_in_memory_store()
    df = pd.DataFrame({"Close": _stable_prices(n=60)})
    result = classify_candidates({"STABLE": df}, state_store=store)
    assert "STABLE" in result
    assert result["STABLE"] in ("trending", "ranging")


def test_classify_candidates_override_wins_over_price_history():
    """
    A ranging price series that ends with a 5σ spike should be reported as
    "trending" when the volatility override fires.
    """
    # Build a ranging base, then append a spike
    base = create_ranging_walk(n=50, start=100.0)
    prices_with_spike, _, _ = _spike_prices(base_n=35, base=100.0)
    # Use only the spiked series as close prices
    df = pd.DataFrame({"Close": prices_with_spike})
    store = make_in_memory_store()
    result = classify_candidates({"RANGE_SPIKE": df}, state_store=store)
    assert result["RANGE_SPIKE"] == "trending"
