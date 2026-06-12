"""Tests for mean_reversion post-PDT parameter sweep (Cycle 15: PDT removal expansion).

Verifies that the expanded parameter grid (short stop-loss, short take-profit,
tighter BB widths) is correctly included after Alpaca removed PDT enforcement
from paper trading on June 4, 2026. Tests that the _RECOGNIZED_KEYS correctly
includes bb_length and rsi_period (not the stale bb_period), and that the
auto-generated sweep produces variants with the new parameter ranges while
respecting the 200-trades/run sanity guard.
"""

import json
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from research_loop import (
    ResearchLoop, _RECOGNIZED_KEYS, _hash_params, _build_strategy_instance
)


# ════════════════════════════════════════════════════════════════════════════
# Fixtures
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results directory per test."""
    return tmp_path / "results"


def _make_good_df(n=100, start_price=100.0, drift=0.3):
    """Create realistic DataFrame for backtests (standard 100-day dry-run dataset)."""
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    prices = [start_price + i * drift for i in range(n)]
    vols = [1_000_000 + i * 1000 for i in range(n)]
    df = pd.DataFrame({
        "Open": [p - 0.5 for p in prices],
        "High": [p + 1.0 for p in prices],
        "Low": [p - 1.0 for p in prices],
        "Close": prices,
        "Volume": vols,
        "Adj Close": prices
    }, index=dates)
    df.index.name = "Date"
    return df


# ════════════════════════════════════════════════════════════════════════════
# Test 1: _RECOGNIZED_KEYS includes bb_length and rsi_period
# ════════════════════════════════════════════════════════════════════════════

def test_recognized_keys_has_bb_length():
    """_RECOGNIZED_KEYS['mean_reversion'] includes 'bb_length', not stale 'bb_period'."""
    mr_keys = _RECOGNIZED_KEYS.get("mean_reversion", set())

    assert "bb_length" in mr_keys, \
        "bb_length must be in _RECOGNIZED_KEYS['mean_reversion']"

    assert "bb_period" not in mr_keys, \
        "stale 'bb_period' must NOT be in _RECOGNIZED_KEYS (use 'bb_length' instead)"


def test_recognized_keys_has_rsi_period():
    """_RECOGNIZED_KEYS['mean_reversion'] includes 'rsi_period'."""
    mr_keys = _RECOGNIZED_KEYS.get("mean_reversion", set())

    assert "rsi_period" in mr_keys, \
        "rsi_period must be in _RECOGNIZED_KEYS['mean_reversion']"


def test_recognized_keys_completeness():
    """_RECOGNIZED_KEYS['mean_reversion'] includes expected post-PDT parameters."""
    mr_keys = _RECOGNIZED_KEYS.get("mean_reversion", set())

    # Core RSI parameters
    assert "rsi_period" in mr_keys
    assert "rsi_oversold" in mr_keys
    assert "rsi_overbought" in mr_keys

    # Bollinger Band parameters (bb_length is the key, not bb_period)
    assert "bb_length" in mr_keys
    assert "bb_std" in mr_keys

    # MACD parameters
    assert "macd_fast" in mr_keys
    assert "macd_slow" in mr_keys
    assert "macd_signal" in mr_keys

    # Post-PDT stop-loss / take-profit parameters
    assert "stop_loss_percent" in mr_keys
    assert "take_profit_percent" in mr_keys


# ════════════════════════════════════════════════════════════════════════════
# Test 2: Auto-generated sweep includes post-PDT parameter ranges
# ════════════════════════════════════════════════════════════════════════════

def test_create_default_variants_includes_bb_length_axis(temp_results):
    """Auto-generated variants include bb_length in {10, 15, 20}."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    assert len(variants) > 0, "Expected default mean_reversion variants"

    # Extract all bb_length values from variants
    bb_lengths = set()
    for variant in variants:
        changes = variant.get("changes", {})
        bb_length = changes.get("bb_length")
        if bb_length is not None:
            bb_lengths.add(bb_length)

    expected_bb_lengths = {10, 15, 20}
    assert bb_lengths == expected_bb_lengths, \
        f"Expected bb_length values {expected_bb_lengths}, got {bb_lengths}"


def test_create_default_variants_includes_short_stop_loss(temp_results):
    """Auto-generated variants include stop_loss_percent in {1.5, 2.0}."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    assert len(variants) > 0, "Expected default mean_reversion variants"

    # Extract all stop_loss_percent values
    stop_losses = set()
    for variant in variants:
        changes = variant.get("changes", {})
        stop_loss = changes.get("stop_loss_percent")
        if stop_loss is not None:
            stop_losses.add(stop_loss)

    # Should include post-PDT short stop-loss values
    assert 1.5 in stop_losses, \
        f"Expected 1.5 in stop_loss_percent values, got {stop_losses}"
    assert 2.0 in stop_losses, \
        f"Expected 2.0 in stop_loss_percent values, got {stop_losses}"


def test_create_default_variants_includes_short_take_profit(temp_results):
    """Auto-generated variants include take_profit_percent in {2.0, 3.0}."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    assert len(variants) > 0, "Expected default mean_reversion variants"

    # Extract all take_profit_percent values
    take_profits = set()
    for variant in variants:
        changes = variant.get("changes", {})
        take_profit = changes.get("take_profit_percent")
        if take_profit is not None:
            take_profits.add(take_profit)

    # Should include post-PDT short take-profit values
    assert 2.0 in take_profits, \
        f"Expected 2.0 in take_profit_percent values, got {take_profits}"
    assert 3.0 in take_profits, \
        f"Expected 3.0 in take_profit_percent values, got {take_profits}"


def test_create_default_variants_includes_tight_bb_std(temp_results):
    """Auto-generated variants include tighter bb_std values {1.0, 1.25}."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    assert len(variants) > 0, "Expected default mean_reversion variants"

    # Extract all bb_std values
    bb_stds = set()
    for variant in variants:
        changes = variant.get("changes", {})
        bb_std = changes.get("bb_std")
        if bb_std is not None:
            bb_stds.add(bb_std)

    # Should include tighter BB widths
    assert 1.0 in bb_stds, \
        f"Expected 1.0 in bb_std values, got {bb_stds}"
    assert 1.25 in bb_stds, \
        f"Expected 1.25 in bb_std values, got {bb_stds}"


def test_create_default_variants_grid_is_sensible(temp_results):
    """Auto-generated grid has sensible size (not degenerate)."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    # Expected grid size: 6 RSI * 3 BB_length * 6 BB_std * 6 stop_loss * 5 take_profit
    # = 6 * 3 * 6 * 6 * 5 = 3240 variants
    # (This is a Cartesian product of the ranges)
    # We don't enforce exact size, but verify it's non-trivial (> 100)
    assert len(variants) > 100, \
        f"Expected >100 auto-generated variants, got {len(variants)}"

    # Verify all have distinct parameter combinations (at least >50 distinct hashes)
    hashes = set()
    for variant in variants:
        changes = variant.get("changes", {})
        h = _hash_params(changes)
        hashes.add(h)

    assert len(hashes) > 50, \
        f"Expected >50 distinct parameter combinations, got {len(hashes)}"


# ════════════════════════════════════════════════════════════════════════════
# Test 3: Spot-check trade count guard for aggressive parameters
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_aggressive_params_respects_trade_count_threshold(temp_results, monkeypatch):
    """Variant with stop_loss=1.5% and take_profit=2.0% respects 200-trade guard.

    This is a spot-check that the newly-included aggressive parameters don't
    explode past the 200-trades/run sanity bound on a standard 100-day dataset.
    """
    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", ["SPY"])
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Create a variant with aggressive post-PDT parameters
    aggressive_variant = {
        "name": "aggressive_mean_rev",
        "strategy": "mean_reversion",
        "changes": {
            "rsi_oversold": 30,
            "bb_length": 10,           # short BB period
            "bb_std": 1.0,             # tight BB width
            "stop_loss_percent": 1.5,  # short stop-loss (newly included)
            "take_profit_percent": 2.0, # short take-profit (newly included)
            "rsi_period": 14,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
        },
        "description": "Aggressive mean reversion variant for post-PDT sweep"
    }

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    # Manually run a single backtest with this variant
    loop._load_market_data()
    result = loop._run_single_iteration(aggressive_variant, 1)

    # Check that it didn't exceed the trade count threshold
    num_trades = result.get("num_trades", 0)
    threshold = loop.trade_count_threshold

    # The guard should fire if over threshold, or the variant should pass
    if num_trades > threshold:
        assert result.get("status") == "crash", \
            f"Variant with {num_trades} trades exceeded threshold {threshold} " \
            f"but status is not 'crash'"
    else:
        assert num_trades <= threshold, \
            f"Trade count {num_trades} should not exceed threshold {threshold}"


# ════════════════════════════════════════════════════════════════════════════
# Test 4: _build_strategy_instance passes bb_length to MeanReversionStrategy
# ════════════════════════════════════════════════════════════════════════════

def test_build_strategy_instance_passes_bb_length():
    """_build_strategy_instance correctly passes bb_length to MeanReversionStrategy."""
    variant_config = {
        "strategy": "mean_reversion",
        "changes": {
            "rsi_period": 14,
            "rsi_oversold": 30,
            "rsi_overbought": 70,
            "bb_length": 15,           # Non-default value
            "bb_std": 1.5,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "stop_loss_percent": 2.0,
            "take_profit_percent": 3.0,
        }
    }

    strategy = _build_strategy_instance(variant_config)

    # Verify the strategy was created and has the correct bb_length
    assert strategy is not None, "Strategy should be created"
    assert hasattr(strategy, 'config'), "Strategy should have config attribute"

    config = strategy.config
    assert config.get("bb_length") == 15, \
        f"Strategy config should have bb_length=15, got {config.get('bb_length')}"


def test_build_strategy_instance_uses_defaults_when_not_specified():
    """_build_strategy_instance uses sensible defaults when bb_length not in changes."""
    variant_config = {
        "strategy": "mean_reversion",
        "changes": {
            # Intentionally omit bb_length to test default
            "rsi_oversold": 30,
        }
    }

    strategy = _build_strategy_instance(variant_config)

    assert strategy is not None, "Strategy should be created"
    assert hasattr(strategy, 'config'), "Strategy should have config attribute"

    config = strategy.config
    # Default should be 20 (per research_loop.py _build_strategy_instance)
    assert config.get("bb_length") == 20, \
        f"Strategy config should default bb_length to 20, got {config.get('bb_length')}"


def test_build_strategy_instance_momentum_unchanged():
    """_build_strategy_instance momentum path is unchanged (regression test)."""
    variant_config = {
        "strategy": "momentum",
        "changes": {
            "fast_ma": 50,
            "slow_ma": 200,
            "momentum_period": 20,
            "min_momentum": 1.05,
        }
    }

    strategy = _build_strategy_instance(variant_config)

    assert strategy is not None, "Strategy should be created"
    assert hasattr(strategy, 'config'), "Strategy should have config attribute"

    config = strategy.config
    assert config.get("fast_ma") == 50
    assert config.get("slow_ma") == 200
    assert config.get("momentum_period") == 20


# ════════════════════════════════════════════════════════════════════════════
# Test 5: Variants with post-PDT parameters produce distinct hashes
# ════════════════════════════════════════════════════════════════════════════

def test_post_pdt_variants_produce_distinct_hashes(temp_results):
    """New post-PDT parameter combinations produce distinct hashes."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    # Collect variants that explicitly use the new short stop-loss values
    short_stop_loss_variants = [
        v for v in variants
        if v.get("changes", {}).get("stop_loss_percent") in (1.5, 2.0)
    ]

    assert len(short_stop_loss_variants) > 0, \
        "Expected variants with short stop_loss values to be generated"

    # Compute hashes for these variants
    hashes = {}
    for variant in short_stop_loss_variants[:50]:  # Sample first 50
        changes = variant.get("changes", {})
        h = _hash_params(changes)

        assert h not in hashes or hashes[h] == variant.get("name"), \
            f"Duplicate hash {h} for variant {variant.get('name')} " \
            f"and {hashes[h]}"
        hashes[h] = variant.get("name")

    # Verify we have significant diversity (at least 20 distinct hashes)
    assert len(hashes) >= 20, \
        f"Expected >20 distinct hashes for short stop-loss variants, got {len(hashes)}"


# ════════════════════════════════════════════════════════════════════════════
# Test 6: Variant loading filters correctly with new keys
# ════════════════════════════════════════════════════════════════════════════

def test_load_variants_recognizes_bb_length_key(temp_results):
    """_load_variants accepts variants with bb_length (not bb_period)."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    # When no files exist, _load_variants falls back to _create_default_variants
    variants = loop._load_variants()

    # All should have bb_length, not bb_period
    for variant in variants:
        changes = variant.get("changes", {})
        if changes:  # Only check if there are changes
            assert "bb_period" not in changes, \
                f"Variant {variant.get('name')} has stale 'bb_period', should use 'bb_length'"
            # At least one key should be recognized
            recognized = _RECOGNIZED_KEYS.get("mean_reversion", set())
            has_recognized = any(k in recognized for k in changes.keys())
            assert has_recognized, \
                f"Variant {variant.get('name')} has no recognized keys"


# ════════════════════════════════════════════════════════════════════════════
# Test 7: Sanity bound is still enforced
# ════════════════════════════════════════════════════════════════════════════

def test_trade_count_threshold_enforced(temp_results):
    """Trade count threshold is computed and available."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    threshold = loop.trade_count_threshold

    # Should be a positive integer <= 200
    assert isinstance(threshold, int), \
        f"trade_count_threshold should be int, got {type(threshold)}"
    assert 1 <= threshold <= 200, \
        f"trade_count_threshold should be in [1, 200], got {threshold}"
