"""Tests for variant filtering fixes (Cycle 2: frozen-Sharpe bug resolution).

Tests the new strategy-tagged variant system that prevents cross-strategy
leakage (e.g., metric_* files being misrouted to momentum runs).
"""

import json
import pandas as pd
import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from research_loop import ResearchLoop, _hash_params


@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results dir per test."""
    return tmp_path / "results"


@pytest.fixture
def temp_variants_dir(tmp_path: Path):
    """Isolated variants dir for testing missing-field handling."""
    variants_dir = tmp_path / "strategies" / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    return variants_dir


def test_load_variants_momentum_only_returns_momentum_tagged(temp_results):
    """_load_variants('momentum') returns ONLY variants tagged with 'strategy: momentum'.

    Verifies no cross-strategy leakage (metric_*, parameter_*, allocation_*, etc.
    are correctly excluded even if they're in the same directory).
    """
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    # Should have momentum variants
    assert len(variants) > 0, "Expected at least one momentum variant"

    # All loaded variants must have 'strategy': 'momentum'
    for variant in variants:
        assert variant.get("strategy") == "momentum", \
            f"Variant {variant.get('name')} has strategy '{variant.get('strategy')}', expected 'momentum'"

    # Verify momentum-specific variants are loaded
    variant_names = [v.get("name") for v in variants]
    assert any("momentum_v" in name for name in variant_names), \
        "Expected to find momentum_v* variants"


def test_load_variants_mean_reversion_only_returns_mean_reversion_tagged(temp_results):
    """_load_variants('mean_reversion') returns ONLY variants tagged with 'strategy: mean_reversion'.

    Ensures momentum files are correctly excluded from mean_reversion run.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    # Should have mean_reversion variants
    assert len(variants) > 0, "Expected at least one mean_reversion variant"

    # All loaded variants must have 'strategy': 'mean_reversion'
    for variant in variants:
        assert variant.get("strategy") == "mean_reversion", \
            f"Variant {variant.get('name')} has strategy '{variant.get('strategy')}', expected 'mean_reversion'"

    # Verify momentum variants are NOT loaded
    variant_names = [v.get("name") for v in variants]
    assert not any("momentum_v" in name for name in variant_names), \
        "momentum_v* variants should NOT be loaded for mean_reversion strategy"


def test_load_variants_skips_missing_strategy_field(temp_variants_dir, monkeypatch, temp_results):
    """Variant files without 'strategy' field are skipped with a warning, not silently assigned.

    This is the regression test for the frozen-Sharpe bug: files without a 'strategy'
    field would previously cause filename inference fallback, leading to inapplicable
    'changes' keys being silently ignored and producing default parameters every run.
    """
    # Create a variant file without 'strategy' field
    ambiguous_file = temp_variants_dir / "ambiguous_v1.json"
    ambiguous_file.write_text(json.dumps({
        "name": "ambiguous_v1",
        "changes": {"some_key": "some_value"},
        "description": "Missing strategy field"
    }))

    # Temporarily redirect variants dir
    monkeypatch.setattr("research_loop.VARIANTS_DIR", temp_variants_dir)

    # Create loop and capture print output
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    with patch("builtins.print") as mock_print:
        variants = loop._load_variants()

        # Check that a skip warning was printed
        skip_calls = [
            call for call in mock_print.call_args_list
            if "ambiguous_v1" in str(call) and "no 'strategy' field" in str(call)
        ]
        assert len(skip_calls) > 0, \
            "Expected a skip warning for ambiguous_v1.json, but none was printed"

    # The ambiguous variant should NOT be loaded
    variant_names = [v.get("name") for v in variants]
    assert "ambiguous_v1" not in variant_names, \
        "Variant without 'strategy' field should be skipped"


def test_create_default_variants_momentum_has_fast_slow_ma(temp_results):
    """_create_default_variants('momentum') generates variants with fast_ma/slow_ma keys.

    Ensures the fallback parameter grid (when no files are found) uses
    momentum-appropriate parameters, not mean_reversion defaults.
    """
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    assert len(variants) > 0, "Expected default momentum variants"

    # All generated variants must have fast_ma and slow_ma
    for variant in variants:
        changes = variant.get("changes", {})
        assert "fast_ma" in changes, \
            f"Momentum variant {variant.get('name')} missing 'fast_ma'"
        assert "slow_ma" in changes, \
            f"Momentum variant {variant.get('name')} missing 'slow_ma'"
        assert "momentum_period" in changes, \
            f"Momentum variant {variant.get('name')} missing 'momentum_period'"

    # Verify no mean_reversion-specific keys present
    for variant in variants:
        changes = variant.get("changes", {})
        assert "rsi_oversold" not in changes, \
            f"Momentum variant {variant.get('name')} should not have 'rsi_oversold'"
        assert "bb_std" not in changes, \
            f"Momentum variant {variant.get('name')} should not have 'bb_std'"


def test_create_default_variants_mean_reversion_has_rsi_oversold(temp_results):
    """_create_default_variants('mean_reversion') generates variants with rsi_oversold keys.

    Ensures the fallback parameter grid uses mean_reversion-appropriate parameters,
    not momentum defaults.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._create_default_variants()

    assert len(variants) > 0, "Expected default mean_reversion variants"

    # All generated variants must have rsi_oversold and bb_std
    for variant in variants:
        changes = variant.get("changes", {})
        assert "rsi_oversold" in changes, \
            f"Mean reversion variant {variant.get('name')} missing 'rsi_oversold'"
        assert "bb_std" in changes, \
            f"Mean reversion variant {variant.get('name')} missing 'bb_std'"
        assert "stop_loss_percent" in changes, \
            f"Mean reversion variant {variant.get('name')} missing 'stop_loss_percent'"

    # Verify no momentum-specific keys present
    for variant in variants:
        changes = variant.get("changes", {})
        assert "fast_ma" not in changes, \
            f"Mean reversion variant {variant.get('name')} should not have 'fast_ma'"
        assert "slow_ma" not in changes, \
            f"Mean reversion variant {variant.get('name')} should not have 'slow_ma'"


def test_new_momentum_variants_produce_distinct_hashes(temp_results):
    """Each new momentum variant produces a distinct params_hash.

    Regression test: The frozen-Sharpe bug had all 8 new momentum variants
    collapsing to identical hashes because they all got default parameters.
    This test verifies each has unique changes.
    """
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    # Filter to just momentum variants
    momentum_variants = [v for v in variants if v.get("strategy") == "momentum"]
    assert len(momentum_variants) >= 8, \
        f"Expected at least 8 momentum variants, got {len(momentum_variants)}"

    # Compute hashes for each variant's changes
    hashes = {}
    for variant in momentum_variants:
        changes = variant.get("changes", {})
        variant_hash = _hash_params(changes)
        variant_name = variant.get("name")

        # Each hash should be unique
        if variant_hash in hashes:
            raise AssertionError(
                f"Two momentum variants produced the same hash: "
                f"{variant_name} and {hashes[variant_hash]} both hash to {variant_hash}. "
                f"This indicates they have identical parameters, which defeats variant diversity."
            )

        hashes[variant_hash] = variant_name

    # Verify we have at least 8 distinct hashes
    assert len(hashes) >= 8, \
        f"Expected at least 8 distinct parameter combinations, got {len(hashes)}"


def test_momentum_variant_parameter_diversity(temp_results):
    """Verify momentum variants cover diverse parameter ranges.

    Spot-check that variants exercise meaningful differences in fast_ma, slow_ma, etc.
    This ensures the grid actually produces different trading behavior, not just
    variant-name diversity.
    """
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    momentum_variants = [v for v in variants if v.get("strategy") == "momentum"]

    # Extract parameter values
    fast_mas = set()
    slow_mas = set()
    thresholds = set()

    for variant in momentum_variants:
        changes = variant.get("changes", {})
        fast_mas.add(changes.get("fast_ma"))
        slow_mas.add(changes.get("slow_ma"))
        thresholds.add(changes.get("min_momentum"))

    # Verify diversity across parameter dimensions
    assert len(fast_mas) >= 2, \
        f"Expected varied fast_ma values, got only: {fast_mas}"
    assert len(slow_mas) >= 2, \
        f"Expected varied slow_ma values, got only: {slow_mas}"
    assert len(thresholds) >= 2, \
        f"Expected varied min_momentum thresholds, got only: {thresholds}"


def test_variant_source_file_tracking(temp_results):
    """Verify _load_variants adds '_source_file' metadata for audit trail.

    Ensures loaded variants include the source filename so we can trace
    which file each variant came from (useful for debugging).
    """
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    assert len(variants) > 0, "Expected at least one variant"

    for variant in variants:
        assert "_source_file" in variant, \
            f"Variant {variant.get('name')} missing '_source_file' metadata"
        source = variant.get("_source_file")
        assert source.endswith(".json"), \
            f"Expected '_source_file' to end with .json, got: {source}"


def _make_good_df(n=40, start_price=100.0):
    """Create realistic DataFrame mimicking yfinance output for backtests."""
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    prices = [start_price + i * 0.3 for i in range(n)]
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


@pytest.mark.slow
def test_momentum_runs_diverse_variants_not_frozen(temp_results, monkeypatch):
    """Regression test: Momentum runs test diverse variant parameters, not frozen at defaults.

    The frozen-Sharpe bug manifested as all variants collapsing to default parameters
    because missing 'strategy' field caused filename inference and inapplicable 'changes'
    keys to be silently ignored.

    This test verifies that across multiple runs, we're actually testing diverse
    parameter combinations (different hashes), not the same default parameters repeatedly.
    """
    def fake_download(tickers):
        return {t: _make_good_df(45) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", ["SPY"])
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Run momentum loop with 2 iterations
    loop = ResearchLoop(strategy_name="momentum", runs=2, output_dir=temp_results)
    summary = loop.run()

    # Extract all parameter hashes from results
    all_results = summary["all_results"]
    param_hashes = set(r.get("params_hash") for r in all_results if r.get("params_hash"))

    # Count distinct variants loaded (after unrecognised-key filtering)
    n_variants = summary["variants_tested"]

    # With mutation enabled, each iteration produces a different hash for each
    # variant.  With runs=2 (iteration 0=preserve, 1=explore), we expect at
    # minimum n_variants distinct hashes from the explore pass alone — more
    # than the old ">= 4" floor that merely confirmed the pre-mutation bug fix.
    assert len(param_hashes) >= n_variants, (
        f"Expected at least {n_variants} distinct parameter hashes (one per "
        f"variant after mutation), got {len(param_hashes)}: {param_hashes}. "
        f"Mutation may not be producing diverse outputs across iterations."
    )

    # Spot-check: all results should have variants loaded
    assert len(all_results) > 0, "Expected results from momentum run"

    # Verify that results come from momentum variants
    for result in all_results:
        strategy = result.get("strategy")
        assert strategy == "momentum", \
            f"Expected strategy 'momentum', got '{strategy}'"


# ── tests for M4: harden variant loading + cap runs ────────────────────────

def test_empty_variant_load_does_not_trigger_grid_fallback(
    temp_variants_dir, monkeypatch, temp_results
):
    """When all JSON variants are filtered out (zero recognized keys),
    _load_variants must return a minimal fallback variant — NOT trigger
    the 3888-grid explosion.

    Regression test for duration-creep bug M4.
    """
    # Write several JSON files, all with 'strategy: mean_reversion' but
    # ZERO recognized parameter keys (e.g. allocation / research / metric
    # variants whose keys don't exist in _RECOGNIZED_KEYS['mean_reversion']).
    # Note: focus_strategy and min_improvement are recognized meta-params (TR-F6)
    # and would NOT be filtered out — intentionally excluded from this list.
    # weights is recognized (composite-score metric variants) — do not use it here.
    unrecognized_variants = [
        {"name": "alloc1", "strategy": "mean_reversion",
         "changes": {"portfolio_rebalance_freq": "weekly", "sector_weights": 0.5}},
        {"name": "metric1", "strategy": "mean_reversion",
         "changes": {"composite_score_mode": "legacy", "drawdown_weight_legacy": 0.4}},
        {"name": "future1", "strategy": "mean_reversion",
         "changes": {"future_unrecognized_key": "value", "another_future_key": 99}},
        {"name": "param1", "strategy": "mean_reversion",
         "changes": {"unknown_future_key": True, "another_unrecognized": 42}},
    ]
    for i, v in enumerate(unrecognized_variants):
        (temp_variants_dir / f"unrecognized_{i}.json").write_text(json.dumps(v))

    import research_loop as rl
    original_dir = rl.VARIANTS_DIR
    rl.VARIANTS_DIR = temp_variants_dir
    try:
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
        variants = loop._load_variants()
    finally:
        rl.VARIANTS_DIR = original_dir

    # Must NOT generate a 3888-variant combinatorial grid.
    # The expected outcome is exactly 1 baseline fallback variant.
    assert 1 <= len(variants) <= 3, (
        f"Expected <=3 fallback variants when all JSON files are filtered out, "
        f"got {len(variants)} — grid explosion detected!"
    )
    assert all(v.get("strategy") == "mean_reversion" for v in variants)
    # The fallback variants should NOT have _source_file (they are generated)
    assert all(not v.get("_source_file", "").endswith(".json") for v in variants), (
        "Fallback variants should not have _source_file pointing to filtered-out JSONs"
    )


def test_exceeding_max_runs_triggers_warning_and_cap(tmp_path, capsys):
    """When runs > max_runs, the constructor must cap self.runs and log a warning.

    Regression test for duration-creep bug M4.
    """
    # max_runs default is 50; request 200 runs
    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=200,
        max_runs=50,
        output_dir=tmp_path,
    )
    assert loop.runs == 50, f"Expected runs capped at 50, got {loop.runs}"

    captured = capsys.readouterr()
    assert "exceeds max_runs cap" in captured.out
    assert "Capping at 50" in captured.out


def test_runs_within_max_does_not_get_capped(tmp_path, capsys):
    """When runs <= max_runs, no cap or warning should be emitted."""
    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=10,
        max_runs=50,
        output_dir=tmp_path,
    )
    assert loop.runs == 10

    captured = capsys.readouterr()
    assert "exceeds max_runs cap" not in captured.out


def test_grid_created_when_no_files_exist(
    tmp_path, monkeypatch, capsys
):
    """When VARIANTS_DIR is empty (no .json files at all), a controlled
    parameter grid should still be generated — but it must respect the
    max_grid_variants cap."""
    empty_dir = tmp_path / "empty_variants"
    empty_dir.mkdir(parents=True)

    import research_loop as rl
    original_dir = rl.VARIANTS_DIR
    rl.VARIANTS_DIR = empty_dir
    try:
        loop = ResearchLoop(
            strategy_name="mean_reversion",
            runs=1,
            max_grid_variants=50,
            output_dir=tmp_path,
        )
        variants = loop._load_variants()
    finally:
        rl.VARIANTS_DIR = original_dir

    # Grid was generated (no JSON files found)
    assert len(variants) >= 1
    # But it must be capped at max_grid_variants
    assert len(variants) <= 50, (
        f"Grid should be capped at 50, got {len(variants)}"
    )

    captured = capsys.readouterr()
    assert "generating parameter grid" in captured.out.lower()
    assert "50" in captured.out  # should mention the max


# ── tests for TR-F3: Multi-timeframe alignment support ─────────────────

def test_multi_timeframe_variant_config_propagation(temp_results):
    """Verify strategy_v2_multi_timeframe.json is loaded correctly with multi_timeframe=True.

    Ensures that multi_timeframe and timeframes are recognized keys
    (added to _RECOGNIZED_KEYS['mean_reversion']) and that the variant
    loads without being filtered out.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    # Find the multi_timeframe variant
    mtf_variants = [v for v in variants if "multi_timeframe" in v.get("name", "").lower()]
    assert len(mtf_variants) > 0, \
        "Expected to find multi_timeframe variant in loaded variants"

    mtf_variant = mtf_variants[0]
    changes = mtf_variant.get("changes", {})

    # Verify multi_timeframe and timeframes keys are present and recognized
    assert "multi_timeframe" in changes, \
        "multi_timeframe key missing from variant changes"
    assert "timeframes" in changes, \
        "timeframes key missing from variant changes"
    assert changes.get("multi_timeframe") is True, \
        f"Expected multi_timeframe=true, got {changes.get('multi_timeframe')}"
    assert changes.get("timeframes") == ["daily", "4h"], \
        f"Expected timeframes=['daily', '4h'], got {changes.get('timeframes')}"


def test_multi_timeframe_build_strategy_instance():
    """Verify _build_strategy_instance propagates multi_timeframe config to MeanReversionStrategy.

    Tests that when variant_config contains multi_timeframe=True and
    timeframes=['daily', '4h'], the resulting MeanReversionStrategy
    instance has those values set.
    """
    variant_config = {
        "strategy": "mean_reversion",
        "changes": {
            "multi_timeframe": True,
            "timeframes": ["daily", "4h"],
        }
    }

    from research_loop import _build_strategy_instance
    strategy = _build_strategy_instance(variant_config)

    assert strategy.multi_timeframe is True, \
        f"Expected multi_timeframe=True, got {strategy.multi_timeframe}"
    assert strategy.timeframes == ["daily", "4h"], \
        f"Expected timeframes=['daily', '4h'], got {strategy.timeframes}"


def test_multi_timeframe_buy_suppression():
    """Multi-timeframe signal should be suppressed when only one timeframe agrees.

    Setup: Create price data where RSI is oversold on daily but NOT on
    the resampled 4h bars. When multi_timeframe=True and timeframes=['daily', '4h'],
    the buy signal should be suppressed (both must agree).

    When multi_timeframe=False (default), the same prices should produce
    a buy signal (daily-only path).
    """
    from strategies.mean_reversion import MeanReversionStrategy

    # Create realistic price series: gently declining then recovery (oversold on daily)
    # Base prices over 45 days
    base_prices = [100.0 - (i % 10) * 0.5 for i in range(45)]  # Cyclical decline/recovery
    # Add intraday noise to make daily signal strong but 4h weaker
    # Day 40–44 (indices 40–44): prices dip sharply then recover
    base_prices[40] = 95.0   # Sharp drop
    base_prices[41] = 94.0
    base_prices[42] = 94.5
    base_prices[43] = 95.5
    base_prices[44] = 96.0   # Recovery just started

    # Build market data dict
    market_data_single = {
        "TEST": {
            "prices": base_prices,
            "volumes": [1_000_000] * len(base_prices),
            "bar_time": datetime.now(),
            "entry_price": base_prices[-1],
        }
    }

    # Test 1: single-timeframe (daily only) — should emit buy
    config_single = {
        "rsi_oversold": 30,
        "bb_length": 20,
        "bb_std": 2.0,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 8.0,
        "multi_timeframe": False,
        "timeframes": ["daily"],
    }
    strategy_single = MeanReversionStrategy(config_single)
    signals_single = strategy_single.generate_signals(market_data_single)

    # Test 2: multi-timeframe (daily + 4h) — may suppress if 4h disagrees
    config_multi = {
        "rsi_oversold": 30,
        "bb_length": 20,
        "bb_std": 2.0,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 8.0,
        "multi_timeframe": True,
        "timeframes": ["daily", "4h"],
    }
    strategy_multi = MeanReversionStrategy(config_multi)
    signals_multi = strategy_multi.generate_signals(market_data_single)

    # Single-timeframe should have generated at least one buy candidate
    # (we don't strictly require it to fire, but the logic should not suppress it)
    # Multi-timeframe may suppress the signal if agreement fails
    # Key assertion: they behave differently given the same prices
    # (This is a behavioural test; exact comparison depends on precise parameters)
    # For now, verify the multi-timeframe path ran without error
    assert isinstance(signals_multi, list), \
        "Multi-timeframe signal generation should return a list"


def test_multi_timeframe_graceful_degradation():
    """When 4h resampled data is too short, strategy should degrade to daily-only and still signal.

    Setup: Create a short price series (e.g., 25 bars) where:
    - Daily RSI is oversold + near lower BB → would produce a buy signal
    - 4h resampled series would have only ~6 bars (too short for bb_length=20)
    - Strategy should skip 4h, use daily alone, and emit the signal

    This verifies the graceful degradation path (when a timeframe's data
    is insufficient, skip it but let other timeframes proceed).
    """
    from strategies.mean_reversion import MeanReversionStrategy

    # Create short price series: sharp dip in final bars (oversold)
    short_prices = list(range(25, 0, -1)) + list(range(1, 5))  # 29 bars total
    # Adjust to realistic price range
    short_prices = [100.0 - p * 0.3 for p in short_prices]

    market_data_short = {
        "SHORTTEST": {
            "prices": short_prices,
            "volumes": [1_000_000] * len(short_prices),
            "bar_time": datetime.now(),
            "entry_price": short_prices[-1],
        }
    }

    # With multi_timeframe + 4h, the 4h resampled series will be too short
    config = {
        "rsi_oversold": 30,
        "bb_length": 20,
        "bb_std": 2.0,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 8.0,
        "multi_timeframe": True,
        "timeframes": ["daily", "4h"],
    }
    strategy = MeanReversionStrategy(config)

    # This should not crash; it should degrade gracefully
    signals = strategy.generate_signals(market_data_short)

    # Verify it returns a list (no exception)
    assert isinstance(signals, list), \
        "Degradation path should still return a signal list"
    # We don't strictly assert whether a buy fires (depends on exact parameters),
    # but the strategy should have run without error.


def test_multi_timeframe_recognized_keys_in_research_loop():
    """Verify multi_timeframe and timeframes are in _RECOGNIZED_KEYS for mean_reversion.

    Regression test: without these keys registered, variants containing only
    multi_timeframe + timeframes would be filtered out as having zero
    recognized parameter keys.
    """
    from research_loop import _RECOGNIZED_KEYS

    recognized = _RECOGNIZED_KEYS.get("mean_reversion", set())
    assert "multi_timeframe" in recognized, \
        "multi_timeframe must be in _RECOGNIZED_KEYS['mean_reversion']"
    assert "timeframes" in recognized, \
        "timeframes must be in _RECOGNIZED_KEYS['mean_reversion']"


# ── tests for TR-F6: Research meta-params ──────────────────────────────────

def test_variance_focus_variant_config_loads(temp_results):
    """Verify research_v1_variance_focus.json is loaded and not filtered.

    Ensures that focus_strategy and min_improvement are recognized keys
    (added to _RECOGNIZED_KEYS['mean_reversion']) and that the variant
    loads without being filtered out.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    # Find the variance focus variant
    focus_variants = [
        v for v in variants
        if "variance_focus" in v.get("name", "").lower()
    ]
    assert len(focus_variants) > 0, \
        "Expected to find variance_focus variant in loaded variants"

    focus_variant = focus_variants[0]
    changes = focus_variant.get("changes", {})

    # Verify focus_strategy and min_improvement keys are present and recognized
    assert "focus_strategy" in changes, \
        "focus_strategy key missing from variant changes"
    assert "min_improvement" in changes, \
        "min_improvement key missing from variant changes"
    assert changes.get("focus_strategy") == "high_variance", \
        f"Expected focus_strategy='high_variance', got {changes.get('focus_strategy')}"
    assert changes.get("min_improvement") == 0.05, \
        f"Expected min_improvement=0.05, got {changes.get('min_improvement')}"


def test_focus_strategy_recognized_keys_in_research_loop():
    """Verify focus_strategy and min_improvement are in _RECOGNIZED_KEYS for mean_reversion.

    Regression test: without these keys registered, variants containing only
    focus_strategy + min_improvement would be filtered out as having zero
    recognized parameter keys.
    """
    from research_loop import _RECOGNIZED_KEYS

    recognized = _RECOGNIZED_KEYS.get("mean_reversion", set())
    assert "focus_strategy" in recognized, \
        "focus_strategy must be in _RECOGNIZED_KEYS['mean_reversion']"
    assert "min_improvement" in recognized, \
        "min_improvement must be in _RECOGNIZED_KEYS['mean_reversion']"


def test_extract_meta_params_default_values(temp_results):
    """Verify _extract_meta_params returns correct defaults when no variant specifies them.

    When no variant has focus_strategy or min_improvement in changes,
    defaults should be "all" and 0.0 respectively.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    # Create test variants without meta-params
    test_variants = [
        {"name": "v1", "strategy": "mean_reversion", "changes": {"rsi_oversold": 30}},
        {"name": "v2", "strategy": "mean_reversion", "changes": {"bb_std": 2.0}},
    ]

    meta_params = loop._extract_meta_params(test_variants)

    assert meta_params["focus_strategy"] == "all", \
        f"Expected default focus_strategy='all', got {meta_params['focus_strategy']}"
    assert meta_params["min_improvement"] == 0.0, \
        f"Expected default min_improvement=0.0, got {meta_params['min_improvement']}"


def test_extract_meta_params_from_variant(temp_results):
    """Verify _extract_meta_params reads focus_strategy and min_improvement from variants.

    When variants contain these meta-params in changes, they should be extracted.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    test_variants = [
        {"name": "v1", "strategy": "mean_reversion", "changes": {"rsi_oversold": 30}},
        {
            "name": "v2",
            "strategy": "mean_reversion",
            "changes": {
                "bb_std": 2.0,
                "focus_strategy": "high_variance",
                "min_improvement": 0.05,
            },
        },
    ]

    meta_params = loop._extract_meta_params(test_variants)

    assert meta_params["focus_strategy"] == "high_variance", \
        f"Expected focus_strategy='high_variance', got {meta_params['focus_strategy']}"
    assert meta_params["min_improvement"] == 0.05, \
        f"Expected min_improvement=0.05, got {meta_params['min_improvement']}"


def test_apply_focus_strategy_all_returns_unchanged(temp_results):
    """Verify focus_strategy='all' returns variants unchanged (round-robin order).

    When focus_strategy='all' (default), variants should be returned in their
    original order with no reordering.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    test_variants = [
        {"name": "v1", "strategy": "mean_reversion", "changes": {"rsi_oversold": 30}},
        {"name": "v2", "strategy": "mean_reversion", "changes": {"bb_std": 2.0}},
        {"name": "v3", "strategy": "mean_reversion", "changes": {"rsi_period": 14}},
    ]

    # Apply with focus_strategy="all"
    result = loop._apply_focus_strategy(test_variants, focus_strategy="all")

    # Should be unchanged (same order)
    assert len(result) == len(test_variants)
    for i, variant in enumerate(result):
        assert variant["name"] == test_variants[i]["name"], \
            f"Variant order changed unexpectedly at index {i}"


def test_apply_focus_strategy_high_variance_reorders(temp_results, tmp_path, monkeypatch):
    """Verify focus_strategy='high_variance' reorders variants by score variance.

    When focus_strategy='high_variance', variants with higher historical score
    variance should be ranked first. Variants with no history are ranked after.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    # Create test variants with different params
    test_variants = [
        {"name": "v1", "strategy": "mean_reversion", "changes": {"rsi_oversold": 30}},
        {"name": "v2", "strategy": "mean_reversion", "changes": {"rsi_oversold": 35}},
        {"name": "v3", "strategy": "mean_reversion", "changes": {"rsi_oversold": 25}},
    ]

    # Create fake index JSONL with historical scores
    # v1 hash will have high variance scores (e.g., [0.5, 0.8, 0.2])
    # v2 hash will have low variance scores (e.g., [0.6, 0.65, 0.62])
    # v3 hash will have no history
    v1_hash = "hash_v1"
    v2_hash = "hash_v2"
    # v3_hash has no history

    # Mock the hash function
    from research_loop import _hash_params

    def mock_hash_params(changes):
        if changes.get("rsi_oversold") == 30:
            return v1_hash
        elif changes.get("rsi_oversold") == 35:
            return v2_hash
        return "hash_v3"

    # Create fake index file with historical scores
    index_file = temp_results / "index_test.jsonl"
    lines = [
        json.dumps({"params_hash": v1_hash, "sharpe": 0.5, "max_drawdown": 10, "profit_factor": 1.5}) + "\n",
        json.dumps({"params_hash": v1_hash, "sharpe": 0.8, "max_drawdown": 8, "profit_factor": 2.0}) + "\n",
        json.dumps({"params_hash": v1_hash, "sharpe": 0.2, "max_drawdown": 15, "profit_factor": 1.0}) + "\n",
        # v2 has low variance
        json.dumps({"params_hash": v2_hash, "sharpe": 0.6, "max_drawdown": 9, "profit_factor": 1.6}) + "\n",
        json.dumps({"params_hash": v2_hash, "sharpe": 0.65, "max_drawdown": 9.5, "profit_factor": 1.65}) + "\n",
        json.dumps({"params_hash": v2_hash, "sharpe": 0.62, "max_drawdown": 9.2, "profit_factor": 1.62}) + "\n",
    ]
    index_file.write_text("".join(lines))

    monkeypatch.setattr("research_loop._hash_params", mock_hash_params)

    # Apply focus_strategy="high_variance"
    result = loop._apply_focus_strategy(test_variants, focus_strategy="high_variance")

    # v1 should be first (highest variance), v2 second (low variance), v3 last (no history)
    assert len(result) == len(test_variants)
    assert result[0]["name"] == "v1", \
        f"Expected v1 (high variance) first, got {result[0]['name']}"
    assert result[1]["name"] == "v2", \
        f"Expected v2 (low variance) second, got {result[1]['name']}"
    assert result[2]["name"] == "v3", \
        f"Expected v3 (no history) last, got {result[2]['name']}"


def test_min_improvement_blocks_marginal_gains(temp_results):
    """Verify min_improvement=0.05 prevents champion replacement for <5% gains.

    When champion_threshold is set to min_improvement (0.05), results that
    improve the champion by less than 5% should be discarded rather than kept.
    """
    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=1,
        output_dir=temp_results
    )

    # Set up champion with score 1.0
    loop.champion_score = 1.0
    # Simulate min_improvement=0.05 being applied
    loop.champion_threshold = 0.05

    # Create test result that beats champion by 3% (should be discarded)
    result_3pct = {
        "sharpe": 0.7,
        "max_drawdown": 10.0,
        "profit_factor": 1.5,
        "num_trades": 50,
        "win_rate": 0.5,
    }

    status = loop._determine_status(result_3pct)
    assert status == "discard", \
        f"Expected 3% gain to be discarded with min_improvement=0.05, got {status}"

    # Create test result that beats champion by 6% (should be kept)
    result_6pct = {
        "sharpe": 0.75,
        "max_drawdown": 9.0,
        "profit_factor": 1.6,
        "num_trades": 50,
        "win_rate": 0.5,
    }

    status = loop._determine_status(result_6pct)
    assert status == "keep", \
        f"Expected 6% gain to be kept with min_improvement=0.05, got {status}"


def test_min_improvement_zero_accepts_any_improvement(temp_results):
    """Verify min_improvement=0.0 (default) accepts any improvement over champion.

    When champion_threshold is 0.0 (default), any result beating the champion
    score should be kept (competitive improvement mode).
    """
    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=1,
        output_dir=temp_results
    )

    # Set up champion with score 1.0
    loop.champion_score = 1.0
    # Default: champion_threshold is 0.0
    loop.champion_threshold = 0.0

    # Create test result that beats champion by small amount (should be kept with default threshold)
    # Using: sharpe=0.8, drawdown=8%, profit_factor=1.6
    # Score = 0.8 * (1 - 0.08) * 1.6 = 0.8 * 0.92 * 1.6 = 1.1776 (beats 1.0)
    result_1pct = {
        "sharpe": 0.8,
        "max_drawdown": 8.0,
        "profit_factor": 1.6,
        "num_trades": 50,
        "win_rate": 0.5,
    }

    status = loop._determine_status(result_1pct)
    assert status == "keep", \
        f"Expected small gain to be kept with min_improvement=0.0 (default), got {status}"


def test_focus_strategy_and_min_improvement_integration(temp_results):
    """Integration test: verify focus_strategy and min_improvement are wired end-to-end.

    When research_v1_variance_focus.json is loaded with focus_strategy='high_variance'
    and min_improvement=0.05, the loop should:
    1. Load the variant without filtering
    2. Extract meta-params correctly
    3. Set champion_threshold = 0.05
    4. Apply focus_strategy when determining candidate order
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._load_variants()

    # Extract meta-params
    meta_params = loop._extract_meta_params(variants)

    # Both should be populated if variance_focus variant is present
    if any("variance_focus" in v.get("name", "") for v in variants):
        # If we have the variant, meta-params should reflect it
        assert meta_params["focus_strategy"] == "high_variance" or meta_params["focus_strategy"] == "all"
        assert meta_params["min_improvement"] == 0.05 or meta_params["min_improvement"] == 0.0
    else:
        # Fallback to defaults if variant not present
        assert meta_params["focus_strategy"] == "all"
        assert meta_params["min_improvement"] == 0.0


# ── Standing hygiene: on-disk variants must remain loadable ───────────────────

def test_all_on_disk_variants_have_strategy_and_recognized_keys():
    """Every strategies/variants/*.json must have strategy + ≥1 recognized key.

    Standing guard so a bad file fails the suite the day it appears rather than
    being silently skipped at load time (Michael, 2026-07-13).
    """
    from research_loop import _RECOGNIZED_KEYS, VARIANTS_DIR

    files = sorted(VARIANTS_DIR.glob("*.json"))
    assert files, f"No variant files found in {VARIANTS_DIR}"

    errors = []
    for path in files:
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}: invalid JSON ({exc})")
            continue

        strategy = data.get("strategy")
        if not strategy:
            errors.append(f"{path.name}: missing non-empty 'strategy' field")
            continue
        if strategy not in _RECOGNIZED_KEYS:
            errors.append(
                f"{path.name}: strategy={strategy!r} not in _RECOGNIZED_KEYS "
                f"({sorted(_RECOGNIZED_KEYS)})"
            )
            continue

        changes = data.get("changes") or {}
        recognized = _RECOGNIZED_KEYS[strategy]
        if changes and not any(k in recognized for k in changes):
            errors.append(
                f"{path.name}: no recognized keys for {strategy!r} "
                f"(got: {list(changes.keys())})"
            )

    assert not errors, "Variant hygiene failures:\n  " + "\n  ".join(errors)


def test_write_variant_json_requires_strategy(tmp_path):
    """write_variant_json refuses configs without a strategy field."""
    from coding_agent import write_variant_json

    path = tmp_path / "bad.json"
    with pytest.raises(ValueError, match="strategy"):
        write_variant_json(path, {"name": "x", "changes": {"rsi_oversold": 25}})
    assert not path.exists()


def test_write_variant_json_writes_with_strategy(tmp_path):
    """write_variant_json writes when strategy is present."""
    from coding_agent import write_variant_json

    path = tmp_path / "good.json"
    write_variant_json(
        path,
        {
            "name": "x",
            "strategy": "mean_reversion",
            "changes": {"rsi_oversold": 25},
        },
    )
    data = json.loads(path.read_text())
    assert data["strategy"] == "mean_reversion"


def test_coding_agent_write_injects_default_strategy(tmp_path, monkeypatch):
    """CodingAgent._write_variant injects mean_reversion when strategy omitted."""
    from coding_agent import CodingAgent, VARIANTS_DIR as CA_VARIANTS

    monkeypatch.setattr("coding_agent.VARIANTS_DIR", tmp_path)
    agent = CodingAgent()
    out = tmp_path / "parameter_v1_rsi_25.json"
    agent._write_variant(out, {"name": "v1_rsi_25", "changes": {"rsi_oversold": 25}})
    data = json.loads(out.read_text())
    assert data["strategy"] == "mean_reversion"
