"""Tests for variant filtering fixes (Cycle 2: frozen-Sharpe bug resolution).

Tests the new strategy-tagged variant system that prevents cross-strategy
leakage (e.g., metric_* files being misrouted to momentum runs).
"""

import json
import pandas as pd
import pytest
from pathlib import Path
from io import StringIO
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
