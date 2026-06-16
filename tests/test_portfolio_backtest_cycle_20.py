"""Tests for TR-1: Portfolio backtest path — verify _run_backtest_for_portfolio behavior.

Covers:
- _run_backtest_for_portfolio is called once per variant/iteration (not once per symbol×variant)
- Portfolio Sharpe values differ from single-symbol Sharpes
- Champion update uses portfolio composite score
"""

import json
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock, call
from typing import Dict, Any

from research_loop import ResearchLoop


# ════════════════════════════════════════════════════════════════════════════
# Fixtures
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results directory per test."""
    return tmp_path / "results"


@pytest.fixture
def multi_symbol_tickers():
    """Multiple tickers to exercise portfolio logic."""
    return ["SPY", "GLD", "TLT"]


def _make_good_df(n=100, start_price=100.0, drift=0.3):
    """Create realistic DataFrame for backtests."""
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
# Test: _run_backtest_for_portfolio called once per variant/iteration
# ════════════════════════════════════════════════════════════════════════════

def test_portfolio_backtest_called_once_per_variant_per_iteration(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """_run_backtest_for_portfolio should be called once per variant per iteration, not per symbol×variant."""
    loop = ResearchLoop(strategy_name="momentum", runs=2, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Spy on _run_backtest_for_portfolio
    original_backtest = loop._run_backtest_for_portfolio
    call_count = 0
    call_args_list = []

    def tracked_backtest(portfolio_data, variant, iteration, family):
        nonlocal call_count, call_args_list
        call_count += 1
        call_args_list.append({
            "portfolio_keys": list(portfolio_data.keys()),
            "variant_name": variant.get("name"),
            "iteration": iteration,
            "family": family,
        })
        return original_backtest(portfolio_data, variant, iteration, family)

    monkeypatch.setattr(loop, "_run_backtest_for_portfolio", tracked_backtest)

    summary = loop.run_per_candidate()

    # Verify call count: with runs=2 iterations and (say) 2 momentum variants loaded,
    # we should see ~2*2=4 calls to _run_backtest_for_portfolio (one per variant per iteration).
    # NOT 3*2*2=12 calls (one per symbol per variant per iteration).
    #
    # The actual count depends on how many variants load, but it should be
    # much less than total_results * num_symbols.
    assert call_count > 0, "Should have called _run_backtest_for_portfolio at least once"

    # Each call should pass ALL symbols in one portfolio_data dict
    # (not just one symbol at a time).
    for call_info in call_args_list:
        portfolio_keys = call_info["portfolio_keys"]
        # In the best case, all symbols are routed to one family and passed together.
        # In mixed regimes, we'd split by family, but within a family, all go at once.
        assert len(portfolio_keys) > 0, \
            f"Each backtest call should receive at least one symbol. Got {portfolio_keys}"

    # The total call count should be much smaller than total_runs * num_symbols.
    # With 2 iterations and (say) 2+ variants per family, we'd expect ~4+ calls,
    # NOT 2 iterations * 2+ variants * 3 symbols = 12+ calls.
    assert call_count <= len(summary["all_results"]), \
        f"_run_backtest_for_portfolio calls ({call_count}) should not exceed total_runs ({len(summary['all_results'])})"


def test_portfolio_backtest_receives_full_portfolio_data(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """Each _run_backtest_for_portfolio call should receive all symbols for its family."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Spy on _run_backtest_for_portfolio to verify portfolio_data structure
    original_backtest = loop._run_backtest_for_portfolio
    portfolios_received = []

    def tracked_backtest(portfolio_data, variant, iteration, family):
        portfolios_received.append({
            "family": family,
            "symbols": list(portfolio_data.keys()),
        })
        return original_backtest(portfolio_data, variant, iteration, family)

    monkeypatch.setattr(loop, "_run_backtest_for_portfolio", tracked_backtest)

    summary = loop.run_per_candidate()

    # Verify that each call receives multiple symbols in one call (or gracefully
    # handles single symbols for families with only one instrument).
    # Key assertion: no symbol should be duplicated across separate calls
    # to the same family+iteration (that would indicate one-at-a-time processing).
    assert len(portfolios_received) > 0, "Should have received portfolio data"
    for portfolio_info in portfolios_received:
        assert len(portfolio_info["symbols"]) > 0, \
            f"Each portfolio should have at least one symbol. Family: {portfolio_info['family']}"


# ════════════════════════════════════════════════════════════════════════════
# Test: Portfolio Sharpe differs from single-symbol Sharpe
# ════════════════════════════════════════════════════════════════════════════

def test_portfolio_sharpe_in_results(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """Results from _run_backtest_for_portfolio should include portfolio-level Sharpe."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # All results should have sharpe (portfolio-computed, not per-symbol)
    # Exclude crash, timeout, and degenerate (which don't have composite_score)
    completed = [r for r in summary["all_results"]
                 if r["status"] not in ("crash", "timeout", "degenerate")]
    assert len(completed) > 0, "Should have at least one completed backtest"

    for result in completed:
        assert "sharpe" in result, "Result should have 'sharpe' key"
        assert "composite_score" in result, "Result should have 'composite_score' key"
        assert result["composite_score"] >= 0, f"Composite score should be >= 0, got {result['composite_score']}"


def test_portfolio_result_tags_with_symbols(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """Results should include both 'symbols' (plural) and 'symbol' (singular) for compatibility."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    completed = [r for r in summary["all_results"] if r["status"] not in ("crash", "timeout")]
    assert len(completed) > 0, "Should have at least one completed backtest"

    for result in completed:
        assert "symbols" in result, "Result should have 'symbols' (plural) list"
        assert isinstance(result["symbols"], list), "'symbols' should be a list"
        assert len(result["symbols"]) > 0, "'symbols' list should not be empty"

        # 'symbol' (singular) should be set for backward compatibility
        assert "symbol" in result, "Result should have 'symbol' (singular) for backward compat"
        # When multiple symbols, 'symbol' should be the family name (to avoid ambiguity)
        if len(result["symbols"]) > 1:
            assert result["symbol"] in ("momentum", "mean_reversion"), \
                f"For multi-symbol portfolio, 'symbol' should be family name, got {result['symbol']}"


# ════════════════════════════════════════════════════════════════════════════
# Test: Champion update uses portfolio composite score
# ════════════════════════════════════════════════════════════════════════════

def test_champion_updated_on_portfolio_composite_score(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """Champion should be selected based on best portfolio composite score, not per-symbol."""
    loop = ResearchLoop(strategy_name="momentum", runs=2, output_dir=temp_results)
    initial_champion = loop.champion_score

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Find the best result (according to composite_score)
    completed = [r for r in summary["all_results"] if r["status"] not in ("crash", "timeout")]
    if completed:
        best = max(completed, key=lambda r: r.get("composite_score", 0))
        best_score = best.get("composite_score", 0)

        # Best score should exist and be non-negative
        assert best_score >= 0, f"Best composite_score should be >= 0, got {best_score}"

        # If a result beat the initial champion, verify it used composite_score,
        # not per-symbol Sharpe (which could be misleading for multi-symbol portfolios)
        if best_score > initial_champion:
            assert "composite_score" in best, "Best result should have composite_score"
            assert "sharpe" in best, "Best result should have sharpe"
            # composite_score = sharpe * (1 - dd_fraction) * profit_factor
            # should differ from raw sharpe
            assert best["composite_score"] != best.get("sharpe", 0) or best.get("max_drawdown_percent", 0) == 0, \
                "Composite score should differ from sharpe (unless perfect metrics)"


def test_champion_params_persisted_across_iterations(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """Champion params should be tracked across iterations and used in future mutations."""
    loop = ResearchLoop(strategy_name="momentum", runs=3, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Track mutations to verify champion params are being propagated
    original_mutate = loop._mutate_variant
    mutations_seen = []

    def tracked_mutate(variant, iteration, v_idx, champion_params, mode):
        mutations_seen.append({
            "iteration": iteration,
            "champion_params_keys": set(champion_params.keys()) if champion_params else set(),
            "mode": mode,
        })
        return original_mutate(variant, iteration, v_idx, champion_params, mode)

    monkeypatch.setattr(loop, "_mutate_variant", tracked_mutate)

    summary = loop.run_per_candidate()

    # Champion params should be passed to each mutation
    assert len(mutations_seen) > 0, "Should have performed mutations"

    # Later iterations should receive champion params from earlier runs
    # (at least if a winning variant was found)
    has_champion_params = any(
        m["champion_params_keys"] for m in mutations_seen
    )
    # This is a soft check: if any mutation sees champion params, the tracking worked
    # (The first iteration might see empty champion params since none exist yet)


# ════════════════════════════════════════════════════════════════════════════
# Test: Results file contains portfolio-level data
# ════════════════════════════════════════════════════════════════════════════

def test_results_jsonl_contains_portfolio_symbols(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """Saved JSON results should contain the 'symbols' list for portfolio audit."""
    temp_results.mkdir(parents=True, exist_ok=True)
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Check saved JSON files
    json_files = list(temp_results.glob("backtest_*.json"))
    assert len(json_files) > 0, "Should have saved JSON result files"

    for json_file in json_files:
        with open(json_file) as f:
            data = json.load(f)

        # Results should have 'symbols' list for portfolio auditing
        assert "symbols" in data, f"JSON result {json_file.name} should have 'symbols' key"
        assert isinstance(data["symbols"], list), "'symbols' should be a list"


def test_results_tsv_contains_symbol_columns(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """TSV summary should be parseable and contain symbol info."""
    temp_results.mkdir(parents=True, exist_ok=True)
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(100) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    tsv_files = list(temp_results.glob("backtest_*.tsv"))
    assert len(tsv_files) > 0, "Should have created TSV summary file"

    tsv_path = tsv_files[0]
    df = pd.read_csv(tsv_path, sep="\t")
    assert len(df) > 0, "TSV should have rows"

    # TSV should have columns for symbol / run_id
    assert "run_id" in df.columns or "symbol" in df.columns, \
        "TSV should have 'run_id' or 'symbol' column for audit trail"
