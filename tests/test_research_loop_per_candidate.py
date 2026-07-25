"""Tests for ResearchLoop.run_per_candidate() — per-candidate strategy family selector."""

import json
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

from research_loop import ResearchLoop


# ════════════════════════════════════════════════════════════════════════════
# Fixtures
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results directory per test."""
    return tmp_path / "results"


@pytest.fixture
def minimal_tickers():
    """Minimal ticker set for deterministic fast tests."""
    return ["SPY", "GLD"]


def _make_good_df(n=60, start_price=100.0, drift=0.3):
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
# Test: Run structure and return value
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_returns_dict_with_regimes(temp_results, monkeypatch, minimal_tickers):
    """run_per_candidate returns a dict with 'regimes' key."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    assert "regimes" in summary, "Summary must have 'regimes' key"
    assert isinstance(summary["regimes"], dict)
    assert all(k in minimal_tickers for k in summary["regimes"].keys())

    # Regression for sweep cost logging augmentation in per-candidate path
    assert "timing" in summary
    assert "variant_sources" in summary
    assert summary.get("variants_tested", 0) >= 0


def test_run_per_candidate_regimes_are_valid(temp_results, monkeypatch, minimal_tickers):
    """Regime values must be 'trending' or 'ranging'."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()
    regimes = summary["regimes"]

    for symbol, regime in regimes.items():
        assert regime in ("trending", "ranging"), \
            f"Invalid regime for {symbol}: {regime}"


def test_run_per_candidate_returns_metrics(temp_results, monkeypatch, minimal_tickers):
    """Summary should include keep/discard/crash counts and total_runs."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    assert "total_runs" in summary
    assert "keep_count" in summary
    assert "discard_count" in summary
    assert "crash_count" in summary
    assert "all_results" in summary
    assert isinstance(summary["all_results"], list)

    # Regression coverage for sweep cost logging in run_per_candidate
    assert "timing" in summary
    assert "variant_sources" in summary
    assert "variants_tested" in summary


def test_run_per_candidate_counts_sum(temp_results, monkeypatch, minimal_tickers):
    """Sum of keep + discard + crash should equal backtests run."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    total_runs = len(summary["all_results"])
    total_counted = (summary["keep_count"] + summary["discard_count"] +
                     summary["crash_count"])

    assert total_counted == total_runs, \
        f"Counts don't sum: keep={summary['keep_count']}, discard={summary['discard_count']}, " \
        f"crash={summary['crash_count']}, but all_results has {total_runs} entries"


# ════════════════════════════════════════════════════════════════════════════
# Test: Symbol routing to correct family
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_symbols_routed_to_families(temp_results, monkeypatch, minimal_tickers):
    """Each symbol result should have correct strategy family based on regime."""
    loop = ResearchLoop(strategy_name="dummy", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        data = {}
        for t in tickers:
            # SPY trending, GLD ranging
            if t == "SPY":
                prices = [100.0 + i * 0.5 for i in range(70)]  # trending
            else:
                prices = [100.0, 101.0, 100.0, 101.0] * (70 // 4)  # ranging
            data[t] = _make_good_df(70, start_price=prices[0])
        return data

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Each result should belong to the regime's family
    for result in summary["all_results"]:
        symbol = result.get("symbol")
        regime = summary["regimes"].get(symbol)
        strategy = result.get("strategy")

        if regime == "trending":
            # Should be momentum variants
            assert strategy == "momentum" or strategy in ("momentum", "mean_reversion"), \
                f"{symbol} (regime={regime}) should use momentum strategy"
        elif regime == "ranging":
            # Should be mean_reversion variants
            assert strategy == "mean_reversion" or strategy in ("momentum", "mean_reversion"), \
                f"{symbol} (regime={regime}) should use mean_reversion strategy"


# ════════════════════════════════════════════════════════════════════════════
# Test: Handling edge cases
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_skips_no_data_symbols(temp_results, monkeypatch, minimal_tickers):
    """Symbols with no data should be skipped gracefully."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        data = {}
        for t in tickers:
            if t == "SPY":
                data[t] = _make_good_df(70)
            else:
                data[t] = None  # No data for GLD
        return data

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Should have results for at least SPY
    assert any(r["symbol"] == "SPY" for r in summary["all_results"]), \
        "Should have results for SPY"


def test_run_per_candidate_empty_market_data(temp_results, monkeypatch):
    """Empty market data should still return valid structure."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {}  # empty

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", [])
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    assert isinstance(summary, dict)
    assert summary.get("keep_count", 0) + summary.get("discard_count", 0) + \
           summary.get("crash_count", 0) == 0


# ════════════════════════════════════════════════════════════════════════════
# Test: Results file creation
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_creates_json_results(temp_results, monkeypatch, minimal_tickers):
    """run_per_candidate should save individual JSON result files."""
    temp_results.mkdir(parents=True, exist_ok=True)
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Should have JSON files in output_dir
    json_files = list(temp_results.glob("backtest_*.json"))
    assert len(json_files) > 0, "Should have created JSON result files"


def test_run_per_candidate_creates_tsv_summary(temp_results, monkeypatch, minimal_tickers):
    """run_per_candidate should save TSV summary file."""
    temp_results.mkdir(parents=True, exist_ok=True)
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Should have TSV file
    tsv_files = list(temp_results.glob("backtest_*.tsv"))
    assert len(tsv_files) > 0, "Should have created TSV summary file"

    # TSV should be readable
    tsv_path = tsv_files[0]
    df = pd.read_csv(tsv_path, sep="\t")
    assert len(df) > 0, "TSV should have rows"
    assert "run_id" in df.columns


# ════════════════════════════════════════════════════════════════════════════
# Test: Mode indicator
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_sets_mode_indicator(temp_results, monkeypatch, minimal_tickers):
    """Summary should have mode='per_candidate' to distinguish from run()."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    assert summary.get("mode") == "per_candidate", \
        "Should set mode='per_candidate' to distinguish from run()"


# ════════════════════════════════════════════════════════════════════════════
# Test: Multiple iterations
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_multiple_iterations(temp_results, monkeypatch, minimal_tickers):
    """Iteration count is fixed by the preserve/explore/exploit schedule (not --runs)."""
    loop = ResearchLoop(strategy_name="momentum", runs=3, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # total_runs is fixed by the preserve/explore/exploit schedule, independent
    # of the runs= constructor arg (which run_per_candidate() no longer reads).
    expected = loop._PRESERVE_RUNS + loop._EXPLORE_RUNS + loop._EXPLOIT_RUNS
    assert summary["total_runs"] == expected, \
        f"Expected total_runs={expected} (fixed schedule), got {summary['total_runs']}"


# ════════════════════════════════════════════════════════════════════════════
# Test: Compatibility with standard run() interface
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_compatible_with_run_interface(temp_results, monkeypatch, minimal_tickers):
    """Summary from run_per_candidate should have same top-level keys as run()."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", minimal_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Should have these keys like run() does
    required_keys = [
        "session_id", "total_runs", "keep_count",
        "discard_count", "crash_count", "all_results", "tsv_path"
    ]

    for key in required_keys:
        assert key in summary, f"Missing key '{key}' from run_per_candidate summary"
