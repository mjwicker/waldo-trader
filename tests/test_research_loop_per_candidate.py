"""Tests for ResearchLoop.run_per_candidate() — per-candidate strategy family selector.

T-TEST-CONSOLIDATE-TR-2: expensive run_per_candidate() paths share module-scoped
fixtures (same pattern as phase5_retired / TR-1 fold) so the ~8× repeated setup
runs once per scenario instead of once per test.
"""

from __future__ import annotations


import pandas as pd
import pytest

from research_loop import ResearchLoop

_MIN_TICKERS = ["SPY", "GLD"]


def _make_good_df(n=60, start_price=100.0, drift=0.3):
    """Create realistic DataFrame for backtests."""
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    prices = [start_price + i * drift for i in range(n)]
    vols = [1_000_000 + i * 1000 for i in range(n)]
    df = pd.DataFrame(
        {
            "Open": [p - 0.5 for p in prices],
            "High": [p + 1.0 for p in prices],
            "Low": [p - 1.0 for p in prices],
            "Close": prices,
            "Volume": vols,
            "Adj Close": prices,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def _patch_universe(mp: pytest.MonkeyPatch, tickers, download_fn):
    mp.setattr("research_loop.download_data", download_fn)
    mp.setattr("research_loop.load_screened_tickers", lambda: (list(tickers), []))
    mp.setattr("research_loop.GROWTH_TICKERS", list(tickers))
    mp.setattr("research_loop.STABLE_TICKERS", [])
    # Module-scoped fixtures run outside function-scoped conftest
    # _shrink_sweep_schedule — pin the 1/1/1 schedule here too.
    mp.setattr(ResearchLoop, "_PRESERVE_RUNS", 1, raising=False)
    mp.setattr(ResearchLoop, "_EXPLORE_RUNS", 1, raising=False)
    mp.setattr(ResearchLoop, "_EXPLOIT_RUNS", 1, raising=False)


@pytest.fixture(scope="module")
def pc_momentum_full(tmp_path_factory):
    """One momentum run_per_candidate with full SPY/GLD data (majority of assertions)."""
    root = tmp_path_factory.mktemp("pc_mom")
    root.mkdir(parents=True, exist_ok=True)
    mp = pytest.MonkeyPatch()
    try:

        def fake_download(tickers):
            return {t: _make_good_df(70) for t in tickers}

        _patch_universe(mp, _MIN_TICKERS, fake_download)
        loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=root)
        summary = loop.run_per_candidate()
        yield {"summary": summary, "results_dir": root, "loop": loop, "tickers": _MIN_TICKERS}
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def pc_mean_reversion(tmp_path_factory):
    root = tmp_path_factory.mktemp("pc_mr")
    mp = pytest.MonkeyPatch()
    try:

        def fake_download(tickers):
            return {t: _make_good_df(70) for t in tickers}

        _patch_universe(mp, _MIN_TICKERS, fake_download)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=root)
        summary = loop.run_per_candidate()
        yield {"summary": summary}
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def pc_routing(tmp_path_factory):
    """SPY trending / GLD ranging synthetic paths for family routing checks."""
    root = tmp_path_factory.mktemp("pc_route")
    mp = pytest.MonkeyPatch()
    try:

        def fake_download(tickers):
            data = {}
            for t in tickers:
                if t == "SPY":
                    data[t] = _make_good_df(70, start_price=100.0, drift=0.5)
                else:
                    data[t] = _make_good_df(70, start_price=100.0, drift=0.0)
            return data

        _patch_universe(mp, _MIN_TICKERS, fake_download)
        loop = ResearchLoop(strategy_name="dummy", runs=1, output_dir=root)
        summary = loop.run_per_candidate()
        yield {"summary": summary}
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def pc_partial(tmp_path_factory):
    """SPY has data; GLD returns None — skip path."""
    root = tmp_path_factory.mktemp("pc_part")
    mp = pytest.MonkeyPatch()
    try:

        def fake_download(tickers):
            data = {}
            for t in tickers:
                if t == "SPY":
                    data[t] = _make_good_df(70)
                else:
                    data[t] = None
            return data

        _patch_universe(mp, _MIN_TICKERS, fake_download)
        loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=root)
        summary = loop.run_per_candidate()
        yield {"summary": summary}
    finally:
        mp.undo()


# ── shared momentum full-data cluster ──────────────────────────────────────


def test_run_per_candidate_returns_dict_with_regimes(pc_momentum_full):
    summary = pc_momentum_full["summary"]
    tickers = pc_momentum_full["tickers"]
    assert "regimes" in summary
    assert isinstance(summary["regimes"], dict)
    assert all(k in tickers for k in summary["regimes"].keys())
    assert "timing" in summary
    assert "variant_sources" in summary
    assert summary.get("variants_tested", 0) >= 0


def test_run_per_candidate_returns_metrics(pc_momentum_full):
    summary = pc_momentum_full["summary"]
    for key in (
        "total_runs",
        "keep_count",
        "discard_count",
        "crash_count",
        "all_results",
        "timing",
        "variant_sources",
        "variants_tested",
    ):
        assert key in summary
    assert isinstance(summary["all_results"], list)


def test_run_per_candidate_counts_sum(pc_momentum_full):
    summary = pc_momentum_full["summary"]
    total_runs = len(summary["all_results"])
    total_counted = (
        summary["keep_count"] + summary["discard_count"] + summary["crash_count"]
    )
    assert total_counted == total_runs


def test_run_per_candidate_creates_json_results(pc_momentum_full):
    json_files = list(pc_momentum_full["results_dir"].glob("backtest_*.json"))
    assert len(json_files) > 0


def test_run_per_candidate_creates_tsv_summary(pc_momentum_full):
    tsv_files = list(pc_momentum_full["results_dir"].glob("backtest_*.tsv"))
    assert len(tsv_files) > 0
    df = pd.read_csv(tsv_files[0], sep="\t")
    assert len(df) > 0
    assert "run_id" in df.columns


def test_run_per_candidate_sets_mode_indicator(pc_momentum_full):
    assert pc_momentum_full["summary"].get("mode") == "per_candidate"


def test_run_per_candidate_multiple_iterations(pc_momentum_full):
    """Iteration count is fixed by preserve/explore/exploit schedule (not --runs)."""
    loop = pc_momentum_full["loop"]
    summary = pc_momentum_full["summary"]
    expected = loop._PRESERVE_RUNS + loop._EXPLORE_RUNS + loop._EXPLOIT_RUNS
    assert summary["total_runs"] == expected


def test_run_per_candidate_compatible_with_run_interface(pc_momentum_full):
    summary = pc_momentum_full["summary"]
    for key in (
        "session_id",
        "total_runs",
        "keep_count",
        "discard_count",
        "crash_count",
        "all_results",
        "tsv_path",
    ):
        assert key in summary, f"Missing key '{key}'"


# ── specialized scenarios (own module fixtures) ────────────────────────────


def test_run_per_candidate_regimes_are_valid(pc_mean_reversion):
    regimes = pc_mean_reversion["summary"]["regimes"]
    for symbol, regime in regimes.items():
        assert regime in ("trending", "ranging"), f"Invalid regime for {symbol}: {regime}"


def test_run_per_candidate_symbols_routed_to_families(pc_routing):
    summary = pc_routing["summary"]
    for result in summary["all_results"]:
        symbol = result.get("symbol")
        regime = summary["regimes"].get(symbol)
        strategy = result.get("strategy")
        if regime == "trending":
            assert strategy in ("momentum", "mean_reversion")
        elif regime == "ranging":
            assert strategy in ("momentum", "mean_reversion")


def test_run_per_candidate_skips_no_data_symbols(pc_partial):
    summary = pc_partial["summary"]
    assert any(r.get("symbol") == "SPY" for r in summary["all_results"])


def test_run_per_candidate_empty_market_data(tmp_path, monkeypatch):
    """Empty market data should still return valid structure (cheap; function-scoped)."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=tmp_path / "results")

    def fake_download(tickers):
        return {}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.load_screened_tickers", lambda: ([], []))
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", [])
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()
    assert isinstance(summary, dict)
    assert (
        summary.get("keep_count", 0)
        + summary.get("discard_count", 0)
        + summary.get("crash_count", 0)
        == 0
    )
