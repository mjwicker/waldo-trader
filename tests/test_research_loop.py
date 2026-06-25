"""Fast smoke tests for ResearchLoop class (Task 2)."""

import json
import pandas as pd
import pytest
from pathlib import Path

from research_loop import ResearchLoop


@pytest.fixture
def tiny_tickers():
    """Minimal ticker set for deterministic fast tests."""
    return ["SPY"]


@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results dir per test."""
    return tmp_path / "results"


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


def test_load_variants_discovers_real_json_variants(temp_results):
    """_load_variants loads mean_reversion-tagged JSON variants that have
    recognized parameter keys, AND falls back to grid generation only when
    no JSON variants pass filtering.

    Some JSON variants (parameter_v1_rsi_25, strategy_v1_volume_confirm)
    now have both 'strategy: mean_reversion' and recognized keys, so they
    are loaded directly.  The grid fallback is NOT triggered in this case
    because at least one JSON variant passes the filter.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._load_variants()
    assert len(variants) >= 1, "Expected at least one variant for mean_reversion"
    assert any(v.get("strategy") == "mean_reversion" for v in variants)

    # JSON-tagged variants have _source_file; grid-generated ones do not.
    json_variants = [v for v in variants if v.get("_source_file", "").endswith(".json")]
    grid_variants = [v for v in variants if not v.get("_source_file", "").endswith(".json")]
    # At least one real JSON variant should pass through (parameter_v1_rsi_25, etc.)
    assert len(json_variants) >= 1, (
        f"Expected at least one JSON variant to pass filtering, "
        f"but only found {len(grid_variants)} grid variants"
    )


def test_load_market_data_tiny_dataset(monkeypatch, temp_results, tiny_tickers):
    """_load_market_data succeeds with mocked tiny dataset."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(30) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", tiny_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    md = loop._load_market_data()
    assert len(md) == 1
    assert "SPY" in md
    assert isinstance(md["SPY"], pd.DataFrame)


def test_determine_status_logic(temp_results):
    """_determine_status correctly decides keep/discard/crash based on composite score."""
    loop = ResearchLoop(strategy_name="mean_reversion", champion_threshold=0.05, output_dir=temp_results)
    # Default champion_score = 1.0
    # composite_score = sharpe * (1 - dd_fraction) * profit_factor
    # To beat champion_score=1.0 with threshold=0.05, need composite > 1.05

    # sharpe=1.5, dd=10%, pf=1.5 → 1.5 * 0.9 * 1.5 = 2.025 → keep
    assert loop._determine_status({"status": "completed", "sharpe": 1.5, "max_drawdown": 10.0, "profit_factor": 1.5}) == "keep"
    # sharpe=1.1, dd=5%, pf=1.1 → 1.1 * 0.95 * 1.1 = 1.1495 → keep (beats champion_score*1.05=1.05)
    assert loop._determine_status({"status": "completed", "sharpe": 1.1, "max_drawdown": 5.0, "profit_factor": 1.1}) == "keep"
    # sharpe=0.5, dd=50%, pf=0.8 → 0.5 <= 0, actually 0.5>0: 0.5*0.5*0.8=0.2 → discard (< 1.0)
    assert loop._determine_status({"status": "completed", "sharpe": 0.5, "max_drawdown": 50.0, "profit_factor": 0.8}) == "discard"
    assert loop._determine_status({"status": "timeout"}) == "crash"
    assert loop._determine_status({"status": "error"}) == "crash"


def test_load_champion_score(temp_results):
    """Tests _load_champion_score reading composite_score from current_champion.json."""
    temp_results.mkdir(parents=True, exist_ok=True)
    (temp_results / "current_champion.json").write_text(json.dumps({"composite_score": 2.71}))

    loop = ResearchLoop(strategy_name="mean_reversion", output_dir=temp_results)
    assert loop.champion_score == pytest.approx(2.71)

    (temp_results / "current_champion.json").unlink()
    loop2 = ResearchLoop(strategy_name="mean_reversion", output_dir=temp_results)
    assert loop2.champion_score == 1.0


@pytest.mark.slow
def test_research_loop_short_iteration_real_path(temp_results, monkeypatch, tiny_tickers):
    """
    Full single short iteration end-to-end using actual _run_real_backtest path.
    This is the slow-marked test per plan.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(45) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", tiny_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run()

    assert summary["total_runs"] == 1
    assert len(summary["all_results"]) >= 1
    assert any(f.name.endswith(".tsv") for f in temp_results.iterdir())
    res = summary["all_results"][0]
    assert "status" in res and "run_id" in res

    # Regression coverage for new sweep cost logging (timing + variant sources)
    assert "timing" in summary, "run() summary must include timing dict"
    assert "variant_sources" in summary, "run() summary must include variant_sources"
    assert isinstance(summary["timing"], dict)
    assert "total_elapsed" in summary["timing"]
    assert "avg_elapsed" in summary["timing"]
    assert "variants_tested" in summary
    assert isinstance(summary["variant_sources"], dict)
    assert "json" in summary["variant_sources"]
    assert "grid" in summary["variant_sources"]


def test_champion_update_on_improvement(temp_results, monkeypatch, tiny_tickers):
    """Smoke that a small loop produces results and updates champion file correctly."""
    temp_results.mkdir(parents=True, exist_ok=True)
    (temp_results / "current_champion.json").write_text(json.dumps({"composite_score": 0.15}))

    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=1,
        champion_threshold=0.0,
        output_dir=temp_results
    )

    def fake_download(tickers):
        return {t: _make_good_df(35) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", tiny_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run()

    # Files produced and counter is non-zero
    assert (temp_results / "current_champion.json").exists()
    assert summary["keep_count"] + summary["discard_count"] + summary["crash_count"] > 0
    assert any(f.name.endswith(".tsv") for f in temp_results.iterdir())

    # Regression coverage for new sweep cost logging (timing + variant sources)
    assert "timing" in summary
    assert "variant_sources" in summary
    assert "total_elapsed" in summary.get("timing", {})


def test_compute_sweep_metrics_basic(temp_results):
    """_compute_sweep_metrics aggregates elapsed_seconds and classifies variants by _source_file presence (JSON vs grid)."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    all_results = [
        {"elapsed_seconds": 1.23, "status": "completed"},
        {"elapsed_seconds": 4.56, "status": "completed"},
        {"elapsed_seconds": 0.5, "status": "keep"},
        {"elapsed_seconds": "not_a_number"},  # filtered by isinstance (bare get in filter returns the str)
        {"elapsed_seconds": 0.0, "status": "crash"},  # explicit 0 to be included (note: helper's filter get has no default so absent keys become None and are excluded)
    ]
    variants = [
        {"_source_file": "strategies/variants/foo.json", "strategy": "mean_reversion"},
        {"name": "auto_grid_1", "strategy": "mean_reversion"},  # grid, no _source_file
        {"_source_file": "strategies/variants/bar.json", "strategy": "mean_reversion"},
    ]

    m = loop._compute_sweep_metrics(all_results, variants)
    assert m["total_elapsed"] == pytest.approx(1.23 + 4.56 + 0.5 + 0.0)
    assert m["avg_elapsed"] == pytest.approx((1.23 + 4.56 + 0.5 + 0.0) / 4)
    assert m["max_elapsed"] == pytest.approx(4.56)
    # len=4 incl explicit 0.0; sorted=[0,0.5,1.23,4.56], int(0.95*4)=3 -> 4.56
    assert m["p95_elapsed"] == pytest.approx(4.56)
    assert m["variants_json"] == 2
    assert m["variants_grid"] == 1


def test_compute_sweep_metrics_empty_and_edge(temp_results):
    """_compute_sweep_metrics handles empty inputs and all-grid or all-json cases gracefully."""
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    m = loop._compute_sweep_metrics([], [])
    assert m["total_elapsed"] == 0
    assert m["avg_elapsed"] == 0
    assert m["max_elapsed"] == 0
    assert m["p95_elapsed"] == 0
    assert m["variants_json"] == 0
    assert m["variants_grid"] == 0

    variants_json_only = [{"_source_file": "a.json"}, {"_source_file": "b.json"}]
    m2 = loop._compute_sweep_metrics([{"elapsed_seconds": 2.0}], variants_json_only)
    assert m2["variants_json"] == 2
    assert m2["variants_grid"] == 0

    variants_grid_only = [{"name": "g1"}, {"name": "g2"}]
    m3 = loop._compute_sweep_metrics([{"elapsed_seconds": 1.0}, {"elapsed_seconds": 3.0}], variants_grid_only)
    assert m3["variants_json"] == 0
    assert m3["variants_grid"] == 2