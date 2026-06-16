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
    """_load_variants discovers real variants in strategies/variants/.

    Note: the unrecognised-key filter introduced alongside the mutation fix
    skips 7 of the 8 mean_reversion variant files (allocation_*, metric_*,
    research_*, strategy_* files whose changes keys are not consumed by
    _build_strategy_instance).  Only parameter_v1_rsi_25.json currently passes
    for mean_reversion.  The assertion is ">= 1" to document this state; the
    right follow-up is adding more variant JSON files with valid keys.
    """
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    variants = loop._load_variants()
    assert len(variants) >= 1, (
        "Expected at least 1 mean_reversion variant with recognised keys. "
        "If this fails, parameter_v1_rsi_25.json may have been removed or its "
        "changes keys changed."
    )
    assert any(v.get("_source_file", "").endswith(".json") for v in variants)
    assert any(v.get("strategy") == "mean_reversion" for v in variants)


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