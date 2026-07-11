"""Tests for portfolio backtest path (TR-1) — portfolio-level Sharpe scoring and per-symbol breakdown."""

import json
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

from research_loop import (
    ResearchLoop,
    _compute_per_symbol_scores,
    _composite_score,
)


@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results directory per test."""
    return tmp_path / "results"


@pytest.fixture
def multi_symbol_tickers():
    """Multi-symbol portfolio for portfolio backtest tests."""
    return ["SPY", "GLD", "TLT"]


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
# Test: _compute_per_symbol_scores() unit tests
# ════════════════════════════════════════════════════════════════════════════

def test_compute_per_symbol_scores_empty_trades():
    """_compute_per_symbol_scores handles empty trade list gracefully."""
    result = _compute_per_symbol_scores([])
    assert result == {}

    result_none = _compute_per_symbol_scores(None)
    assert result_none == {}


def test_compute_per_symbol_scores_single_symbol():
    """_compute_per_symbol_scores groups single-symbol trades correctly."""
    trades = [
        {"symbol": "SPY", "action": "buy", "pnl": 0},
        {"symbol": "SPY", "action": "sell", "pnl": 100.0},
        {"symbol": "SPY", "action": "buy", "pnl": 0},
        {"symbol": "SPY", "action": "sell", "pnl": 50.0},
        {"symbol": "SPY", "action": "buy", "pnl": 0},
        {"symbol": "SPY", "action": "sell", "pnl": -25.0},
    ]

    result = _compute_per_symbol_scores(trades)

    assert "SPY" in result
    spy_scores = result["SPY"]
    assert spy_scores["num_trades"] == 3  # 3 sell trades
    assert spy_scores["win_rate"] == pytest.approx(2.0 / 3.0)  # 2 wins out of 3
    assert spy_scores["profit_factor"] == pytest.approx(150.0 / 25.0)  # (100+50) / 25
    assert spy_scores["net_pnl"] == pytest.approx(100.0 + 50.0 - 25.0)  # 125


def test_compute_per_symbol_scores_multi_symbol():
    """_compute_per_symbol_scores correctly separates symbols."""
    trades = [
        # SPY: 2 wins (+100, +50), 1 loss (-25)
        {"symbol": "SPY", "action": "sell", "pnl": 100.0},
        {"symbol": "SPY", "action": "sell", "pnl": 50.0},
        {"symbol": "SPY", "action": "sell", "pnl": -25.0},
        # GLD: 1 win (+80), 1 loss (-30)
        {"symbol": "GLD", "action": "sell", "pnl": 80.0},
        {"symbol": "GLD", "action": "sell", "pnl": -30.0},
        # TLT: 1 win (+60)
        {"symbol": "TLT", "action": "sell", "pnl": 60.0},
    ]

    result = _compute_per_symbol_scores(trades)

    assert len(result) == 3
    assert "SPY" in result
    assert "GLD" in result
    assert "TLT" in result

    # SPY: 2 wins, 1 loss, pf=(100+50)/25=6.0
    assert result["SPY"]["num_trades"] == 3
    assert result["SPY"]["win_rate"] == pytest.approx(2.0 / 3.0)
    assert result["SPY"]["profit_factor"] == pytest.approx(6.0)
    assert result["SPY"]["net_pnl"] == pytest.approx(125.0)

    # GLD: 1 win, 1 loss, pf=80/30≈2.67
    assert result["GLD"]["num_trades"] == 2
    assert result["GLD"]["win_rate"] == pytest.approx(0.5)
    assert result["GLD"]["profit_factor"] == pytest.approx(80.0 / 30.0)
    assert result["GLD"]["net_pnl"] == pytest.approx(50.0)

    # TLT: 1 win, 0 losses, pf=inf
    assert result["TLT"]["num_trades"] == 1
    assert result["TLT"]["win_rate"] == 1.0
    assert result["TLT"]["profit_factor"] == float("inf")
    assert result["TLT"]["net_pnl"] == pytest.approx(60.0)


def test_compute_per_symbol_scores_ignores_buy_trades():
    """_compute_per_symbol_scores only counts sell trades (closing position)."""
    trades = [
        {"symbol": "SPY", "action": "buy", "pnl": 0},
        {"symbol": "SPY", "action": "sell", "pnl": 100.0},
        {"symbol": "SPY", "action": "buy", "pnl": 0},  # Should be ignored
        {"symbol": "SPY", "action": "sell", "pnl": 50.0},
    ]

    result = _compute_per_symbol_scores(trades)

    # Only 2 sells should be counted
    assert result["SPY"]["num_trades"] == 2


def test_compute_per_symbol_scores_zero_pnl_trades():
    """_compute_per_symbol_scores treats zero-PnL trades as losses (breakeven)."""
    trades = [
        {"symbol": "SPY", "action": "sell", "pnl": 100.0},
        {"symbol": "SPY", "action": "sell", "pnl": 0.0},  # breakeven = loss
        {"symbol": "SPY", "action": "sell", "pnl": -50.0},
    ]

    result = _compute_per_symbol_scores(trades)

    # 1 win, 2 losses (0 and -50 are both <= 0)
    assert result["SPY"]["num_trades"] == 3
    assert result["SPY"]["win_rate"] == pytest.approx(1.0 / 3.0)
    assert result["SPY"]["profit_factor"] == pytest.approx(100.0 / 50.0)
    assert result["SPY"]["net_pnl"] == pytest.approx(50.0)


def test_compute_per_symbol_scores_all_losses():
    """_compute_per_symbol_scores handles all-loss scenarios (zero profit_factor)."""
    trades = [
        {"symbol": "SPY", "action": "sell", "pnl": -10.0},
        {"symbol": "SPY", "action": "sell", "pnl": -20.0},
    ]

    result = _compute_per_symbol_scores(trades)

    assert result["SPY"]["num_trades"] == 2
    assert result["SPY"]["win_rate"] == 0.0
    assert result["SPY"]["profit_factor"] == 0.0
    assert result["SPY"]["net_pnl"] == pytest.approx(-30.0)


def test_compute_per_symbol_scores_missing_symbol_key():
    """_compute_per_symbol_scores skips trades with no symbol key."""
    trades = [
        {"symbol": "SPY", "action": "sell", "pnl": 100.0},
        {"action": "sell", "pnl": 50.0},  # no symbol key
        {"symbol": "GLD", "action": "sell", "pnl": 75.0},
    ]

    result = _compute_per_symbol_scores(trades)

    assert len(result) == 2
    assert "SPY" in result
    assert "GLD" in result


# ════════════════════════════════════════════════════════════════════════════
# Test: Champion file structure and portfolio_sharpe field
# ════════════════════════════════════════════════════════════════════════════

def test_update_champion_writes_portfolio_sharpe(temp_results):
    """_update_champion() writes portfolio_sharpe field (primary sort field)."""
    temp_results.mkdir(parents=True, exist_ok=True)
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    # Mock result from portfolio backtest
    result = {
        "run_id": "portfolio_momentum_test_1_abc123",
        "strategy": "momentum",
        "sharpe": 1.75,  # portfolio Sharpe from combined equity curve
        "max_drawdown": 15.0,
        "win_rate": 0.35,
        "profit_factor": 2.5,
        "total_return": 500.0,
        "composite_score": 2.84,
        "per_symbol_scores": {
            "SPY": {"num_trades": 10, "win_rate": 0.4, "profit_factor": 2.0, "net_pnl": 200.0},
            "GLD": {"num_trades": 8, "win_rate": 0.25, "profit_factor": 3.0, "net_pnl": 150.0},
        },
        "variant_config": {"strategy": "momentum", "changes": {"fast_ma": 50}},
    }

    loop._update_champion(result)

    champion_file = temp_results / "current_champion.json"
    assert champion_file.exists()

    with open(champion_file) as f:
        champion = json.load(f)

    # portfolio_sharpe must be present and non-None
    assert "portfolio_sharpe" in champion
    assert champion["portfolio_sharpe"] is not None
    assert isinstance(champion["portfolio_sharpe"], (int, float))
    assert champion["portfolio_sharpe"] == 1.75


def test_update_champion_writes_per_symbol_scores(temp_results):
    """_update_champion() writes per_symbol_scores (analysis breakdown)."""
    temp_results.mkdir(parents=True, exist_ok=True)
    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

    per_sym = {
        "SPY": {"num_trades": 15, "win_rate": 0.5, "profit_factor": 1.8, "net_pnl": 300.0},
        "GLD": {"num_trades": 12, "win_rate": 0.3, "profit_factor": 2.5, "net_pnl": 250.0},
        "TLT": {"num_trades": 8, "win_rate": 0.625, "profit_factor": 1.5, "net_pnl": 100.0},
    }

    result = {
        "run_id": "portfolio_mean_reversion_test_1_xyz789",
        "strategy": "mean_reversion",
        "sharpe": 2.1,
        "max_drawdown": 10.0,
        "win_rate": 0.45,
        "profit_factor": 2.0,
        "total_return": 650.0,
        "composite_score": 3.78,
        "per_symbol_scores": per_sym,
        "variant_config": {"strategy": "mean_reversion", "changes": {"rsi_period": 14}},
    }

    loop._update_champion(result)

    champion_file = temp_results / "current_champion.json"
    with open(champion_file) as f:
        champion = json.load(f)

    # per_symbol_scores must be present and match
    assert "per_symbol_scores" in champion
    assert champion["per_symbol_scores"] == per_sym
    assert len(champion["per_symbol_scores"]) == 3


def test_update_champion_empty_per_symbol_scores_for_single_symbol(temp_results):
    """_update_champion() accepts empty per_symbol_scores for single-symbol runs."""
    temp_results.mkdir(parents=True, exist_ok=True)
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    result = {
        "run_id": "single_symbol_test",
        "strategy": "momentum",
        "sharpe": 1.2,
        "max_drawdown": 20.0,
        "win_rate": 0.3,
        "profit_factor": 1.5,
        "total_return": 400.0,
        "composite_score": 1.44,
        "per_symbol_scores": {},  # Empty for single-symbol runs
        "variant_config": {"strategy": "momentum", "changes": {}},
    }

    loop._update_champion(result)

    champion_file = temp_results / "current_champion.json"
    with open(champion_file) as f:
        champion = json.load(f)

    assert champion["per_symbol_scores"] == {}
    assert "portfolio_sharpe" in champion


# ════════════════════════════════════════════════════════════════════════════
# Test: Portfolio backtest integration
# ════════════════════════════════════════════════════════════════════════════

def test_run_per_candidate_produces_per_symbol_scores(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """run_per_candidate() populates per_symbol_scores when running portfolio backtests."""
    loop = ResearchLoop(
        strategy_name="momentum",
        runs=1,
        champion_threshold=0.0,
        output_dir=temp_results
    )

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # All results should have per_symbol_scores (may be empty if no trades)
    for result in summary.get("all_results", []):
        if result.get("status") == "completed":
            assert "per_symbol_scores" in result
            assert isinstance(result["per_symbol_scores"], dict)


def test_run_backtest_for_portfolio_sets_per_symbol_scores(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """_run_backtest_for_portfolio() computes per_symbol_scores."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Load market data for portfolio
    loop._load_market_data()
    portfolio_data = {t: loop.market_data[t] for t in multi_symbol_tickers if t in loop.market_data}

    variant = {
        "strategy": "momentum",
        "name": "test_variant",
        "changes": {"fast_ma": 50, "slow_ma": 200},
    }

    result = loop._run_backtest_for_portfolio(portfolio_data, variant, 1, "momentum")

    # Must have per_symbol_scores (may be empty if no trades)
    assert "per_symbol_scores" in result
    assert isinstance(result["per_symbol_scores"], dict)


# ════════════════════════════════════════════════════════════════════════════
# Test: Trade count sanity bounds (200-trade cap)
# ════════════════════════════════════════════════════════════════════════════

def test_trade_count_within_sanity_bound(temp_results, monkeypatch, multi_symbol_tickers):
    """Portfolio backtests should keep trade count within 200-trade sanity bound."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    for result in summary.get("all_results", []):
        num_trades = result.get("num_trades", 0)
        # Sanity check: backtests must stay at or below the hard 200-trade
        # sanity bound.  Failing this indicates parameter explosion, not
        # normal trading.
        assert num_trades <= loop._HARD_SANITY_TRADE_BOUND, (
            f"Trade count {num_trades} exceeds hard sanity bound "
            f"({loop._HARD_SANITY_TRADE_BOUND}) for run {result.get('run_id')}. "
            f"Likely signal-generation parameter explosion."
        )


def test_hard_trade_count_sanity_bound_fires_before_dynamic_threshold(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """The hard 200-trade bound fires even on the first run, before dynamic threshold."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Inject a backtest result with 250 trades — this should be caught
    # by the hard sanity bound before the dynamic threshold even runs.
    result = {"num_trades": 250, "run_id": "exploding"}
    with pytest.raises(AssertionError, match="exceeds hard sanity bound"):
        loop._validate_trade_count(result)


def test_hard_trade_count_sanity_bound_passes_at_exactly_200(
    temp_results, multi_symbol_tickers
):
    """The hard 200-trade bound does NOT fire at exactly 200 trades (<= not <)."""
    loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=temp_results)

    # At exactly the bound, the check should pass through to the dynamic threshold.
    # With no history, the dynamic threshold is skipped, so this returns "".
    result = {"num_trades": 200, "run_id": "exactly_200"}
    msg = loop._validate_trade_count(result)
    assert msg == "", (
        f"Expected no error at exactly 200 trades, got: {msg}"
    )


def test_champion_has_portfolio_sharpe_as_primary_field(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """After a sweep, the promoted champion has portfolio_sharpe as the primary field used for sorting."""
    loop = ResearchLoop(
        strategy_name="momentum",
        runs=1,
        champion_threshold=0.0,
        output_dir=temp_results
    )

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    summary = loop.run_per_candidate()

    # Check if champion was updated
    champion_file = temp_results / "current_champion.json"
    if champion_file.exists():
        with open(champion_file) as f:
            champion = json.load(f)

        # portfolio_sharpe must be the primary sort field
        assert "portfolio_sharpe" in champion
        assert "sharpe" in champion
        # They should be equal (both from combined equity curve)
        assert champion["portfolio_sharpe"] == champion["sharpe"]


def test_run_per_candidate_champion_has_non_none_portfolio_sharpe(
    temp_results, monkeypatch, multi_symbol_tickers
):
    """After run_per_candidate completes, any promoted champion has non-None portfolio_sharpe."""
    loop = ResearchLoop(
        strategy_name="momentum",
        runs=1,
        champion_threshold=-100.0,  # Very low threshold to force a champion update
        output_dir=temp_results
    )

    def fake_download(tickers):
        return {t: _make_good_df(70) for t in tickers}

    monkeypatch.setattr("research_loop.download_data", fake_download)
    monkeypatch.setattr("research_loop.GROWTH_TICKERS", multi_symbol_tickers)
    monkeypatch.setattr("research_loop.STABLE_TICKERS", [])

    # Initialize a baseline champion to beat
    temp_results.mkdir(parents=True, exist_ok=True)
    baseline_champion = {
        "composite_score": 0.0,
        "portfolio_sharpe": 0.0,
        "sharpe": 0.0,
    }
    (temp_results / "current_champion.json").write_text(json.dumps(baseline_champion))

    summary = loop.run_per_candidate()

    champion_file = temp_results / "current_champion.json"
    if champion_file.exists():
        with open(champion_file) as f:
            champion = json.load(f)

        # Must have portfolio_sharpe and it must be non-None
        assert "portfolio_sharpe" in champion
        assert champion["portfolio_sharpe"] is not None
        assert isinstance(champion["portfolio_sharpe"], (int, float))
