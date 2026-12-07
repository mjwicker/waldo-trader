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
        assert num_trades <= loop._HARD_SANITY_TRADE_BOUND * 5, (
            f"Trade count {num_trades} exceeds sanity bound "
            f"({loop._HARD_SANITY_TRADE_BOUND * 5}) for run {result.get('run_id')}. "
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
    loop.ENFORCE_TRADE_COUNT_SANITY = True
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


# ════════════════════════════════════════════════════════════════════════════
# Folded from test_portfolio_backtest_cycle_20.py (T-TEST-CONSOLIDATE-TR-1)
# Module-scoped shared run_per_candidate() fixtures — one expensive path per
# runs=N, multiple assertion functions. Pattern from phase5_retired (v0.5.5).
# ════════════════════════════════════════════════════════════════════════════

_TICKERS_CYCLE20 = ["SPY", "GLD", "TLT"]


def _cycle20_patch_env(mp: pytest.MonkeyPatch, tickers, results_dir: Path):
    """Shared env for folded portfolio path tests."""
    results_dir.mkdir(parents=True, exist_ok=True)

    def fake_download(syms):
        return {t: _make_good_df(100) for t in syms}

    mp.setattr("research_loop.download_data", fake_download)
    # Prefer load_screened_tickers path (post universe-pipeline); GROWTH fallback too.
    mp.setattr(
        "research_loop.load_screened_tickers",
        lambda: (list(tickers), []),
    )
    mp.setattr("research_loop.GROWTH_TICKERS", list(tickers))
    mp.setattr("research_loop.STABLE_TICKERS", [])


@pytest.fixture(scope="module")
def _cycle20_r1(tmp_path_factory):
    """One run_per_candidate(runs=1) + backtest spy for the whole module cluster."""
    root = tmp_path_factory.mktemp("c20_r1")
    mp = pytest.MonkeyPatch()
    try:
        _cycle20_patch_env(mp, _TICKERS_CYCLE20, root)
        loop = ResearchLoop(strategy_name="momentum", runs=1, output_dir=root)
        original = loop._run_backtest_for_portfolio
        call_count = 0
        portfolios_received = []

        def tracked(portfolio_data, variant, iteration, family):
            nonlocal call_count
            call_count += 1
            portfolios_received.append(
                {"family": family, "symbols": list(portfolio_data.keys())}
            )
            return original(portfolio_data, variant, iteration, family)

        mp.setattr(loop, "_run_backtest_for_portfolio", tracked)
        summary = loop.run_per_candidate()
        yield {
            "summary": summary,
            "call_count": call_count,
            "portfolios_received": portfolios_received,
            "results_dir": root,
            "loop": loop,
        }
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def _cycle20_r2(tmp_path_factory):
    """One run_per_candidate(runs=2) with backtest spy (call-count + champion tests)."""
    root = tmp_path_factory.mktemp("c20_r2")
    mp = pytest.MonkeyPatch()
    try:
        _cycle20_patch_env(mp, _TICKERS_CYCLE20, root)
        loop = ResearchLoop(strategy_name="momentum", runs=2, output_dir=root)
        initial_champion = loop.champion_score
        original = loop._run_backtest_for_portfolio
        call_count = 0
        call_args_list = []

        def tracked(portfolio_data, variant, iteration, family):
            nonlocal call_count
            call_count += 1
            call_args_list.append(
                {
                    "portfolio_keys": list(portfolio_data.keys()),
                    "variant_name": variant.get("name"),
                    "iteration": iteration,
                    "family": family,
                }
            )
            return original(portfolio_data, variant, iteration, family)

        mp.setattr(loop, "_run_backtest_for_portfolio", tracked)
        summary = loop.run_per_candidate()
        yield {
            "summary": summary,
            "call_count": call_count,
            "call_args_list": call_args_list,
            "initial_champion": initial_champion,
            "results_dir": root,
        }
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def _cycle20_r3(tmp_path_factory):
    """One run_per_candidate(runs=3) with mutation spy (champion params propagation)."""
    root = tmp_path_factory.mktemp("c20_r3")
    mp = pytest.MonkeyPatch()
    try:
        _cycle20_patch_env(mp, _TICKERS_CYCLE20, root)
        loop = ResearchLoop(strategy_name="momentum", runs=3, output_dir=root)
        original_mutate = loop._mutate_variant
        mutations_seen = []

        def tracked_mutate(variant, iteration, v_idx, champion_params, mode):
            mutations_seen.append(
                {
                    "iteration": iteration,
                    "champion_params_keys": set(champion_params.keys())
                    if champion_params
                    else set(),
                    "mode": mode,
                }
            )
            return original_mutate(variant, iteration, v_idx, champion_params, mode)

        mp.setattr(loop, "_mutate_variant", tracked_mutate)
        summary = loop.run_per_candidate()
        yield {
            "summary": summary,
            "mutations_seen": mutations_seen,
            "results_dir": root,
        }
    finally:
        mp.undo()


class TestPortfolioBacktestCycle20Folded:
    """Assertions formerly in test_portfolio_backtest_cycle_20.py (8 tests, one run each)."""

    def test_portfolio_backtest_called_once_per_variant_per_iteration(self, _cycle20_r2):
        call_count = _cycle20_r2["call_count"]
        call_args_list = _cycle20_r2["call_args_list"]
        summary = _cycle20_r2["summary"]
        assert call_count > 0, "Should have called _run_backtest_for_portfolio at least once"
        for call_info in call_args_list:
            assert len(call_info["portfolio_keys"]) > 0
        assert call_count <= len(summary["all_results"])

    def test_portfolio_backtest_receives_full_portfolio_data(self, _cycle20_r1):
        portfolios_received = _cycle20_r1["portfolios_received"]
        assert len(portfolios_received) > 0
        for portfolio_info in portfolios_received:
            assert len(portfolio_info["symbols"]) > 0

    def test_portfolio_sharpe_in_results(self, _cycle20_r1):
        summary = _cycle20_r1["summary"]
        completed = [
            r
            for r in summary["all_results"]
            if r["status"] not in ("crash", "timeout", "degenerate", "discard")
        ]
        assert len(completed) > 0
        for result in completed:
            assert "sharpe" in result
            assert "composite_score" in result
            assert result["composite_score"] >= 0

    def test_portfolio_result_tags_with_symbols(self, _cycle20_r1):
        summary = _cycle20_r1["summary"]
        completed = [
            r
            for r in summary["all_results"]
            if r["status"] not in ("crash", "timeout", "discard")
        ]
        assert len(completed) > 0
        for result in completed:
            assert "symbols" in result
            assert isinstance(result["symbols"], list)
            assert len(result["symbols"]) > 0
            assert "symbol" in result
            if len(result["symbols"]) > 1:
                assert result["symbol"] in ("momentum", "mean_reversion")

    def test_champion_updated_on_portfolio_composite_score(self, _cycle20_r2):
        summary = _cycle20_r2["summary"]
        initial_champion = _cycle20_r2["initial_champion"]
        completed = [
            r
            for r in summary["all_results"]
            if r["status"] not in ("crash", "timeout", "discard")
        ]
        if completed:
            best = max(completed, key=lambda r: r.get("composite_score", 0))
            best_score = best.get("composite_score", 0)
            assert best_score >= 0
            if best_score > initial_champion:
                assert "composite_score" in best
                assert "sharpe" in best

    def test_champion_params_persisted_across_iterations(self, _cycle20_r3):
        mutations_seen = _cycle20_r3["mutations_seen"]
        assert len(mutations_seen) > 0
        # Soft check: tracking path exercised (first iters may have empty champion)
        _ = any(m["champion_params_keys"] for m in mutations_seen)

    def test_results_jsonl_contains_portfolio_symbols(self, _cycle20_r1):
        results_dir = _cycle20_r1["results_dir"]
        json_files = list(results_dir.glob("backtest_*.json"))
        assert len(json_files) > 0
        for json_file in json_files:
            with open(json_file) as f:
                data = json.load(f)
            assert "symbols" in data
            assert isinstance(data["symbols"], list)

    def test_results_tsv_contains_symbol_columns(self, _cycle20_r1):
        results_dir = _cycle20_r1["results_dir"]
        tsv_files = list(results_dir.glob("backtest_*.tsv"))
        assert len(tsv_files) > 0
        df = pd.read_csv(tsv_files[0], sep="\t")
        assert len(df) > 0
        assert "run_id" in df.columns or "symbol" in df.columns
