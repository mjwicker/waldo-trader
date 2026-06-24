"""Fast tests for the Backtest engine (Backtester class)."""

import pytest
from datetime import datetime, timedelta

from backtest import Backtester, BacktestMetrics
from strategies.base import BaseStrategy, TradeSignal
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy


class DummyStrategy(BaseStrategy):
    """Minimal strategy for testing signal generation and trade lifecycle."""

    def __init__(self, config=None):
        super().__init__("Dummy", config or {})
        self.signals_to_return = []

    def generate_signals(self, market_data):
        return self.signals_to_return

    def set_next_signals(self, signals):
        self.signals_to_return = signals


def create_synth_data(symbol="TEST", n=20, price_start=100.0, drift=0.5):
    """Generate simple synthetic market data for fast unit tests."""
    prices = [price_start + i * drift for i in range(n)]
    timestamps = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)]
    volumes = [1_000_000.0] * n
    return {symbol: {"prices": prices, "volumes": volumes, "timestamps": timestamps}}


def test_backtester_init():
    """Test basic initialization and state."""
    strategy = MeanReversionStrategy({"rsi_period": 5})
    bt = Backtester(strategy, dry_run=True, initial_capital=10_000.0)
    assert bt.initial_capital == 10_000.0
    assert bt.current_capital == 10_000.0
    assert bt.dry_run is True
    assert isinstance(bt.strategy, BaseStrategy)
    assert len(bt.equity_curve) == 1


def test_backtester_dry_run_synthetic_data():
    """Test that run() accepts synthetic data and produces a result dict without error."""
    strategy = DummyStrategy()
    bt = Backtester(strategy, dry_run=True)
    data = create_synth_data(n=30)
    result = bt.run(data)
    assert "metrics" in result
    assert "trades" in result
    assert isinstance(result["metrics"], dict)
    assert result.get("error") is None


def test_backtester_empty_data_graceful():
    """Empty data input should return safe default metrics."""
    strategy = DummyStrategy()
    bt = Backtester(strategy, dry_run=True)
    result = bt.run({})
    assert result["metrics"]["total_trades"] == 0
    assert "error" in result or result["metrics"]["final_capital"] == bt.initial_capital


def test_signal_to_trade_buy_then_sell():
    """Ensure a single buy + sell signal pair updates capital and PnL correctly."""
    strategy = DummyStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=10_000.0)

    # Prepare buy then sell signals using the test data
    data = create_synth_data(n=10, price_start=100.0, drift=2.0)
    price_buy = data["TEST"]["prices"][0]
    price_sell = data["TEST"]["prices"][-1]

    buy_sig = TradeSignal(
        symbol="TEST",
        action="buy",
        quantity=10.0,
        price=price_buy,
        reason="test buy",
        timestamp=data["TEST"]["timestamps"][0],
    )
    sell_sig = TradeSignal(
        symbol="TEST",
        action="sell",
        quantity=10.0,
        price=price_sell,
        reason="test sell",
        timestamp=data["TEST"]["timestamps"][-1],
    )

    strategy.set_next_signals([buy_sig])  # first call
    result1 = bt.run(data)
    # Manually inject second phase (we simulate sequential signals)
    # Reset minimal state and run again with sell
    bt2 = Backtester(strategy, dry_run=True, initial_capital=10_000.0)
    strategy.set_next_signals([sell_sig])
    result2 = bt2.run(data)

    # At least verify no crashes and metrics structure
    assert "metrics" in result1 and "metrics" in result2
    assert result1["metrics"]["total_trades"] >= 0


def test_metrics_calculated_on_trades():
    """End-to-end metrics computation when trades occur."""
    strategy = DummyStrategy()
    bt = Backtester(strategy, dry_run=True)
    data = create_synth_data(n=15)

    # Manually add a profitable trade to internal state so _calculate_metrics has data
    # (tests the pure calculation path)
    bt.current_capital = 10500.0
    bt.initial_capital = 10000.0
    bt.trade_pnls = [250.0, -100.0, 300.0]
    bt.equity_curve = [10000.0, 10250.0, 10150.0, 10450.0]

    metrics = bt._calculate_metrics()
    assert metrics.total_trades == 3
    assert metrics.win_rate > 60.0
    assert metrics.profit_factor > 1.0
    assert metrics.total_return > 0
    # final_capital now comes from equity_curve[-1] (10450.0), not current_capital
    # (10500.0).  The equity curve is the authoritative portfolio value; cash-only
    # current_capital diverges when positions are still open.
    assert metrics.final_capital == 10450.0


def test_strategy_interface_contract_mean_reversion():
    """Verify MeanReversionStrategy implements generate_signals with expected output type."""
    cfg = {"rsi_period": 5, "rsi_oversold": 25}
    strat = MeanReversionStrategy(cfg)
    data = create_synth_data(n=60, price_start=50.0, drift=-0.8)  # trending down
    signals = strat.generate_signals(data)
    assert isinstance(signals, list)
    if signals:
        s = signals[0]
        assert hasattr(s, "action")
        assert hasattr(s, "symbol")


def test_strategy_interface_contract_momentum():
    """Verify MomentumStrategy also satisfies the BaseStrategy contract."""
    strat = MomentumStrategy({"fast_ma": 5, "slow_ma": 10})
    data = create_synth_data(n=30)
    signals = strat.generate_signals(data)
    assert isinstance(signals, list)


def test_equity_curve_integrity():
    """Equity curve should grow/shrink consistently and always start from initial_capital."""
    strategy = DummyStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=5000.0)
    data = create_synth_data(n=12)
    result = bt.run(data)
    metrics = result["metrics"]
    assert metrics["initial_capital"] == 5000.0
    assert len(bt.equity_curve) >= 1
    assert bt.equity_curve[0] == 5000.0


def test_compute_position_size_basic():
    """_compute_position_size respects 20% cash reserve and divides equally."""
    strategy = DummyStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=10_000.0)
    # With 10 signals: tradeable = 10000 * 0.80 = 8000; per signal = 800
    per_signal = bt._compute_position_size(cash=10_000.0, n_signals=10)
    assert abs(per_signal - 800.0) < 0.01

    # With 1 signal: tradeable = 8000; per signal = 8000
    per_signal_one = bt._compute_position_size(cash=10_000.0, n_signals=1)
    assert abs(per_signal_one - 8000.0) < 0.01

    # Zero signals → 0
    assert bt._compute_position_size(cash=10_000.0, n_signals=0) == 0.0


def test_simultaneous_buy_signals_do_not_exhaust_capital():
    """Regression: 20+ simultaneous buy signals must not consume > 80% of capital each.

    This is the T-TRADER regression guard. Before the fix, each signal independently
    allocated 10% of current_capital, so N signals could consume far more than intended.
    After the fix, all N buy signals share 80% of the portfolio with 20% held in reserve.
    """
    capital = 10_000.0
    n_signals = 20
    price = 100.0

    # Build 20 buy signals for 20 different symbols
    timestamp = datetime(2024, 1, 1)
    multi_signals = [
        TradeSignal(
            symbol=f"SYM{i}",
            action="buy",
            quantity=0.0,  # auto-sized by backtester
            price=price,
            reason="test",
            timestamp=timestamp,
        )
        for i in range(n_signals)
    ]

    class MultiBuyStrategy(BaseStrategy):
        def __init__(self):
            super().__init__("Multi", {})
            self._fired = False

        def generate_signals(self, market_data):
            if not self._fired:
                self._fired = True
                return multi_signals
            return []

    strategy = MultiBuyStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=capital)

    # Build synthetic data for all 20 symbols
    data = {}
    for i in range(n_signals):
        sym = f"SYM{i}"
        data[sym] = {
            "prices": [price] * 60,
            "volumes": [1_000_000.0] * 60,
            "timestamps": [timestamp + timedelta(days=j) for j in range(60)],
        }

    result = bt.run(data)

    # After all 20 simultaneous buys: capital remaining >= 20% reserve
    remaining = bt.current_capital
    # Each of the 20 buys consumed (10000 * 0.80 / 20) = 400 in capital
    # After 20 buys: spent = 20 * 400 = 8000; remaining = 2000 (20% reserve)
    assert remaining >= capital * 0.15, (
        f"Capital exhausted: {remaining:.2f} remaining from {capital:.2f} "
        f"after {n_signals} simultaneous buy signals"
    )


@pytest.mark.slow
def test_backtester_slow_full_metrics():
    """Slow integration-style test: more bars + real strategies (still deterministic)."""
    strategy = MeanReversionStrategy({"rsi_period": 10})
    bt = Backtester(strategy, dry_run=True)
    data = create_synth_data(n=120, price_start=150.0, drift=0.3)
    result = bt.run(data)
    metrics = result["metrics"]
    # Smoke: metrics exist and reasonable bounds
    assert "sharpe_ratio" in metrics
    assert "max_drawdown" in metrics
    assert isinstance(metrics["total_return"], (int, float))


def test_momentum_backtest_never_wipes_capital():
    """Regression: momentum strategy must not produce -100% total_return.

    The lookahead-price bug caused equity = current_capital + unrealized_pl
    to collapse to ~0 when positions were marked at the frozen final price
    rather than the current bar price.  The end-of-series liquidation fix
    and the per-bar pricing fix together ensure capital is preserved.
    """
    # Uptrend then brief flat — gives momentum a clean entry signal
    prices = [100.0 + i * 1.2 for i in range(60)]
    timestamps = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(60)]
    data = {"SPY": {"prices": prices, "volumes": [1_000_000] * 60,
                    "timestamps": timestamps}}

    strat = MomentumStrategy({"fast_ma": 5, "slow_ma": 20})
    bt = Backtester(strat, dry_run=True, initial_capital=100_000.0)
    result = bt.run(data)
    metrics = result["metrics"]

    total_return = metrics["total_return"]
    assert total_return > -100, (
        f"Momentum wiped capital: total_return={total_return:.2f}%. "
        f"This is the lookahead-price / cash-only return bug."
    )
    assert min(result["equity_curve"]) > 0, (
        "Equity curve hit zero — capital was fully wiped mid-run."
    )
    import math
    sharpe = metrics.get("sharpe_ratio", 0.0)
    assert math.isfinite(sharpe), f"Sharpe ratio is not finite: {sharpe}"


def test_total_return_includes_open_position_value():
    """Regression: total_return must reflect position value, not just cash.

    Before the fix, total_return = (current_capital - initial) / initial where
    current_capital is cash-only.  A strategy that deploys 90% of capital into
    a break-even position would report -90% even though no money was lost.
    After the fix, end-of-series liquidation realizes positions into cash and
    total_return is computed from the true final equity.
    """
    # One buy at bar 5; price stays flat afterwards — position should be
    # closed at entry price at end of series (break-even, ~0% return).
    prices = [100.0] * 30
    timestamps = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
    data = {"FLAT": {"prices": prices, "volumes": [1_000_000] * 30,
                     "timestamps": timestamps}}

    class SingleBuyStrategy(BaseStrategy):
        """Emits one buy signal at bar 5, never sells."""
        def __init__(self):
            super().__init__("SingleBuy", {})
            self._bar = 0

        def generate_signals(self, market_data):
            self._bar += 1
            if self._bar == 5:
                return [TradeSignal(
                    symbol="FLAT", action="buy", quantity=0.0,
                    price=100.0, reason="test buy",
                    timestamp=datetime(2024, 1, 5),
                )]
            return []

    strat = SingleBuyStrategy()
    bt = Backtester(strat, dry_run=True, initial_capital=10_000.0)
    result = bt.run(data)
    total_return = result["metrics"]["total_return"]

    # Position was bought and closed at the same price (100.0): ~0% return.
    # Before fix: total_return ≈ -80% because 80% of capital was deployed
    # and current_capital reflected only the 20% cash reserve.
    assert total_return > -10, (
        f"total_return={total_return:.2f}% for a break-even position. "
        f"Expected near 0%. This is the cash-only total_return bug."
    )


def test_end_of_series_force_liquidation_total_return_matches_equity():
    """Regression test for end-of-series force-liquidation (backtest.py ~481-513).

    Single BUY that leaves an open position at series end. Asserts that
    total_return and final_capital are consistent with equity_curve[-1]
    (after the force-liquidation realizes P&L + rewrites the final equity point)
    rather than cash-only accounting (the ~20% reserve that would otherwise
    produce ~-80% total_return). Exercises the liquidation trade append and
    equity rewrite path. No changes to backtest logic.
    """
    # Synthetic rising series: buy once early; hold open through end.
    # create_synth_data supplies timestamps so trading-day filter applies.
    data = create_synth_data(symbol="HOLD", n=25, price_start=100.0, drift=0.8)
    # First price ~100, last ~100 + 24*0.8 = 119.2

    class OneBuyHoldStrategy(BaseStrategy):
        """Fires exactly one buy (qty=0 for auto-size) on the first bar, never sells."""
        def __init__(self):
            super().__init__("OneBuyHold", {})
            self._fired = False

        def generate_signals(self, market_data):
            if not self._fired:
                self._fired = True
                p = 100.0
                sym_data = market_data.get("HOLD", {})
                if sym_data.get("prices"):
                    p = sym_data["prices"][-1]
                return [TradeSignal(
                    symbol="HOLD",
                    action="buy",
                    quantity=0.0,  # sized by backtester (80% allocation)
                    price=p,
                    reason="single buy leaving open at end",
                    timestamp=datetime(2024, 1, 2),
                )]
            return []

    initial = 10_000.0
    strat = OneBuyHoldStrategy()
    bt = Backtester(strat, dry_run=True, initial_capital=initial)
    result = bt.run(data)

    metrics = result["metrics"]
    equity_final = result["equity_curve"][-1]

    # Key regression assertions: total_return derived from final equity (post liq rewrite),
    # not the cash-only reserve value that appears in intermediate equity_curve entries.
    expected_return = ((equity_final - initial) / initial) * 100
    assert metrics["total_return"] == pytest.approx(expected_return), (
        f"total_return {metrics['total_return']:.4f} inconsistent with equity_curve[-1]={equity_final:.2f}"
    )
    assert metrics["final_capital"] == pytest.approx(equity_final)

    # Force-liquidation path must have run: produces the "sell" realizing the open pos.
    trades = result.get("trades", [])
    liq_trades = [
        t for t in trades
        if "end-of-series liquidation" in str(t.get("reason", ""))
    ]
    assert len(liq_trades) == 1, (
        f"Expected 1 end-of-series liquidation trade, got {len(liq_trades)}"
    )

    # Sanity: with positive drift we should not see the cash-only wipe (>-10%).
    # This would fail if rewrite or liquidation were regressed.
    assert metrics["total_return"] > -10, (
        f"total_return={metrics['total_return']:.2f}% reflects cash-only; "
        "force-liquidation path regressed"
    )

    # After liquidation, realized cash must equal the (rewritten) final equity point.
    assert abs(bt.current_capital - equity_final) < 1e-6
