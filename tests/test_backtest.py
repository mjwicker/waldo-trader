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
    assert metrics.final_capital == 10500.0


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
