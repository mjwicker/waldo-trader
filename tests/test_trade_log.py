"""Tests for trade logging schema."""

import tempfile
from pathlib import Path
from datetime import datetime, timedelta

from trading.trade_log import TradeEntry, HoldDurationType, TradeLog, TradeQueryResult
from trading.agent_interface import AgentTradeInterface


def test_trade_entry_basic():
    """Create and close a simple trade."""
    trade = TradeEntry(
        symbol="NVDA",
        quantity=10,
        entry_price=145.00,
        agent_reasoning="RSI < 30 mean reversion",
        confidence=0.72,
        market_regime="trend",
        hold_duration_type=HoldDurationType.SWING_TRADE,
        expected_maturity=(datetime.now() + timedelta(days=7)).isoformat(),
        maturity_reason="time-based",
    )

    assert trade.symbol == "NVDA"
    assert trade.hold_duration_type == HoldDurationType.SWING_TRADE
    assert not trade.exit_date

    # Close the trade
    trade.close_trade(149.50)
    assert trade.exit_price == 149.50
    assert trade.actual_outcome == 45.0  # (149.50 - 145.00) * 10
    assert abs(trade.outcome_percent - 3.103) < 0.01  # ~3.1%
    assert trade.exit_date is not None


def test_trade_expiration():
    """Check if trade is expired."""
    # Expired trade
    expired = TradeEntry(
        symbol="GME",
        quantity=50,
        entry_price=22.50,
        hold_duration_type=HoldDurationType.NEWS_EVENT,
        expected_maturity=(datetime.now() - timedelta(days=1)).isoformat(),
        maturity_reason="news event",
    )
    assert expired.is_expired()

    # Active trade
    active = TradeEntry(
        symbol="GME",
        quantity=50,
        entry_price=22.50,
        hold_duration_type=HoldDurationType.NEWS_EVENT,
        expected_maturity=(datetime.now() + timedelta(days=2)).isoformat(),
        maturity_reason="news event",
    )
    assert not active.is_expired()


def test_trade_log_persistence():
    """Test CSV save/load."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "test_trades.csv"

        # Create and save
        log = TradeLog(str(log_path))
        trade1 = TradeEntry(
            symbol="NVDA",
            quantity=10,
            entry_price=145.00,
            agent_reasoning="swing trade",
            confidence=0.72,
            market_regime="trend",
            hold_duration_type=HoldDurationType.SWING_TRADE,
            expected_maturity=(datetime.now() + timedelta(days=7)).isoformat(),
            maturity_reason="time-based",
        )
        log.add(trade1)

        # Load and verify
        log2 = TradeLog(str(log_path))
        assert len(log2.trades) == 1
        assert log2.trades[0].symbol == "NVDA"
        assert log2.trades[0].hold_duration_type == HoldDurationType.SWING_TRADE


def test_agent_interface():
    """Test agent-facing API."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "test_trades.csv"
        interface = AgentTradeInterface(str(log_path))

        # Log a few trades
        trade1_id = interface.log_new_trade(
            symbol="GME",
            quantity=50,
            entry_price=22.50,
            agent_reasoning="Earnings play",
            confidence=0.72,
            market_regime="trend",
            hold_duration_type=HoldDurationType.NEWS_EVENT,
            expected_maturity=(datetime.now() + timedelta(days=2)).isoformat(),
            maturity_reason="earnings",
        )

        trade2_id = interface.log_new_trade(
            symbol="NVDA",
            quantity=10,
            entry_price=145.00,
            agent_reasoning="Swing trade",
            confidence=0.68,
            market_regime="trend",
            hold_duration_type=HoldDurationType.SWING_TRADE,
            expected_maturity=(datetime.now() + timedelta(days=7)).isoformat(),
            maturity_reason="time-based",
        )

        # Portfolio summary (before closing)
        summary = interface.get_portfolio_summary()
        assert summary["open_positions"] == 2  # Both trades still open

        # Close one
        interface.close_trade(trade1_id, 25.00, "Earnings beat")

        # Portfolio summary (after closing one)
        summary = interface.get_portfolio_summary()
        assert summary["open_positions"] == 1  # Only NVDA still open

        # Performance by strategy
        perf = interface.get_performance_by_strategy()
        assert "News Event" in perf
        assert perf["News Event"]["count"] == 1


def test_query_results():
    """Test aggregation in query results."""
    trades = [
        TradeEntry(symbol="A", quantity=1, entry_price=100, actual_outcome=50),
        TradeEntry(symbol="B", quantity=1, entry_price=100, actual_outcome=-20),
        TradeEntry(symbol="C", quantity=1, entry_price=100, actual_outcome=30),
    ]

    result = TradeQueryResult(trades)
    assert result.count == 3
    assert result.total_pnl == 60
    assert result.win_count == 2
    assert result.loss_count == 1
    assert abs(result.win_rate_percent - 66.67) < 0.01


if __name__ == "__main__":
    test_trade_entry_basic()
    test_trade_expiration()
    test_trade_log_persistence()
    test_agent_interface()
    test_query_results()
    print("✓ All tests passed")
