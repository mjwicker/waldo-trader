"""Tests for PortfolioManager cash-account sizing (x*y/z model)."""

import math
import pytest
from datetime import datetime
from unittest.mock import MagicMock
from portfolio.manager import PortfolioManager
from strategies.base import TradeSignal


# ── fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def manager(tmp_path):
    """Manager backed by a minimal config and a temp trade log."""
    cfg = {
        "segments": [
            {"name": "Growth", "allocation_percent": 60, "strategy": "momentum",
             "description": "test"},
            {"name": "Stable", "allocation_percent": 40, "strategy": "mean_reversion",
             "description": "test"},
        ],
        "global_rules": {
            "account_type": "cash",
            "daily_deploy_rate": 0.30,
            "min_holding_days": 2,
            "max_position_size_percent": 25,
            "min_trade_dollars": 1.0,
            "portfolio_rebalance_frequency_days": 7,
        },
    }
    import json
    cfg_path = tmp_path / "strategies.json"
    cfg_path.write_text(json.dumps(cfg))
    log_path = str(tmp_path / "trades.csv")
    return PortfolioManager(config_path=str(cfg_path), trade_log_path=log_path)


def make_signal(symbol="AAPL", price=100.0, reason="momentum signal"):
    return TradeSignal(symbol=symbol, action="buy", price=price,
                       quantity=0.0, reason=reason, timestamp=datetime(2024, 1, 1))


# ── can_trade ─────────────────────────────────────────────────────────────

def test_can_trade_sufficient_cash(manager):
    # 30% of $100 = $30 >= $1 min
    assert manager.can_trade(100.0) is True


def test_can_trade_zero_cash(manager):
    assert manager.can_trade(0.0) is False


def test_can_trade_below_min(manager):
    # 30% of $2 = $0.60 < $1 min
    assert manager.can_trade(2.0) is False


# ── compute_position_size ─────────────────────────────────────────────────

def test_fractionable_basic(manager):
    # 30% of $1000 / 2 signals = $150/trade; at $100/share → 1.5 shares
    qty = manager.compute_position_size(1000.0, 2, 100.0, fractionable=True)
    assert abs(qty - 1.5) < 1e-9


def test_whole_share_floors(manager):
    # $150/trade at $80/share → floor(1.875) = 1
    qty = manager.compute_position_size(1000.0, 2, 80.0, fractionable=False)
    assert qty == 1.0


def test_whole_share_insufficient_returns_zero(manager):
    # $150/trade at $200/share → floor(0.75) = 0 → skip
    qty = manager.compute_position_size(1000.0, 2, 200.0, fractionable=False)
    assert qty == 0.0


def test_max_position_cap(manager):
    # 30% of $1000 / 1 signal = $300; cap is 25% of $1000 = $250
    # at $100/share fractionable → 2.5 shares (capped from 3.0)
    qty = manager.compute_position_size(1000.0, 1, 100.0, fractionable=True)
    assert abs(qty - 2.5) < 1e-9


def test_zero_price_returns_zero(manager):
    assert manager.compute_position_size(1000.0, 2, 0.0, fractionable=True) == 0.0


def test_zero_signals_returns_zero(manager):
    assert manager.compute_position_size(1000.0, 0, 100.0, fractionable=True) == 0.0


# ── cash-floor mode (min_cash_pct) ────────────────────────────────────────

@pytest.fixture
def cash_floor_manager(tmp_path):
    cfg = {
        "segments": [
            {"name": "Growth", "allocation_percent": 60, "strategy": "momentum",
             "description": "test"},
            {"name": "Stable", "allocation_percent": 40, "strategy": "mean_reversion",
             "description": "test"},
        ],
        "global_rules": {
            "account_type": "cash",
            "min_cash_pct": 0.20,
            "session_deploy_fraction": 1.0,
            "max_buy_fraction_of_deployable": 1.0,
            "min_trade_dollars": 1.0,
        },
    }
    import json
    cfg_path = tmp_path / "strategies_floor.json"
    cfg_path.write_text(json.dumps(cfg))
    return PortfolioManager(
        config_path=str(cfg_path), trade_log_path=str(tmp_path / "t.csv")
    )


def test_deployable_cash_respects_floor(cash_floor_manager):
    # $100k equity all cash → reserve 20k → deployable 80k
    assert abs(cash_floor_manager.deployable_cash(100_000, 100_000) - 80_000) < 1e-6
    # Already at floor: cash 20k, equity 100k → deployable 0
    assert cash_floor_manager.deployable_cash(20_000, 100_000) == 0.0


def test_cash_floor_equal_split_four_signals(cash_floor_manager):
    # deployable 80k / 4 = 20k each @ $100 → 200 shares
    qty = cash_floor_manager.compute_position_size(
        100_000, 4, 100.0, fractionable=True, portfolio_value=100_000
    )
    assert abs(qty - 200.0) < 1e-9


def test_can_trade_false_at_cash_floor(cash_floor_manager):
    assert cash_floor_manager.can_trade(20_000, 100_000) is False
    assert cash_floor_manager.can_trade(100_000, 100_000) is True


# ── process_signals ───────────────────────────────────────────────────────

def test_process_skips_on_insufficient_cash(manager, capsys):
    signals = [make_signal("AAPL", price=100.0)]
    manager.process_signals(signals, settled_cash=2.0)
    out = capsys.readouterr().out
    assert "Insufficient settled cash" in out


def test_process_skips_whole_share_too_expensive(manager, capsys):
    # settled=$100, deploy=30%=$30, 1 signal → $30/trade; AAPL at $50 → 0 shares
    signals = [make_signal("AAPL", price=50.0, reason="momentum signal")]
    # Patch conflict check to allow
    manager.trade_interface.should_add_position = MagicMock(
        return_value={"reason_to_skip": None}
    )
    mock_client = MagicMock()
    mock_client.is_fractionable.return_value = False
    manager.process_signals(signals, settled_cash=100.0, alpaca_client=mock_client)
    out = capsys.readouterr().out
    assert "insufficient for 1 whole share" in out


def test_process_fractionable_sets_quantity(manager):
    # $1000, 30% = $300, 1 signal, cap=25%=$250 → 250/100 = 2.5 shares
    signal = make_signal("AAPL", price=100.0, reason="momentum signal")
    manager.trade_interface.should_add_position = MagicMock(
        return_value={"reason_to_skip": None}
    )
    manager.trade_interface.log_new_trade = MagicMock(return_value="T001")
    mock_client = MagicMock()
    mock_client.is_fractionable.return_value = True
    manager.process_signals([signal], settled_cash=1000.0, alpaca_client=mock_client)
    assert abs(signal.quantity - 2.5) < 1e-9


def test_process_no_alpaca_client_assumes_fractionable(manager):
    # Without a client, fractionable defaults to True
    signal = make_signal("AAPL", price=100.0, reason="momentum signal")
    manager.trade_interface.should_add_position = MagicMock(
        return_value={"reason_to_skip": None}
    )
    manager.trade_interface.log_new_trade = MagicMock(return_value="T002")
    manager.process_signals([signal], settled_cash=1000.0, alpaca_client=None)
    assert signal.quantity > 0
