"""
Basic tests for AlpacaAdapter (Phase 1 + prep for Phase 2).

These use mocks so they don't require real API keys.
Run with: python -m pytest broker_mcp/tests/ -q  (after installing pytest if needed)
"""

from unittest.mock import patch, MagicMock
import pytest

# Run with python -m pytest or from project root: PYTHONPATH=. python -m broker_mcp.tests.test_alpaca_adapter
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from broker_mcp.adapters.alpaca import AlpacaAdapter


def test_adapter_inherits_from_base():
    """Ensure we satisfy the BrokerAdapter contract (Phase 2 foundation)."""
    from broker_mcp.adapters.base import BrokerAdapter
    assert issubclass(AlpacaAdapter, BrokerAdapter)


@patch("broker_mcp.adapters.alpaca.TradingClient")
def test_get_account_info_success(mock_trading_client):
    mock_account = MagicMock()
    mock_account.status = "ACTIVE"
    mock_account.cash = "100000.0"
    mock_account.buying_power = "100000.0"
    mock_account.portfolio_value = "100000.0"
    mock_account.currency = "USD"
    mock_account.non_marginable_buying_power = "100000.0"

    mock_client = MagicMock()
    mock_client.get_account.return_value = mock_account
    mock_trading_client.return_value = mock_client

    # Force connection
    adapter = AlpacaAdapter.__new__(AlpacaAdapter)
    adapter.client = mock_client
    adapter.config = {}

    result = adapter.get_account_info()
    assert result["status"] == "ACTIVE"
    assert result["cash"] == 100000.0
    assert "last_updated" in result


@patch("broker_mcp.adapters.alpaca.TradingClient")
def test_get_positions_empty_on_not_connected(mock_trading_client):
    adapter = AlpacaAdapter.__new__(AlpacaAdapter)
    adapter.client = None
    adapter.config = {}

    result = adapter.get_positions()
    assert result == []


@patch("broker_mcp.adapters.alpaca.TradingClient")
def test_is_market_open(mock_trading_client):
    mock_clock = MagicMock()
    mock_clock.is_open = True

    mock_client = MagicMock()
    mock_client.get_clock.return_value = mock_clock
    mock_trading_client.return_value = mock_client

    adapter = AlpacaAdapter.__new__(AlpacaAdapter)
    adapter.client = mock_client
    adapter.config = {}

    assert adapter.is_market_open() is True
