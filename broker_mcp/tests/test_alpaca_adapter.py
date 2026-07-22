"""
Tests for AlpacaAdapter (Phase 1 + Phase 2 ABC surface).

Uses mocks so they don't require real API keys.
Run: uv run pytest broker_mcp/tests/ -q
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from broker_mcp.adapters.alpaca import AlpacaAdapter
from broker_mcp.adapters.base import BrokerAdapter
from broker_mcp.models import (
    AccountInfo,
    MarketBar,
    OrderResult,
    PortfolioHistoryPoint,
)


def _bare_adapter(
    client: MagicMock | None = None,
    data_client: MagicMock | None = None,
) -> AlpacaAdapter:
    """Build an AlpacaAdapter without calling __init__ / network."""
    adapter = AlpacaAdapter.__new__(AlpacaAdapter)
    adapter.client = client
    adapter.data_client = data_client
    adapter.config = {}
    adapter.connection = None
    return adapter


def test_adapter_inherits_from_base():
    """Ensure we satisfy the BrokerAdapter contract (Phase 2 foundation)."""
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

    adapter = _bare_adapter(client=mock_client)

    result = adapter.get_account_info()
    assert isinstance(result, AccountInfo)
    data = result.to_dict()
    assert data["status"] == "ACTIVE"
    assert data["cash"] == 100000.0
    assert "last_updated" in data


@patch("broker_mcp.adapters.alpaca.TradingClient")
def test_get_positions_empty_on_not_connected(mock_trading_client):
    adapter = _bare_adapter(client=None)

    result = adapter.get_positions()
    assert result == []


@patch("broker_mcp.adapters.alpaca.TradingClient")
def test_is_market_open(mock_trading_client):
    mock_clock = MagicMock()
    mock_clock.is_open = True

    mock_client = MagicMock()
    mock_client.get_clock.return_value = mock_clock
    mock_trading_client.return_value = mock_client

    adapter = _bare_adapter(client=mock_client)

    assert adapter.is_market_open() is True


# ---------------------------------------------------------------------------
# submit_market_order
# ---------------------------------------------------------------------------


def test_submit_market_order_success():
    mock_order = MagicMock()
    mock_order.id = "ord-abc-123"
    mock_order.symbol = "AAPL"
    mock_order.qty = "2.5"
    mock_order.side = "buy"
    mock_order.status = "accepted"
    mock_order.submitted_at = "2026-07-22T14:30:00Z"

    mock_client = MagicMock()
    mock_client.submit_order.return_value = mock_order

    adapter = _bare_adapter(client=mock_client)
    result = adapter.submit_market_order("AAPL", 2.5, "buy", time_in_force="day")

    assert isinstance(result, OrderResult)
    data = result.to_dict()
    assert data["order_id"] == "ord-abc-123"
    assert data["symbol"] == "AAPL"
    assert data["qty"] == "2.5"
    assert data["side"] == "buy"
    assert data["status"] == "accepted"
    assert data["submitted_at"] == "2026-07-22T14:30:00Z"
    mock_client.submit_order.assert_called_once()


def test_submit_market_order_not_connected_raises():
    adapter = _bare_adapter(client=None)
    with pytest.raises(RuntimeError, match="Not connected"):
        adapter.submit_market_order("AAPL", 1.0, "buy")


def test_submit_market_order_api_failure_raises():
    mock_client = MagicMock()
    mock_client.submit_order.side_effect = Exception("insufficient buying power")

    adapter = _bare_adapter(client=mock_client)
    with pytest.raises(RuntimeError, match="Order submission failed"):
        adapter.submit_market_order("TSLA", 10.0, "buy")


# ---------------------------------------------------------------------------
# get_portfolio_history → PortfolioHistoryPoint
# ---------------------------------------------------------------------------


def test_get_portfolio_history_returns_points():
    # Two UTC midnights: 2026-01-01 and 2026-01-02
    ts1 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
    ts2 = int(datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp())

    mock_history = MagicMock()
    mock_history.timestamp = [ts1, ts2]
    mock_history.equity = [100000.0, 101250.5]

    mock_client = MagicMock()
    mock_client.get_portfolio_history.return_value = mock_history

    adapter = _bare_adapter(client=mock_client)
    result = adapter.get_portfolio_history("1M", "1D")

    assert len(result) == 2
    assert all(isinstance(p, PortfolioHistoryPoint) for p in result)
    assert result[0].date == "2026-01-01"
    assert result[0].value == 100000.0
    assert result[1].date == "2026-01-02"
    assert result[1].value == 101250.5
    assert result[0].to_dict() == {"date": "2026-01-01", "value": 100000.0}


def test_get_portfolio_history_skips_none_equity():
    ts1 = int(datetime(2026, 3, 1, tzinfo=timezone.utc).timestamp())
    ts2 = int(datetime(2026, 3, 2, tzinfo=timezone.utc).timestamp())

    mock_history = MagicMock()
    mock_history.timestamp = [ts1, ts2]
    mock_history.equity = [None, 99999.0]

    mock_client = MagicMock()
    mock_client.get_portfolio_history.return_value = mock_history

    adapter = _bare_adapter(client=mock_client)
    result = adapter.get_portfolio_history()
    assert len(result) == 1
    assert result[0].value == 99999.0


def test_get_portfolio_history_empty_when_disconnected():
    adapter = _bare_adapter(client=None)
    assert adapter.get_portfolio_history() == []


# ---------------------------------------------------------------------------
# get_market_bars with mocked BarSet
# ---------------------------------------------------------------------------


def test_get_market_bars_from_barset_data_attr():
    """BarSet-like response with .data[symbol] list of bar objects."""
    bar1 = MagicMock()
    bar1.timestamp = datetime(2026, 7, 20, tzinfo=timezone.utc)
    bar1.open = 190.0
    bar1.high = 192.5
    bar1.low = 189.0
    bar1.close = 191.25
    bar1.volume = 1_000_000

    bar2 = MagicMock()
    bar2.timestamp = datetime(2026, 7, 21, tzinfo=timezone.utc)
    bar2.open = 191.25
    bar2.high = 193.0
    bar2.low = 190.5
    bar2.close = 192.0
    bar2.volume = 900_000

    mock_barset = MagicMock()
    mock_barset.data = {"AAPL": [bar1, bar2]}

    mock_data = MagicMock()
    mock_data.get_stock_bars.return_value = mock_barset

    adapter = _bare_adapter(client=MagicMock(), data_client=mock_data)
    result = adapter.get_market_bars("AAPL", timeframe="1D", limit=10)

    assert len(result) == 2
    assert all(isinstance(b, MarketBar) for b in result)
    assert result[0].symbol == "AAPL"
    assert result[0].date == "2026-07-20"
    assert result[0].open == 190.0
    assert result[0].high == 192.5
    assert result[0].low == 189.0
    assert result[0].close == 191.25
    assert result[0].volume == 1_000_000
    assert result[1].date == "2026-07-21"
    assert result[1].close == 192.0
    mock_data.get_stock_bars.assert_called_once()


def test_get_market_bars_from_mapping_get():
    """Response that supports .get(symbol) like a dict-like BarSet."""
    bar = MagicMock()
    bar.timestamp = datetime(2026, 6, 1, tzinfo=timezone.utc)
    bar.open = 10.0
    bar.high = 11.0
    bar.low = 9.5
    bar.close = 10.5
    bar.volume = 500

    mock_barset = MagicMock(spec=["get"])
    mock_barset.get = MagicMock(return_value=[bar])
    # Ensure .data path is not taken
    del mock_barset.data  # type: ignore[attr-defined]

    mock_data = MagicMock()
    mock_data.get_stock_bars.return_value = mock_barset

    adapter = _bare_adapter(data_client=mock_data)
    result = adapter.get_market_bars("MSFT", "1D", 5)

    assert len(result) == 1
    assert result[0].symbol == "MSFT"
    assert result[0].close == 10.5
    assert result[0].to_dict()["volume"] == 500


def test_get_market_bars_empty_without_data_client():
    adapter = _bare_adapter(client=MagicMock(), data_client=None)
    assert adapter.get_market_bars("AAPL") == []


def test_get_market_bars_api_failure_returns_empty():
    mock_data = MagicMock()
    mock_data.get_stock_bars.side_effect = Exception("rate limited")

    adapter = _bare_adapter(data_client=mock_data)
    assert adapter.get_market_bars("AAPL") == []
