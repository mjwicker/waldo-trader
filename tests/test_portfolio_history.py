"""Test for AlpacaPaperClient.get_portfolio_history (silently-dead equity history fix).

Validates that get_portfolio_history correctly transforms alpaca-py's
PortfolioHistory response (timestamp + equity arrays) into the list-of-dicts
shape the fetch_live_equity caller expects: [{"date": str, "value": float}].
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from alpaca_client import AlpacaPaperClient


@pytest.fixture
def temp_config(tmp_path: Path):
    """Create a temporary Alpaca config for testing."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_file = config_dir / "alpaca.json"
    config_file.write_text(json.dumps({
        "paper": {"api_key": "test_key", "api_secret": "test_secret"}
    }))
    return str(config_file)


@pytest.fixture
def mock_client_with_history(temp_config):
    """Return an AlpacaPaperClient whose TradingClient.get_portfolio_history is mocked."""
    mock_tc = MagicMock()
    with patch("alpaca_client.TradingClient", return_value=mock_tc):
        client = AlpacaPaperClient(config_path=temp_config)
    return client, mock_tc


class TestGetPortfolioHistory:
    """Tests for get_portfolio_history method."""

    def test_returns_transformed_equity_series(self, mock_client_with_history):
        """Happy path: valid response → list of {"date", "value"} dicts."""
        client, mock_tc = mock_client_with_history

        mock_history = MagicMock()
        mock_history.timestamp = [1625097600, 1625184000, 1625270400]
        mock_history.equity = [100000.0, 101000.5, 99500.25]
        mock_history.timeframe = "1D"
        mock_tc.get_portfolio_history.return_value = mock_history

        result = client.get_portfolio_history(period="all", timeframe="1D")

        assert len(result) == 3
        assert result[0] == {"date": "2021-07-01", "value": 100000.0}
        assert result[1] == {"date": "2021-07-02", "value": 101000.5}
        assert result[2] == {"date": "2021-07-03", "value": 99500.25}

    def test_drops_null_equity_bars(self, mock_client_with_history):
        """Null equity bars (pre-funding) are filtered out."""
        client, mock_tc = mock_client_with_history

        mock_history = MagicMock()
        mock_history.timestamp = [1625097600, 1625184000, 1625270400]
        mock_history.equity = [None, 101000.5, None]
        mock_history.timeframe = "1D"
        mock_tc.get_portfolio_history.return_value = mock_history

        result = client.get_portfolio_history()

        assert len(result) == 1
        assert result[0] == {"date": "2021-07-02", "value": 101000.5}

    def test_returns_empty_list_when_disconnected(self, temp_config):
        """Not connected → return [] (no crash)."""
        mock_tc = MagicMock()
        mock_tc.get_portfolio_history = None  # should never be called
        with patch("alpaca_client.TradingClient", return_value=mock_tc):
            client = AlpacaPaperClient(config_path=temp_config)
            client.client = None  # simulate disconnection

        result = client.get_portfolio_history()

        assert result == []

    def test_logs_and_returns_empty_on_api_error(self, mock_client_with_history):
        """API error → log with exc_info=True, return [] (fail-safe)."""
        client, mock_tc = mock_client_with_history

        mock_tc.get_portfolio_history.side_effect = Exception("API rate limit")

        with patch("alpaca_client.logger") as mock_logger:
            result = client.get_portfolio_history()

        # Verify safe default return
        assert result == []

        # Verify logger.error was called with exc_info=True
        error_call = [
            c for c in mock_logger.error.call_args_list
            if "get_portfolio_history" in str(c)
        ]
        assert len(error_call) > 0
        assert error_call[0][1].get("exc_info") is True

    def test_period_and_timeframe_forwarded_to_sdk(self, mock_client_with_history):
        """period and timeframe kwargs are passed through to GetPortfolioHistoryRequest."""
        client, mock_tc = mock_client_with_history

        mock_history = MagicMock()
        mock_history.timestamp = [1625097600]
        mock_history.equity = [100000.0]
        mock_history.timeframe = "1D"
        mock_tc.get_portfolio_history.return_value = mock_history

        client.get_portfolio_history(period="3M", timeframe="1H")

        # Verify the SDK was called with a GetPortfolioHistoryRequest
        call_args = mock_tc.get_portfolio_history.call_args
        from alpaca.trading.requests import GetPortfolioHistoryRequest
        req = call_args[0][0]
        assert isinstance(req, GetPortfolioHistoryRequest)
        assert req.period == "3M"
        assert req.timeframe == "1H"

    def test_integration_with_fetch_live_equity_shape(self, mock_client_with_history):
        """The returned shape matches what fetch_live_equity().fetch_and_save() expects."""
        client, mock_tc = mock_client_with_history

        mock_history = MagicMock()
        mock_history.timestamp = [1625097600, 1625184000]
        mock_history.equity = [100000.0, 101000.0]
        mock_history.timeframe = "1D"
        mock_tc.get_portfolio_history.return_value = mock_history

        # Simulate the exact call that fetch_live_equity.py makes
        series = client.get_portfolio_history(period="all", timeframe="1D")

        # Verify caller can access p["value"] and p["date"] as fetch_live_equity does
        assert series
        for p in series:
            assert isinstance(p["value"], (int, float))
            assert isinstance(p["date"], str)
            assert p["value"] > 0  # no null-equity bars should be present
