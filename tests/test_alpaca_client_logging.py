"""Tests for alpaca_client.py API error logging (T-LOG-4).

Validates that WaldoTraderLogger is wired to all 8 Alpaca API methods,
and that credential errors, rate limits, and API outages are logged with
full tracebacks rather than silently returning None/empty.

Tests cover:
  - All 8 API methods (get_account, get_positions, get_settled_cash,
    submit_order, is_market_open, try_get_positions, is_fractionable, _connect)
  - Confirm logger.error(msg, exc_info=True) is called on APIError
  - Confirm methods return safe defaults after logging
  - Confirm WaldoTraderLogger.error(exc_info=True) passes exc_info to stdlib
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch, MagicMock, Mock
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide

from alpaca_client import AlpacaPaperClient
from logging_utils import WaldoTraderLogger


@pytest.fixture
def temp_config(tmp_path: Path):
    """Create a temporary Alpaca config for testing."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_file = config_dir / "alpaca.json"
    config_data = {
        "paper": {
            "api_key": "test_key",
            "api_secret": "test_secret"
        }
    }
    config_file.write_text(json.dumps(config_data))
    return str(config_file)


@pytest.fixture
def mock_trading_client():
    """Create a mock TradingClient for patching."""
    return MagicMock()


class TestAlpacaClientConnectionLogging:
    """Tests for _connect() method logging."""

    def test_connect_failure_logs_error_with_exc_info(self, temp_config):
        """When TradingClient() raises an exception, _connect logs with exc_info=True."""
        with patch("alpaca_client.TradingClient") as mock_client_class:
            with patch("alpaca_client.logger") as mock_logger:
                mock_client_class.side_effect = ValueError("Connection failed")

                client = AlpacaPaperClient(config_path=temp_config)

                # Verify logger.error was called with exc_info=True
                mock_logger.error.assert_called_once()
                call_args = mock_logger.error.call_args
                assert "Alpaca API call failed: _connect" in call_args[0][0]
                assert call_args[1].get("exc_info") is True


class TestAlpacaClientGetAccountLogging:
    """Tests for get_account() method logging."""

    def test_get_account_api_error_logs_and_returns_error_dict(self, temp_config, mock_trading_client):
        """When get_account() raises an exception, log it with exc_info=True and return {"error": ...}."""
        mock_trading_client.get_account.side_effect = Exception("API rate limit")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                with patch("alpaca_client.emit_event") as mock_emit:
                    client = AlpacaPaperClient(config_path=temp_config)
                    result = client.get_account()

                    # Verify logger.error was called with exc_info=True
                    mock_logger.error.assert_called()
                    error_call = [c for c in mock_logger.error.call_args_list
                                 if "get_account" in str(c)]
                    assert len(error_call) > 0
                    assert error_call[0][1].get("exc_info") is True

                    # Structured ops event must fire (no silent return-only)
                    assert mock_emit.called
                    codes = [c.args[0] for c in mock_emit.call_args_list if c.args]
                    assert any(c in ("BROKER_API_ERROR", "BROKER_TIMEOUT", "BROKER_AUTH_FAIL")
                               for c in codes)

                    # Verify safe default return
                    assert isinstance(result, dict)
                    assert "error" in result

    def test_get_account_success_no_error_log(self, temp_config, mock_trading_client):
        """When get_account() succeeds, no error log is produced."""
        mock_account = MagicMock()
        mock_account.status = "ACTIVE"
        mock_account.cash = 50000.0
        mock_account.buying_power = 50000.0
        mock_account.portfolio_value = 100000.0
        mock_account.currency = "USD"
        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                client = AlpacaPaperClient(config_path=temp_config)
                result = client.get_account()

                # Verify no error was logged
                error_calls = [c for c in mock_logger.error.call_args_list
                              if "get_account" in str(c)]
                assert len(error_calls) == 0

                # Verify successful result
                assert result["status"] == "ACTIVE"
                assert result["cash"] == 50000.0


class TestAlpacaClientGetPositionsLogging:
    """Tests for get_positions() method logging."""

    def test_get_positions_api_error_logs_and_returns_empty_list(self, temp_config, mock_trading_client):
        """When get_all_positions() raises an exception, log it and return []."""
        mock_trading_client.get_all_positions.side_effect = Exception("Connection timeout")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                client = AlpacaPaperClient(config_path=temp_config)
                result = client.get_positions()

                # Verify logger.error was called with exc_info=True
                error_call = [c for c in mock_logger.error.call_args_list
                             if "get_positions" in str(c)]
                assert len(error_call) > 0
                assert error_call[0][1].get("exc_info") is True

                # Verify safe default return
                assert result == []


class TestAlpacaClientGetSettledCashLogging:
    """Tests for get_settled_cash() method logging."""

    def test_get_settled_cash_api_error_logs_and_returns_zero(self, temp_config, mock_trading_client):
        """When get_account() raises an exception in get_settled_cash, log and return 0.0."""
        mock_trading_client.get_account.side_effect = Exception("Credential error")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                client = AlpacaPaperClient(config_path=temp_config)
                result = client.get_settled_cash()

                # Verify logger.error was called with exc_info=True
                error_call = [c for c in mock_logger.error.call_args_list
                             if "get_settled_cash" in str(c)]
                assert len(error_call) > 0
                assert error_call[0][1].get("exc_info") is True

                # Verify safe default return
                assert result == 0.0


class TestAlpacaClientSubmitOrderLogging:
    """Tests for submit_order() method logging."""

    def test_submit_order_api_error_logs_and_returns_error_dict(self, temp_config, mock_trading_client):
        """When submit_order() raises an exception, log it and return {"error": ...}."""
        mock_trading_client.submit_order.side_effect = Exception("Order rejected")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                client = AlpacaPaperClient(config_path=temp_config)
                result = client.submit_order("AAPL", 10.0, "buy")

                # Verify logger.error was called with exc_info=True
                error_call = [c for c in mock_logger.error.call_args_list
                             if "submit_order" in str(c)]
                assert len(error_call) > 0
                assert error_call[0][1].get("exc_info") is True

                # Verify safe default return
                assert isinstance(result, dict)
                assert "error" in result


class TestAlpacaClientIsMarketOpenLogging:
    """Tests for is_market_open() method logging."""

    def test_is_market_open_api_error_logs_and_returns_false(self, temp_config, mock_trading_client):
        """When get_clock() raises an exception, log it and return False (fail-safe)."""
        mock_trading_client.get_clock.side_effect = Exception("Clock API unavailable")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                client = AlpacaPaperClient(config_path=temp_config)
                result = client.is_market_open()

                # Verify logger.error was called with exc_info=True
                error_call = [c for c in mock_logger.error.call_args_list
                             if "is_market_open" in str(c)]
                assert len(error_call) > 0
                assert error_call[0][1].get("exc_info") is True

                # Verify safe default return (False = fail-safe, no trading on unknown state)
                assert result is False


class TestAlpacaClientTryGetPositionsLogging:
    """Tests for try_get_positions() method logging."""

    def test_try_get_positions_api_error_logs_and_returns_failure_tuple(self, temp_config, mock_trading_client):
        """When get_all_positions() raises an exception, log it and return (False, [])."""
        mock_trading_client.get_all_positions.side_effect = Exception("Service unavailable")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                client = AlpacaPaperClient(config_path=temp_config)
                ok, positions = client.try_get_positions()

                # Verify logger.error was called with exc_info=True
                error_call = [c for c in mock_logger.error.call_args_list
                             if "try_get_positions" in str(c)]
                assert len(error_call) > 0
                assert error_call[0][1].get("exc_info") is True

                # Verify safe default return (ok=False distinguishes from genuinely flat account)
                assert ok is False
                assert positions == []


class TestAlpacaClientIsFractionableLogging:
    """Tests for is_fractionable() method logging."""

    def test_is_fractionable_api_error_logs_and_returns_false(self, temp_config, mock_trading_client):
        """When get_asset() raises an exception, log it and return False."""
        mock_trading_client.get_asset.side_effect = Exception("Asset not found")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger") as mock_logger:
                client = AlpacaPaperClient(config_path=temp_config)
                result = client.is_fractionable("AAPL")

                # Verify logger.error was called with exc_info=True
                error_call = [c for c in mock_logger.error.call_args_list
                             if "is_fractionable" in str(c)]
                assert len(error_call) > 0
                assert error_call[0][1].get("exc_info") is True

                # Verify safe default return
                assert result is False


class TestWaldoTraderLoggerExcInfo:
    """Tests for WaldoTraderLogger.error(exc_info=True) behavior."""

    def test_error_with_exc_info_true_passes_through_to_stdlib(self):
        """Verify that logger.error(msg, exc_info=True) passes exc_info to stdlib logger."""
        logger = WaldoTraderLogger("test")

        with patch.object(logger._logger, "error") as mock_stdlib_error:
            logger.error("Test message", exc_info=True)

            # Verify stdlib logger.error was called with exc_info=True
            mock_stdlib_error.assert_called_once()
            call_args = mock_stdlib_error.call_args
            assert call_args[1].get("exc_info") is True

    def test_error_with_exc_info_false_is_backward_compatible(self):
        """Verify backward compatibility: exc_info defaults to False."""
        logger = WaldoTraderLogger("test")

        with patch.object(logger._logger, "error") as mock_stdlib_error:
            logger.error("Test message")

            # Verify default is exc_info=False
            mock_stdlib_error.assert_called_once()
            call_args = mock_stdlib_error.call_args
            assert call_args[1].get("exc_info") is False

    def test_error_captures_exception_context(self):
        """Verify that exc_info=True captures the current exception context."""
        logger = WaldoTraderLogger("test")

        try:
            raise ValueError("Test exception")
        except ValueError:
            with patch.object(logger._logger, "error") as mock_stdlib_error:
                logger.error("Error occurred", exc_info=True)

                # Verify stdlib logger.error was called with exc_info=True
                mock_stdlib_error.assert_called_once()
                call_args = mock_stdlib_error.call_args
                assert call_args[1].get("exc_info") is True
