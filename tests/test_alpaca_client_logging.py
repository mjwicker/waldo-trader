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


# ────────────────── get_account() PDT fields (T-TRADER-ENTRY-1, Part B) ──────

class TestAlpacaClientGetAccountPDTFields:
    """Tests for PDT-related fields returned by get_account() (equity, pattern_day_trader, daytrade_count)."""

    def test_get_account_returns_equity_field(self, temp_config, mock_trading_client):
        """get_account() returns 'equity' field from account object."""
        mock_account = MagicMock()
        mock_account.status = "ACTIVE"
        mock_account.cash = 50000.0
        mock_account.buying_power = 50000.0
        mock_account.portfolio_value = 100000.0
        mock_account.currency = "USD"
        mock_account.equity = 99000.0  # Real account equity
        mock_account.pattern_day_trader = False
        mock_account.daytrade_count = 1

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            assert "equity" in result
            assert result["equity"] == 99000.0

    def test_get_account_returns_pattern_day_trader_field(self, temp_config, mock_trading_client):
        """get_account() returns 'pattern_day_trader' field as boolean."""
        mock_account = MagicMock()
        mock_account.status = "ACTIVE"
        mock_account.cash = 50000.0
        mock_account.buying_power = 50000.0
        mock_account.portfolio_value = 100000.0
        mock_account.currency = "USD"
        mock_account.equity = 100000.0
        mock_account.pattern_day_trader = True  # Flagged
        mock_account.daytrade_count = 3

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            assert "pattern_day_trader" in result
            assert result["pattern_day_trader"] is True
            assert isinstance(result["pattern_day_trader"], bool)

    def test_get_account_returns_daytrade_count_field(self, temp_config, mock_trading_client):
        """get_account() returns 'daytrade_count' field as integer."""
        mock_account = MagicMock()
        mock_account.status = "ACTIVE"
        mock_account.cash = 50000.0
        mock_account.buying_power = 50000.0
        mock_account.portfolio_value = 100000.0
        mock_account.currency = "USD"
        mock_account.equity = 100000.0
        mock_account.pattern_day_trader = False
        mock_account.daytrade_count = 2  # In 5-trading-day window

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            assert "daytrade_count" in result
            assert result["daytrade_count"] == 2
            assert isinstance(result["daytrade_count"], int)

    def test_get_account_fallback_equity_to_portfolio_value(self, temp_config, mock_trading_client):
        """If account object lacks 'equity' attr, fall back to portfolio_value."""
        mock_account = MagicMock(spec=["status", "cash", "buying_power", "portfolio_value", "currency", "pattern_day_trader", "daytrade_count"])
        mock_account.status = "ACTIVE"
        mock_account.cash = 50000.0
        mock_account.buying_power = 50000.0
        mock_account.portfolio_value = 100000.0
        mock_account.currency = "USD"
        # Note: equity attribute is not in the spec, so getattr will use the default (portfolio_value)
        mock_account.pattern_day_trader = False
        mock_account.daytrade_count = 0

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            # Should fall back to portfolio_value (equity attribute doesn't exist)
            assert "equity" in result
            assert result["equity"] == 100000.0  # Falls back to portfolio_value

    def test_get_account_fallback_pattern_day_trader_to_false(self, temp_config, mock_trading_client):
        """If account object lacks 'pattern_day_trader' attr, default to False."""
        mock_account = MagicMock(spec=["status", "cash", "buying_power", "portfolio_value", "currency", "equity", "daytrade_count"])
        mock_account.status = "ACTIVE"
        mock_account.cash = 50000.0
        mock_account.buying_power = 50000.0
        mock_account.portfolio_value = 100000.0
        mock_account.currency = "USD"
        mock_account.equity = 100000.0
        # Note: pattern_day_trader attribute is not in the spec, so getattr will use the default (False)
        mock_account.daytrade_count = 0

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            assert "pattern_day_trader" in result
            assert result["pattern_day_trader"] is False  # Defaults to False

    def test_get_account_fallback_daytrade_count_to_zero(self, temp_config, mock_trading_client):
        """If account object lacks 'daytrade_count' attr, default to 0."""
        mock_account = MagicMock(spec=["status", "cash", "buying_power", "portfolio_value", "currency", "equity", "pattern_day_trader"])
        mock_account.status = "ACTIVE"
        mock_account.cash = 50000.0
        mock_account.buying_power = 50000.0
        mock_account.portfolio_value = 100000.0
        mock_account.currency = "USD"
        mock_account.equity = 100000.0
        mock_account.pattern_day_trader = False
        # Note: daytrade_count attribute is not in the spec, so getattr will use the default (0)

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            assert "daytrade_count" in result
            assert result["daytrade_count"] == 0  # Defaults to 0

    def test_get_account_all_pdt_fields_present_and_typed(self, temp_config, mock_trading_client):
        """get_account() result includes all three PDT fields with correct types."""
        mock_account = MagicMock()
        mock_account.status = "ACTIVE"
        mock_account.cash = 25000.0
        mock_account.buying_power = 25000.0
        mock_account.portfolio_value = 50000.0
        mock_account.currency = "USD"
        mock_account.equity = 50000.0
        mock_account.pattern_day_trader = False
        mock_account.daytrade_count = 1

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            # Verify all three PDT-related fields are present
            assert "equity" in result
            assert "pattern_day_trader" in result
            assert "daytrade_count" in result

            # Verify types
            assert isinstance(result["equity"], float)
            assert isinstance(result["pattern_day_trader"], bool)
            assert isinstance(result["daytrade_count"], int)

    def test_get_account_pdt_fields_survive_error_handling(self, temp_config, mock_trading_client):
        """Even when API error occurs, get_account() returns error dict (PDT fields not relevant)."""
        mock_trading_client.get_account.side_effect = Exception("API Error")

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            with patch("alpaca_client.logger"):
                with patch("alpaca_client.emit_event"):
                    client = AlpacaPaperClient(config_path=temp_config)
                    result = client.get_account()

                    # On error, should return error dict
                    assert isinstance(result, dict)
                    assert "error" in result

    def test_get_account_pdt_fields_with_zero_equity(self, temp_config, mock_trading_client):
        """Low equity scenarios (e.g., $5K) should return correct values for PDT gate."""
        mock_account = MagicMock()
        mock_account.status = "ACTIVE"
        mock_account.cash = 5000.0
        mock_account.buying_power = 5000.0
        mock_account.portfolio_value = 10000.0
        mock_account.currency = "USD"
        mock_account.equity = 10000.0  # Low equity
        mock_account.pattern_day_trader = False
        mock_account.daytrade_count = 3  # At PDT limit

        mock_trading_client.get_account.return_value = mock_account

        with patch("alpaca_client.TradingClient", return_value=mock_trading_client):
            client = AlpacaPaperClient(config_path=temp_config)
            result = client.get_account()

            # PDT gate will use these values
            assert result["equity"] == 10000.0  # Below $25K threshold
            assert result["daytrade_count"] == 3  # At limit
            assert result["pattern_day_trader"] is False  # Not flagged (yet)
