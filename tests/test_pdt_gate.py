"""Tests for PDT (Pattern Day Trader) compliance gate (T-TRADER-ENTRY-1, Part B).

Validates that pdt_gate_blocks_sell() correctly enforces SEC rules on accounts
under $25K equity with >= 3 day trades in the rolling 5-trading-day window.
"""

import pytest
from unittest.mock import patch, MagicMock
from live_executor import pdt_gate_blocks_sell


# ─────────────────────────── pdt_gate_blocks_sell Tests ──────────────────────

class TestPDTGateBlocksSell:
    """Tests for the pdt_gate_blocks_sell() hard gate."""

    def test_high_equity_never_blocks(self):
        """Equity >= $25K → never blocked regardless of daytrade_count."""
        account = {
            "equity": 50_000.0,
            "daytrade_count": 10,  # Way over limit, but equity is high
            "pattern_day_trader": True
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is False
        assert reason == ""

    def test_low_equity_few_trades_not_blocked(self):
        """Equity < $25K, daytrade_count < 3, not pattern_day_trader → not blocked."""
        account = {
            "equity": 20_000.0,
            "daytrade_count": 1,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is False
        assert reason == ""

    def test_low_equity_at_limit_not_blocked(self):
        """Equity < $25K, daytrade_count == 2 (below limit) → not blocked."""
        account = {
            "equity": 15_000.0,
            "daytrade_count": 2,  # Limit is 3, so still room
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is False
        assert reason == ""

    def test_low_equity_over_limit_blocked(self):
        """Equity < $25K, daytrade_count >= 3 → blocked with reason string."""
        account = {
            "equity": 10_000.0,
            "daytrade_count": 3,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is True
        assert "PDT limit" in reason
        assert "10" in reason  # equity value in reason (formatted with commas)
        assert "3" in reason  # daytrade_count in reason
        assert "25" in reason  # threshold in reason

    def test_low_equity_over_limit_blocked_reason_format(self):
        """Reason string includes equity, daytrade_count, and pattern_day_trader values."""
        account = {
            "equity": 12_345.67,
            "daytrade_count": 4,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is True
        assert "12,345.67" in reason  # equity formatted with commas
        assert "4" in reason  # daytrade_count
        assert "False" in reason  # pattern_day_trader value

    def test_pattern_day_trader_flag_alone_blocks(self):
        """pattern_day_trader=True alone (even daytrade_count < 3) → blocked."""
        account = {
            "equity": 20_000.0,
            "daytrade_count": 1,
            "pattern_day_trader": True
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is True
        assert "PDT limit" in reason

    def test_high_daytrade_count_low_equity_blocked(self):
        """daytrade_count >= 3 + equity < $25K → blocked regardless of pattern_day_trader."""
        account = {
            "equity": 5_000.0,
            "daytrade_count": 5,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is True
        assert "5" in reason

    def test_malformed_account_dict_no_equity_defaults_safely(self):
        """Missing 'equity' key defaults to 0.0; only blocked if daytrade_count >= 3."""
        account = {
            # No equity key — defaults to 0.0
            "daytrade_count": 1,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        # With equity=0 < 25K but daytrade_count=1 < 3, NOT blocked
        assert blocked is False
        assert reason == ""

        # But if daytrade_count >= 3, it WOULD be blocked:
        account_with_limit = {
            # No equity key — defaults to 0.0
            "daytrade_count": 3,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account_with_limit)
        assert blocked is True
        assert "PDT limit" in reason

    def test_malformed_account_dict_error_key_blocked(self):
        """Account dict with 'error' key → blocked (fail-safe)."""
        account = {"error": "API call failed"}
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is True
        assert "unavailable" in reason

    def test_malformed_account_not_dict_blocked(self):
        """Non-dict account (e.g., string, None) → blocked (fail-safe)."""
        blocked, reason = pdt_gate_blocks_sell("not a dict")
        assert blocked is True
        assert "unavailable" in reason

        blocked, reason = pdt_gate_blocks_sell(None)
        assert blocked is True
        assert "unavailable" in reason

    def test_account_dict_missing_daytrade_count_defaults_to_zero(self):
        """Missing 'daytrade_count' defaults to 0 → not blocked (if equity high enough)."""
        account = {
            "equity": 30_000.0,
            # No daytrade_count
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is False

    def test_account_dict_missing_pattern_day_trader_defaults_to_false(self):
        """Missing 'pattern_day_trader' defaults to False → not blocked (if other conditions OK)."""
        account = {
            "equity": 30_000.0,
            "daytrade_count": 0
            # No pattern_day_trader
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is False

    def test_equity_exactly_at_threshold_not_blocked(self):
        """Equity == $25K (at threshold) → not blocked (threshold is >=)."""
        account = {
            "equity": 25_000.0,
            "daytrade_count": 10,
            "pattern_day_trader": True
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is False

    def test_equity_just_below_threshold_with_limit_blocked(self):
        """Equity < $25K with daytrade_count >= 3 → blocked."""
        account = {
            "equity": 24_999.99,
            "daytrade_count": 3,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is True

    def test_equity_fallback_to_portfolio_value(self):
        """If 'equity' key is missing but 'portfolio_value' exists, use that."""
        account = {
            "portfolio_value": 30_000.0,  # Used as equity fallback
            "daytrade_count": 1,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        # Should succeed because portfolio_value >= threshold
        assert blocked is False

    def test_daytrade_count_zero_allows_first_trades(self):
        """daytrade_count=0 with low equity → not blocked (can still do trades)."""
        account = {
            "equity": 10_000.0,
            "daytrade_count": 0,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is False

    def test_daytrade_count_exactly_at_limit(self):
        """daytrade_count == 3 (exactly at limit) + equity < $25K → blocked."""
        account = {
            "equity": 20_000.0,
            "daytrade_count": 3,
            "pattern_day_trader": False
        }
        blocked, reason = pdt_gate_blocks_sell(account)
        assert blocked is True

    def test_reason_string_never_empty_when_blocked(self):
        """When blocked is True, reason should always be non-empty and descriptive."""
        blocked, reason = pdt_gate_blocks_sell({
            "equity": 5_000.0,
            "daytrade_count": 3,
            "pattern_day_trader": False
        })
        assert blocked is True
        assert len(reason) > 0
        assert "PDT" in reason

    def test_reason_string_empty_when_not_blocked(self):
        """When blocked is False, reason should be empty."""
        blocked, reason = pdt_gate_blocks_sell({
            "equity": 50_000.0,
            "daytrade_count": 10,
            "pattern_day_trader": True
        })
        assert blocked is False
        assert reason == ""


# ─────────────────── Integration with Alpaca account object ──────────────────

class TestPDTGateWithAlpacaAccountObject:
    """Tests for pdt_gate_blocks_sell() with real Alpaca account object attributes."""

    def test_with_mock_alpaca_account_high_equity(self):
        """Mock Alpaca account object with high equity → not blocked."""
        mock_account = MagicMock()
        mock_account.equity = 100_000.0
        mock_account.daytrade_count = 5
        mock_account.pattern_day_trader = False

        # Convert to dict (as get_account() does)
        account_dict = {
            "equity": float(mock_account.equity),
            "daytrade_count": int(mock_account.daytrade_count),
            "pattern_day_trader": bool(mock_account.pattern_day_trader)
        }

        blocked, reason = pdt_gate_blocks_sell(account_dict)
        assert blocked is False

    def test_with_mock_alpaca_account_low_equity_at_cap(self):
        """Mock Alpaca account object with low equity and daytrade_count=3 → blocked."""
        mock_account = MagicMock()
        mock_account.equity = 15_000.0
        mock_account.daytrade_count = 3
        mock_account.pattern_day_trader = False

        account_dict = {
            "equity": float(mock_account.equity),
            "daytrade_count": int(mock_account.daytrade_count),
            "pattern_day_trader": bool(mock_account.pattern_day_trader)
        }

        blocked, reason = pdt_gate_blocks_sell(account_dict)
        assert blocked is True
