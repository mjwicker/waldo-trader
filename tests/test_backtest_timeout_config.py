"""Test that BACKTEST_TIMEOUT_SECONDS is sufficient for multi-timeframe variants.

Bug: v2_multi_timeframe family runs backtester serially per timeframe, and
the accumulated runtime over 2-3 timeframes exceeds 180s. The variant
crashes with "Backtest exceeded 180s timeout" in 5/5 recent runs.

Fix: increase BACKTEST_TIMEOUT_SECONDS from 180 to 300 to give multi-timeframe
variants enough headroom.
"""

from __future__ import annotations

from research_loop import BACKTEST_TIMEOUT_SECONDS


def test_backtest_timeout_is_300_seconds():
    """BACKTEST_TIMEOUT_SECONDS must be at least 300 seconds (5 minutes)
    so multi-timeframe variants that run backtests serially per timeframe
    don't time out."""
    assert BACKTEST_TIMEOUT_SECONDS == 300, (
        f"BACKTEST_TIMEOUT_SECONDS is {BACKTEST_TIMEOUT_SECONDS}, "
        f"expected 300 to accommodate multi-timeframe backtests"
    )


def test_backtest_timeout_is_at_least_300():
    """Redundant guard: ensure the constant is not accidentally lowered
    below 300 in the future."""
    assert BACKTEST_TIMEOUT_SECONDS >= 300, (
        f"BACKTEST_TIMEOUT_SECONDS is {BACKTEST_TIMEOUT_SECONDS}, "
        f"must be >= 300"
    )
