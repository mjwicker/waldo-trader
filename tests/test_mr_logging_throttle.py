"""Test that 4h timeframe data insufficiency logs at DEBUG level, not WARNING.

Bug: _multi_timeframe_buy_condition() used logger.warning() for insufficient
4h resampled data, producing 9,000+ warning lines per orchestrator run
(50+ symbols x 12+ variants x repeated calls).
Fix: change to logger.debug() so the message is still available for
diagnostics but doesn't flood the orchestrator log.
"""

from __future__ import annotations

import logging

import pytest
from strategies.mean_reversion import MeanReversionStrategy


def test_4h_insufficient_data_logs_at_debug_not_warning(caplog):
    """When 4h resampled data has < bb_length bars, the skip message
    must be at DEBUG level, not WARNING — otherwise a full orchestrator
    run with 50+ symbols and 12+ variants produces 9,000+ warning lines."""
    strat = MeanReversionStrategy({
        "multi_timeframe": True,
        "timeframes": ["4h", "daily"],
        "bb_length": 20,
        "rsi_period": 14,
        "rsi_oversold": 30,
    })

    # Intentionally short price series: after 4h resampling (every 4th bar
    # starting from index 3) we only get 7 bars (well under bb_length=20).
    short_prices = [float(i) for i in range(30)]  # 30 daily bars → ~7 4h bars

    with caplog.at_level(logging.DEBUG, logger="waldotrader.mean_reversion"):
        result = strat._multi_timeframe_buy_condition(short_prices)

    # The method should not crash, and with insufficient 4h data it should
    # fall back to the daily timeframe only.
    assert isinstance(result, bool)

    # Collect all log records from the mean_reversion logger
    mr_records = [
        r for r in caplog.records
        if r.name == "waldotrader.mean_reversion"
    ]

    # There should be NO WARNING-level messages about insufficient timeframe data
    warnings = [
        r for r in mr_records
        if r.levelno >= logging.WARNING
        and "insufficient data for timeframe" in r.message
    ]
    assert len(warnings) == 0, (
        f"Expected 0 WARNING messages about insufficient timeframe data, "
        f"got {len(warnings)}: {[w.message for w in warnings]}"
    )

    # The message should appear at DEBUG level (or not at all if daily suffices)
    # At minimum, we assert that if it's logged, it's at DEBUG level
    debug_msgs = [
        r for r in mr_records
        if r.levelno == logging.DEBUG
        and "insufficient data for timeframe" in r.message
    ]
    # If the 4h timeframe was attempted and was insufficient, we expect
    # a DEBUG-level message for it
    assert len(debug_msgs) >= 1, (
        f"Expected at least 1 DEBUG message about insufficient 4h data"
    )
