#!/usr/bin/env python3
"""
Trading calendar utility for consistent holiday and weekend handling.

Provides utilities for checking trading days, filtering dates, and computing
trading-day-aware deltas. Uses pandas.tseries.holiday.USFederalHolidayCalendar
for accurate US market holiday definitions.

This module is essential for:
- Backtest iteration: skipping weekends/holidays when iterating timestamps
- Cooldown calculations: counting only trading days for exit_cooldown_days
- Live trading guards: detecting non-trading periods accurately
"""

from datetime import datetime, timedelta, date
from typing import List, Set
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from logging_utils import WaldoTraderLogger

logger = WaldoTraderLogger("trading_calendar")


class TradingCalendar:
    """
    Pandas-backed US trading calendar for consistent holiday and weekend handling.

    Caches holidays for the current year to avoid re-computation on repeated calls.
    Provides is_trading_day, filter_trading_days, and trading-day-aware delta helpers.
    """

    def __init__(self):
        """Initialize the calendar with US federal holidays."""
        self._calendar = USFederalHolidayCalendar()
        self._holiday_cache: dict[int, Set[date]] = {}  # year -> set of holiday dates
        self._last_cache_year: int | None = None

    def _ensure_holidays_loaded(self, year: int) -> None:
        """Load holidays for the given year if not already cached."""
        if year not in self._holiday_cache:
            start = pd.Timestamp(f"{year}-01-01")
            end = pd.Timestamp(f"{year}-12-31")
            holidays_df = self._calendar.holidays(start=start, end=end)
            # Convert Timestamp series to set of date objects for fast O(1) lookup
            self._holiday_cache[year] = set(
                pd.Timestamp(h).date() for h in holidays_df
            )
            logger.debug(
                f"Loaded {len(self._holiday_cache[year])} US federal holidays for {year}"
            )

    def is_trading_day(self, dt: datetime | date) -> bool:
        """
        Check if a datetime/date falls on a US trading day.

        Returns False for weekends (Saturday/Sunday) and US federal holidays.

        Args:
            dt: datetime or date object to check

        Returns:
            True if the date is a trading day, False otherwise
        """
        if isinstance(dt, datetime):
            dt = dt.date()

        # Weekends: Saturday (5) and Sunday (6)
        if dt.weekday() >= 5:
            return False

        # Check if date is a US federal holiday
        year = dt.year
        self._ensure_holidays_loaded(year)
        return dt not in self._holiday_cache[year]

    def filter_trading_days(self, dates: List[datetime | date]) -> List[datetime | date]:
        """
        Filter a list of dates to include only trading days.

        Preserves the type and order of input dates.

        Args:
            dates: List of datetime or date objects

        Returns:
            Filtered list containing only trading days
        """
        return [d for d in dates if self.is_trading_day(d)]

    def next_trading_day(self, dt: datetime | date) -> datetime | date:
        """
        Get the next trading day after the given date.

        Args:
            dt: Starting date (will be incremented before checking)

        Returns:
            datetime or date object (preserves input type)
        """
        is_datetime = isinstance(dt, datetime)
        if is_datetime:
            current = dt.date()
        else:
            current = dt

        current += timedelta(days=1)
        while not self.is_trading_day(current):
            current += timedelta(days=1)

        if is_datetime:
            return datetime.combine(current, (dt.time() if is_datetime else None) or datetime.min.time())
        return current

    def trading_days_since(self, start: datetime | date, end: datetime | date) -> int:
        """
        Count the number of trading days between two dates (inclusive of start, exclusive of end).

        Args:
            start: Start date (inclusive)
            end: End date (exclusive)

        Returns:
            Number of trading days in the range
        """
        if isinstance(start, datetime):
            start = start.date()
        if isinstance(end, datetime):
            end = end.date()

        count = 0
        current = start
        while current < end:
            if self.is_trading_day(current):
                count += 1
            current += timedelta(days=1)

        return count

    def add_trading_days(self, dt: datetime | date, num_days: int) -> datetime | date:
        """
        Add a number of trading days to a date.

        Args:
            dt: Starting date
            num_days: Number of trading days to add (can be negative)

        Returns:
            datetime or date object (preserves input type)
        """
        is_datetime = isinstance(dt, datetime)
        if is_datetime:
            current = dt.date()
        else:
            current = dt

        direction = 1 if num_days >= 0 else -1
        remaining = abs(num_days)

        while remaining > 0:
            current += timedelta(days=direction)
            if self.is_trading_day(current):
                remaining -= 1

        if is_datetime:
            # Preserve the time component if input was datetime
            return datetime.combine(
                current, dt.time() if isinstance(dt, datetime) else datetime.min.time()
            )
        return current


# Global singleton instance for module-level access
_global_calendar: TradingCalendar | None = None


def get_calendar() -> TradingCalendar:
    """Get or create the global TradingCalendar instance."""
    global _global_calendar
    if _global_calendar is None:
        _global_calendar = TradingCalendar()
    return _global_calendar


# Convenience functions for direct module-level access (avoid repeated object creation)
def is_trading_day(dt: datetime | date) -> bool:
    """Check if a date is a US trading day."""
    return get_calendar().is_trading_day(dt)


def filter_trading_days(dates: List[datetime | date]) -> List[datetime | date]:
    """Filter dates to include only trading days."""
    return get_calendar().filter_trading_days(dates)


def next_trading_day(dt: datetime | date) -> datetime | date:
    """Get the next trading day after the given date."""
    return get_calendar().next_trading_day(dt)


def trading_days_since(start: datetime | date, end: datetime | date) -> int:
    """Count trading days between two dates."""
    return get_calendar().trading_days_since(start, end)


def add_trading_days(dt: datetime | date, num_days: int) -> datetime | date:
    """Add trading days to a date."""
    return get_calendar().add_trading_days(dt, num_days)
