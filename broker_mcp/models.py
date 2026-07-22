"""
Normalized data models for the Generic Broker MCP Socket.

These provide consistent shapes for responses across brokers.
Used by adapters, the MCP server tools, and Trader's state reader.

Using dataclasses for simplicity (no extra runtime dep).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AccountInfo:
    status: str
    cash: float
    buying_power: float
    portfolio_value: float
    currency: str = "USD"
    non_marginable_buying_power: float = 0.0
    last_updated: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "cash": self.cash,
            "buying_power": self.buying_power,
            "portfolio_value": self.portfolio_value,
            "currency": self.currency,
            "non_marginable_buying_power": self.non_marginable_buying_power,
            "last_updated": self.last_updated,
        }


@dataclass
class Position:
    symbol: str
    qty: float
    market_value: float
    avg_entry_price: float
    unrealized_pl: float
    side: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "qty": self.qty,
            "market_value": self.market_value,
            "avg_entry_price": self.avg_entry_price,
            "unrealized_pl": self.unrealized_pl,
            "side": self.side,
        }


@dataclass
class OrderResult:
    order_id: str
    symbol: str
    qty: str
    side: str
    status: str
    submitted_at: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "qty": self.qty,
            "side": self.side,
            "status": self.status,
            "submitted_at": self.submitted_at,
        }


@dataclass
class MarketBar:
    """Normalized OHLCV bar for historical market data."""

    symbol: str
    date: str  # YYYY-MM-DD (or ISO timestamp for intraday)
    open: float
    high: float
    low: float
    close: float
    volume: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "date": self.date,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


@dataclass
class PortfolioHistoryPoint:
    """Single equity snapshot in a portfolio history series."""

    date: str  # YYYY-MM-DD
    value: float

    def to_dict(self) -> dict[str, object]:
        return {
            "date": self.date,
            "value": self.value,
        }
