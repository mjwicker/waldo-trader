"""
Base adapter interface for the Generic Broker MCP Socket.

Defines the common contract that all broker adapters must implement.
This enables the MCP server to present a normalized tool surface
regardless of the underlying brokerage (Alpaca, IBKR, Schwab, etc.).
"""

from abc import ABC, abstractmethod

from . import models


class BrokerAdapter(ABC):
    """Abstract base class for broker adapters.

    All concrete adapters (AlpacaAdapter, etc.) must implement these methods
    and return data in the normalized model shapes (callers may use .to_dict()).
    """

    @abstractmethod
    def get_account_info(self) -> models.AccountInfo:
        """Return normalized account information."""
        ...

    @abstractmethod
    def get_positions(self) -> list[models.Position]:
        """Return list of normalized open positions."""
        ...

    @abstractmethod
    def submit_market_order(
        self, symbol: str, qty: float, side: str, time_in_force: str = "day"
    ) -> models.OrderResult:
        """Submit a market order and return normalized result."""
        ...

    @abstractmethod
    def is_market_open(self) -> bool:
        """Return whether the market is currently open."""
        ...

    @abstractmethod
    def get_portfolio_history(
        self, period: str = "1M", timeframe: str = "1D"
    ) -> list[models.PortfolioHistoryPoint]:
        """Return normalized portfolio equity history."""
        ...

    @abstractmethod
    def get_market_bars(
        self, symbol: str, timeframe: str = "1D", limit: int = 100
    ) -> list[models.MarketBar]:
        """Return normalized historical OHLCV bars for a symbol."""
        ...
