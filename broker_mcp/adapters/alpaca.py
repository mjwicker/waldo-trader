"""
Alpaca adapter for the Generic Broker MCP Socket.

Wraps alpaca-py (or reuses patterns from the existing AlpacaPaperClient)
to provide normalized methods for MCP tool exposure.

Focus: Paper trading (matching current WaldoTrader usage).
"""

from pathlib import Path
import json
import os
from datetime import datetime
from typing import Any
import logging

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from .base import BrokerAdapter
from . import models
from ..config import BrokerConnectionConfig

logger = logging.getLogger(__name__)


class AlpacaAdapter(BrokerAdapter):
    """Adapter providing normalized broker operations backed by Alpaca.

    Supports loading credentials from:
    - Environment variables (ALPACA_API_KEY, ALPACA_SECRET_KEY) -- preferred for standalone/MCP
    - Trader-style config/alpaca.json as fallback
    """

    def __init__(self, config_path: str = "config/alpaca.json", connection: BrokerConnectionConfig | None = None):
        self.connection = connection
        self.config = self._load_config(config_path)
        self.client: TradingClient | None = None
        self._connect()

    def _load_config(self, path: str) -> dict:
        """Load config, but prefer env vars for credentials."""
        config: dict[str, Any] = {}
        config_file = Path(path)
        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
        else:
            logger.debug(f"Config file {path} not found, using env vars only")

        # Allow env override (common for MCP server configs)
        env_key = os.environ.get("ALPACA_API_KEY")
        env_secret = os.environ.get("ALPACA_SECRET_KEY")
        if env_key or env_secret:
            paper = config.setdefault("paper", {})
            if env_key:
                paper["api_key"] = env_key
            if env_secret:
                paper["api_secret"] = env_secret
            logger.debug("Using credentials from environment variables")

        return config

    def _connect(self) -> bool:
        """Connect to Alpaca (paper by default)."""
        if self.connection:
            key = self.connection.credentials.get("api_key")
            secret = self.connection.credentials.get("api_secret")
            paper = self.connection.paper
        else:
            paper_cfg = self.config.get("paper", {})
            key = paper_cfg.get("api_key")
            secret = paper_cfg.get("api_secret")
            paper = True

        if not key or key == "PASTE_YOUR_SECRET_KEY_HERE" or not secret or secret == "PASTE_YOUR_SECRET_KEY_HERE":
            logger.warning("API keys not configured for Alpaca paper trading.")
            return False

        try:
            self.client = TradingClient(
                api_key=key,
                secret_key=secret,
                paper=paper
            )
            logger.info(f"Connected to Alpaca (paper={paper})")
            return True
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False

    def get_account_info(self) -> dict:
        """Get account information (balance, buying power, status)."""
        if not self.client:
            logger.warning("Not connected to Alpaca, returning empty account info")
            return {
                "status": "disconnected",
                "cash": 0.0,
                "buying_power": 0.0,
                "portfolio_value": 0.0,
                "currency": "USD",
                "non_marginable_buying_power": 0.0,
                "last_updated": datetime.now().isoformat(),
            }

        try:
            account = self.client.get_account()
            return models.AccountInfo(
                status=account.status,
                cash=float(account.cash),
                buying_power=float(account.buying_power),
                portfolio_value=float(account.portfolio_value),
                currency=account.currency,
                non_marginable_buying_power=float(getattr(account, "non_marginable_buying_power", 0.0)),
                last_updated=datetime.now().isoformat(),
            ).to_dict()
        except Exception as e:
            logger.error(f"get_account_info failed: {e}")
            raise RuntimeError(f"Failed to get account info: {e}") from e

    def get_positions(self) -> list[models.Position]:
        """Get current open positions (normalized)."""
        if not self.client:
            logger.warning("Not connected, returning empty positions")
            return []

        try:
            positions = self.client.get_all_positions()
            return [
                models.Position(
                    symbol=p.symbol,
                    qty=float(p.qty),
                    market_value=float(p.market_value),
                    avg_entry_price=float(p.avg_entry_price),
                    unrealized_pl=float(p.unrealized_pl),
                    side=str(getattr(p, "side", "")),
                )
                for p in positions
            ]
        except Exception as e:
            logger.error(f"Could not fetch positions: {e}")
            return []  # Fail safe

    def submit_market_order(
        self, symbol: str, qty: float, side: str, time_in_force: str = "day"
    ) -> models.OrderResult:
        """Submit a market order."""
        if not self.client:
            raise RuntimeError("Not connected to Alpaca")

        try:
            order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
            request = MarketOrderRequest(
                symbol=symbol,
                qty=round(qty, 6),
                side=order_side,
                time_in_force=TimeInForce(time_in_force),
            )
            order = self.client.submit_order(request)
            return models.OrderResult(
                order_id=str(order.id),
                symbol=order.symbol,
                qty=str(order.qty),
                side=str(order.side),
                status=str(order.status),
                submitted_at=str(order.submitted_at),
            )
        except Exception as e:
            logger.error(f"submit_market_order failed: {e}")
            raise RuntimeError(f"Order submission failed: {e}") from e

    def is_market_open(self) -> bool:
        """Return True if the US stock market is currently open."""
        if not self.client:
            return False
        try:
            clock = self.client.get_clock()
            return bool(clock.is_open)
        except Exception as e:
            logger.warning(f"Could not fetch market clock: {e}")
            return False

    def get_portfolio_history(self, period: str = "1M", timeframe: str = "1D") -> list[dict]:
        """Fetch basic portfolio equity history (daily snapshots)."""
        if not self.client:
            return []
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest
            from datetime import timezone

            req = GetPortfolioHistoryRequest(period=period, timeframe=timeframe)
            history = self.client.get_portfolio_history(req)
            result = []
            for ts, eq in zip(history.timestamp, history.equity):
                if eq is None:
                    continue
                date_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                result.append({"date": date_str, "value": round(float(eq), 2)})
            return result
        except Exception as e:
            logger.error(f"Could not fetch portfolio history: {e}")
            return []
