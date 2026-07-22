"""
Alpaca adapter for the Generic Broker MCP Socket.

Wraps alpaca-py (TradingClient + StockHistoricalDataClient) to provide
normalized methods for MCP tool exposure.

Focus: Paper trading (matching current WaldoTrader usage).
Mock-friendly: trading/data clients are instance attributes so tests can
inject MagicMocks without hitting the network.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast, override

from alpaca.data.enums import Adjustment
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import GetPortfolioHistoryRequest, MarketOrderRequest

from ..config import BrokerConnectionConfig
from . import models
from .base import BrokerAdapter

logger = logging.getLogger(__name__)


def _as_float(value: object, default: float = 0.0) -> float:
    """Coerce SDK/string/None values to float."""
    if value is None:
        return default
    try:
        return float(cast(str | int | float, value))
    except (TypeError, ValueError):
        return default


def _as_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(cast(str | int | float, value))
    except (TypeError, ValueError):
        return default


def _resolve_timeframe(timeframe: str) -> TimeFrame:
    """Map common timeframe strings to alpaca TimeFrame.

    Note: alpaca-py types TimeFrame.Day/Hour/Minute as classproperty stubs;
    cast via object so basedpyright accepts the runtime TimeFrame values.
    """
    key = timeframe.strip()
    # alpaca-py stubs type Day/Hour/Minute as classproperty; cast via object
    day = cast(TimeFrame, cast(object, TimeFrame.Day))
    hour = cast(TimeFrame, cast(object, TimeFrame.Hour))
    minute = cast(TimeFrame, cast(object, TimeFrame.Minute))
    unit_min = cast(TimeFrameUnit, cast(object, TimeFrameUnit.Minute))
    if key in ("1D", "1Day"):
        return day
    if key in ("1H", "1Hour"):
        return hour
    if key in ("1Min", "1m"):
        return minute
    if key in ("15Min", "15m"):
        return TimeFrame(amount=15, unit=unit_min)
    if key in ("5Min", "5m"):
        return TimeFrame(amount=5, unit=unit_min)
    return day


class AlpacaAdapter(BrokerAdapter):
    """Adapter providing normalized broker operations backed by Alpaca.

    Supports loading credentials from:
    - BrokerConnectionConfig (preferred when loaded via MCPBrokerConfig)
    - Environment variables (ALPACA_API_KEY, ALPACA_SECRET_KEY)
    - Trader-style config/alpaca.json as fallback
    """

    connection: BrokerConnectionConfig | None
    config: dict[str, object]
    client: TradingClient | None
    data_client: StockHistoricalDataClient | None

    def __init__(
        self,
        config_path: str = "config/alpaca.json",
        connection: BrokerConnectionConfig | None = None,
        *,
        trading_client: TradingClient | None = None,
        data_client: StockHistoricalDataClient | None = None,
    ) -> None:
        self.connection = connection
        self.config = self._load_config(config_path)
        # Public for mocks / injection (tests set adapter.client = mock)
        self.client = trading_client
        self.data_client = data_client
        if self.client is None:
            _ = self._connect()

    def _load_config(self, path: str) -> dict[str, object]:
        """Load config, but prefer env vars for credentials."""
        config: dict[str, object] = {}
        config_file = Path(path)
        if config_file.exists():
            with open(config_file, encoding="utf-8") as f:
                loaded: object = json.load(f)
            if isinstance(loaded, dict):
                config = cast(dict[str, object], loaded)
        else:
            logger.debug("Config file %s not found, using env vars only", path)

        env_key = os.environ.get("ALPACA_API_KEY")
        env_secret = os.environ.get("ALPACA_SECRET_KEY")
        if env_key or env_secret:
            paper_raw = config.get("paper")
            paper: dict[str, object]
            if isinstance(paper_raw, dict):
                paper = cast(dict[str, object], paper_raw)
            else:
                paper = {}
                config["paper"] = paper
            if env_key:
                paper["api_key"] = env_key
            if env_secret:
                paper["api_secret"] = env_secret
            logger.debug("Using credentials from environment variables")

        return config

    def _resolve_credentials(self) -> tuple[str | None, str | None, bool]:
        """Return (api_key, api_secret, paper) from connection or file/env config."""
        if self.connection:
            key = self.connection.credentials.get("api_key")
            secret = self.connection.credentials.get("api_secret")
            return key, secret, self.connection.paper

        paper_raw = self.config.get("paper")
        paper_cfg: dict[str, object] = (
            cast(dict[str, object], paper_raw) if isinstance(paper_raw, dict) else {}
        )
        key_obj = paper_cfg.get("api_key")
        secret_obj = paper_cfg.get("api_secret")
        key = str(key_obj) if key_obj is not None else None
        secret = str(secret_obj) if secret_obj is not None else None
        return key, secret, True

    def _connect(self) -> bool:
        """Connect to Alpaca trading + market data clients (paper by default)."""
        key, secret, paper = self._resolve_credentials()

        if (
            not key
            or key == "PASTE_YOUR_SECRET_KEY_HERE"
            or not secret
            or secret == "PASTE_YOUR_SECRET_KEY_HERE"
        ):
            logger.warning("API keys not configured for Alpaca paper trading.")
            return False

        try:
            self.client = TradingClient(
                api_key=key,
                secret_key=secret,
                paper=paper,
            )
            # Market data uses the same keys; sandbox flag is independent of paper trading
            self.data_client = StockHistoricalDataClient(
                api_key=key,
                secret_key=secret,
            )
            logger.info("Connected to Alpaca (paper=%s)", paper)
            return True
        except Exception as e:
            logger.error("Connection failed: %s", e)
            self.client = None
            self.data_client = None
            return False

    @override
    def get_account_info(self) -> models.AccountInfo:
        """Get account information (balance, buying power, status)."""
        if not self.client:
            logger.warning("Not connected to Alpaca, returning disconnected account info")
            return models.AccountInfo(
                status="disconnected",
                cash=0.0,
                buying_power=0.0,
                portfolio_value=0.0,
                currency="USD",
                non_marginable_buying_power=0.0,
                last_updated=datetime.now().isoformat(),
            )

        try:
            account = self.client.get_account()
            # alpaca-py may type this as Account | RawData; attribute access at runtime
            return models.AccountInfo(
                status=str(getattr(account, "status", "unknown")),
                cash=_as_float(getattr(account, "cash", 0.0)),
                buying_power=_as_float(getattr(account, "buying_power", 0.0)),
                portfolio_value=_as_float(getattr(account, "portfolio_value", 0.0)),
                currency=str(getattr(account, "currency", "USD") or "USD"),
                non_marginable_buying_power=_as_float(
                    getattr(account, "non_marginable_buying_power", 0.0)
                ),
                last_updated=datetime.now().isoformat(),
            )
        except Exception as e:
            logger.error("get_account_info failed: %s", e)
            raise RuntimeError(f"Failed to get account info: {e}") from e

    @override
    def get_positions(self) -> list[models.Position]:
        """Get current open positions (normalized)."""
        if not self.client:
            logger.warning("Not connected, returning empty positions")
            return []

        try:
            positions = self.client.get_all_positions()
            result: list[models.Position] = []
            for p in positions:
                result.append(
                    models.Position(
                        symbol=str(getattr(p, "symbol", "")),
                        qty=_as_float(getattr(p, "qty", 0.0)),
                        market_value=_as_float(getattr(p, "market_value", 0.0)),
                        avg_entry_price=_as_float(getattr(p, "avg_entry_price", 0.0)),
                        unrealized_pl=_as_float(getattr(p, "unrealized_pl", 0.0)),
                        side=str(getattr(p, "side", "") or ""),
                    )
                )
            return result
        except Exception as e:
            logger.error("Could not fetch positions: %s", e)
            return []  # Fail safe for portfolio views

    @override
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
            submitted = getattr(order, "submitted_at", None)
            return models.OrderResult(
                order_id=str(getattr(order, "id", "")),
                symbol=str(getattr(order, "symbol", symbol)),
                qty=str(getattr(order, "qty", qty)),
                side=str(getattr(order, "side", side)),
                status=str(getattr(order, "status", "unknown")),
                submitted_at=str(submitted) if submitted is not None else None,
            )
        except Exception as e:
            logger.error("submit_market_order failed: %s", e)
            raise RuntimeError(f"Order submission failed: {e}") from e

    @override
    def is_market_open(self) -> bool:
        """Return True if the US stock market is currently open."""
        if not self.client:
            return False
        try:
            clock = self.client.get_clock()
            return bool(getattr(clock, "is_open", False))
        except Exception as e:
            logger.warning("Could not fetch market clock: %s", e)
            return False

    @override
    def get_portfolio_history(
        self, period: str = "1M", timeframe: str = "1D"
    ) -> list[models.PortfolioHistoryPoint]:
        """Fetch portfolio equity history as normalized points."""
        if not self.client:
            return []
        try:
            req = GetPortfolioHistoryRequest(period=period, timeframe=timeframe)
            history = self.client.get_portfolio_history(req)
            result: list[models.PortfolioHistoryPoint] = []
            timestamps = cast(list[int], getattr(history, "timestamp", None) or [])
            equities = cast(list[float | None], getattr(history, "equity", None) or [])
            for ts, eq in zip(timestamps, equities, strict=False):
                if eq is None:
                    continue
                date_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime(
                    "%Y-%m-%d"
                )
                result.append(
                    models.PortfolioHistoryPoint(
                        date=date_str,
                        value=round(_as_float(eq), 2),
                    )
                )
            return result
        except Exception as e:
            logger.error("Could not fetch portfolio history: %s", e)
            return []

    @override
    def get_market_bars(
        self, symbol: str, timeframe: str = "1D", limit: int = 100
    ) -> list[models.MarketBar]:
        """Fetch historical OHLCV bars for a symbol via market data API."""
        if not self.data_client:
            logger.warning("No market data client; returning empty bars for %s", symbol)
            return []

        try:
            tf = _resolve_timeframe(timeframe)
            req = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=tf,
                limit=limit,
                adjustment=Adjustment.ALL,
            )
            bars_response: object = self.data_client.get_stock_bars(req)
            bar_list = _extract_bars(bars_response, symbol)

            result: list[models.MarketBar] = []
            for bar in bar_list:
                ts = getattr(bar, "timestamp", None)
                if ts is not None and hasattr(ts, "strftime"):
                    date_str = ts.strftime("%Y-%m-%d")
                else:
                    date_str = str(ts) if ts is not None else ""
                result.append(
                    models.MarketBar(
                        symbol=symbol,
                        date=date_str,
                        open=round(_as_float(getattr(bar, "open", 0.0)), 4),
                        high=round(_as_float(getattr(bar, "high", 0.0)), 4),
                        low=round(_as_float(getattr(bar, "low", 0.0)), 4),
                        close=round(_as_float(getattr(bar, "close", 0.0)), 4),
                        volume=_as_int(getattr(bar, "volume", 0)),
                    )
                )
            return result
        except Exception as e:
            logger.error("Could not fetch market bars for %s: %s", symbol, e)
            return []


def _coerce_bar_list(raw_obj: object) -> list[object]:
    """Coerce a bars payload (list/iterable/None) into list[object]."""
    if raw_obj is None:
        return []
    if isinstance(raw_obj, list):
        return cast(list[object], raw_obj)
    if isinstance(raw_obj, tuple):
        return list(cast(tuple[object, ...], raw_obj))
    # Fallback: treat as iterable of bars
    try:
        return [item for item in cast(Any, raw_obj)]
    except TypeError:
        return []


def _extract_bars(bars_response: object, symbol: str) -> list[object]:
    """Normalize alpaca BarSet / mapping responses to a list of bar objects."""
    data_attr = getattr(bars_response, "data", None)
    if isinstance(data_attr, dict):
        return _coerce_bar_list(data_attr.get(symbol, []))

    getter = getattr(bars_response, "get", None)
    if callable(getter):
        return _coerce_bar_list(getter(symbol, []))

    try:
        return _coerce_bar_list(cast(Any, bars_response)[symbol])  # type: ignore[index]
    except (KeyError, TypeError, IndexError):
        return []
