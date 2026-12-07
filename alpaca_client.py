#!/usr/bin/env python3
"""
Alpaca Paper Client for AI Trading Sandbox

Simple, clean wrapper around alpaca-py SDK.
Designed to work with our PortfolioManager and strategies.
"""

import json
import time
from datetime import datetime
from pathlib import Path

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from rich.console import Console

from logging_utils import WaldoTraderLogger, emit_event

console = Console()
logger = WaldoTraderLogger("alpaca_client")
_JOB = "alpaca_client"


def _broker_error(op: str, exc: BaseException, *, event_code: str = "BROKER_API_ERROR") -> None:
    """Log + emit structured event for a broker failure. Never raises.

    DNS / connection-refused / network-unreachable errors are classified as
    BROKER_NETWORK_ERROR (severity WARNING, not ERROR) so Gate 4 does not
    block new buys on transient infrastructure issues — the broker itself
    was never reached, so there is no evidence of a broker problem.
    """
    msg = f"Alpaca API call failed: {op}"
    name = type(exc).__name__
    text = str(exc).lower()
    code = event_code
    severity: str = "ERROR"

    if "timeout" in text or "timed out" in text:
        code = "BROKER_TIMEOUT"
    elif "auth" in text or "credential" in text or "unauthorized" in text or "401" in text:
        code = "BROKER_AUTH_FAIL"
    elif any(kw in text or kw in name.lower() for kw in (
        "dns", "resolve", "name or service not known",
        "connection refused", "connection reset", "network is unreachable",
        "no route to host", "temporary failure in name resolution",
    )):
        code = "BROKER_NETWORK_ERROR"
        severity = "WARNING"

    if severity == "WARNING":
        logger.warning(msg)
    else:
        logger.error(msg, exc_info=True)
    emit_event(
        code,
        job=_JOB,
        severity=severity,
        message=f"{op}: {exc}"[:500],
        error_class=name,
        op=op,
    )

class AlpacaPaperClient:
    def __init__(self, config_path: str = "config/alpaca.json"):
        self.config = self._load_config(config_path)
        self.client = None
        self._connect()

    def _load_config(self, path: str):
        config_file = Path(path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(config_file) as f:
            return json.load(f)

    def _connect(self):
        """Connect to Alpaca Paper trading API."""
        paper = self.config.get("paper", {})
        key = paper.get("api_key")
        secret = paper.get("api_secret")

        if not key or key == "PASTE_YOUR_SECRET_KEY_HERE" or not secret or secret == "PASTE_YOUR_SECRET_KEY_HERE":
            console.print("[red]Error: API keys not configured.[/red]")
            console.print("Please update config/alpaca.json with your Paper API Secret Key.")
            emit_event(
                "BROKER_AUTH_FAIL",
                job=_JOB,
                severity="CRITICAL",
                message="API keys not configured or still placeholders",
                op="_connect",
            )
            return False

        try:
            self.client = TradingClient(
                api_key=key,
                secret_key=secret,
                paper=True
            )
            console.print("[green]✓ Successfully connected to Alpaca Paper Account[/green]")
            return True
        except Exception as e:
            console.print(f"[red]Connection failed: {e}[/red]")
            _broker_error("_connect", e, event_code="BROKER_AUTH_FAIL")
            return False

    def get_account(self):
        """Get account information (balance, buying power, status)."""
        if not self.client:
            return {"error": "Not connected"}
        
        try:
            account = self.client.get_account()
            return {
                "status": account.status,
                "cash": float(account.cash),
                "buying_power": float(account.buying_power),
                "portfolio_value": float(account.portfolio_value),
                "currency": account.currency,
                # T-TRADER-ENTRY-1 (PDT gate): equity + Alpaca's own rolling
                # 5-trading-day day-trade counter, read straight off the real
                # account object — the SEC PDT rule (>=4 day trades in 5
                # trading days on an account under $25K equity) is enforced
                # against these two fields in live_executor.py.
                "equity": float(getattr(account, "equity", account.portfolio_value)),
                "pattern_day_trader": bool(getattr(account, "pattern_day_trader", False)),
                "daytrade_count": int(getattr(account, "daytrade_count", 0) or 0),
                "last_updated": datetime.now().isoformat()
            }
        except Exception as e:
            _broker_error("get_account", e)
            return {"error": str(e)}

    def get_positions(self):
        """Get current open positions."""
        if not self.client:
            return []
        
        try:
            positions = self.client.get_all_positions()
            return [{
                "symbol": p.symbol,
                "qty": float(p.qty),
                "market_value": float(p.market_value),
                "avg_entry_price": float(p.avg_entry_price),
                "unrealized_pl": float(p.unrealized_pl)
            } for p in positions]
        except Exception as e:
            console.print(f"[yellow]Could not fetch positions: {e}[/yellow]")
            _broker_error("get_positions", e)
            return []

    def get_settled_cash(self) -> float:
        """Return settled cash available on a cash account (non-marginable buying power)."""
        if not self.client:
            return 0.0
        try:
            account = self.client.get_account()
            return float(account.non_marginable_buying_power)
        except Exception as e:
            console.print(f"[yellow]Could not fetch settled cash: {e}[/yellow]")
            _broker_error("get_settled_cash", e)
            return 0.0

    def submit_order(self, symbol: str, qty: float, side: str,
                     time_in_force: str = "day") -> dict:
        """Submit a paper market order. Returns order dict or {"error": ...}."""
        if not self.client:
            return {"error": "Not connected"}
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        request = MarketOrderRequest(
            symbol=symbol,
            qty=round(qty, 6),
            side=order_side,
            time_in_force=TimeInForce(time_in_force),
        )
        t0 = time.monotonic()
        try:
            order = self.client.submit_order(request)
            duration_ms = int((time.monotonic() - t0) * 1000)
            result = {
                "order_id": str(order.id),
                "symbol": order.symbol,
                "qty": str(order.qty),
                "side": str(order.side),
                "status": str(order.status),
                "submitted_at": str(order.submitted_at),
            }
            emit_event(
                "BROKER_ORDER_OK",
                job=_JOB,
                severity="INFO",
                message=f"order submitted {side} {symbol}",
                symbol=symbol,
                duration_ms=duration_ms,
                metrics={"order_id": result["order_id"], "status": result["status"], "qty": result["qty"]},
                op="submit_order",
            )
            return result
        except Exception as e:
            duration_ms = int((time.monotonic() - t0) * 1000)
            logger.error("Alpaca API call failed: submit_order", exc_info=True)
            emit_event(
                "BROKER_ORDER_REJECT",
                job=_JOB,
                severity="ERROR",
                message=str(e)[:500],
                symbol=symbol,
                duration_ms=duration_ms,
                error_class=type(e).__name__,
                op="submit_order",
            )
            return {"error": str(e)}

    def is_market_open(self) -> bool:
        """Return True if the US stock market is currently open (Alpaca clock API).

        Returns False on any API error — fail-safe means no trading on unknown state.
        """
        if not self.client:
            return False
        try:
            clock = self.client.get_clock()
            return bool(clock.is_open)
        except Exception as e:
            console.print(f"[yellow]Could not fetch market clock: {e}[/yellow]")
            _broker_error("is_market_open", e)
            return False

    def try_get_positions(self) -> tuple[bool, list]:
        """Fetch open positions, distinguishing API failure from a genuinely flat account.

        Returns (ok, positions_list).
          ok=False  → API call failed; caller must treat as *unknown* state (not flat).
          ok=True   → call succeeded; empty list means the account is flat.

        Retries up to 2 times with exponential backoff on transient network errors
        (DNS, connection refused, timeout) before giving up.  Broker API errors
        (auth failures, rate limits) are NOT retried — those need human intervention.
        """
        if not self.client:
            return (False, [])

        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                positions = self.client.get_all_positions()
                return (True, [{
                    "symbol": p.symbol,
                    "qty": float(p.qty),
                    "market_value": float(p.market_value),
                    "avg_entry_price": float(p.avg_entry_price),
                    "unrealized_pl": float(p.unrealized_pl),
                } for p in positions])
            except Exception as e:
                name = type(e).__name__
                text = str(e).lower()
                is_transient = any(kw in text or kw in name.lower() for kw in (
                    "dns", "resolve", "name or service not known",
                    "connection refused", "connection reset",
                    "network is unreachable", "no route to host",
                    "timeout", "timed out",
                    "temporary failure in name resolution",
                ))
                if is_transient and attempt < max_retries:
                    delay = 2 ** attempt  # 1s, 2s
                    console.print(
                        f"[yellow]Network error (attempt {attempt + 1}/{max_retries + 1}), "
                        f"retrying in {delay}s: {e}[/yellow]"
                    )
                    time.sleep(delay)
                    continue
                console.print(f"[red]Could not fetch positions: {e}[/red]")
                _broker_error("try_get_positions", e)
                return (False, [])

    def get_position_qty(self, symbol: str) -> float:
        """Return current held quantity for symbol (0.0 if not held)."""
        for p in self.get_positions():
            if p["symbol"] == symbol:
                return float(p["qty"])
        return 0.0

    def is_fractionable(self, symbol: str) -> bool:
        """Return True if the symbol supports fractional share orders on Alpaca."""
        if not self.client:
            return False
        try:
            asset = self.client.get_asset(symbol)
            return bool(asset.fractionable)
        except Exception as e:
            _broker_error("is_fractionable", e)
            return False

    def get_portfolio_history(self, period: str = "all", timeframe: str = "1D") -> list[dict]:
        """Fetch portfolio equity history from Alpaca.

        Returns a list of {"date": "YYYY-MM-DD", "value": float} dicts,
        one per bar in the requested period/timeframe.  Drops null-equity
        bars that Alpaca emits for pre-funding timestamps.
        """
        if not self.client:
            return []

        try:
            from datetime import timezone

            from alpaca.trading.requests import GetPortfolioHistoryRequest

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
            console.print(f"[yellow]Could not fetch portfolio history: {e}[/yellow]")
            _broker_error("get_portfolio_history", e)
            return []

    def get_market_bars(self, symbol: str, timeframe: str = "1D", limit: int = 100) -> list[dict]:
        """Fetch historical price bars for a symbol.

        Returns a list of {"date": "YYYY-MM-DD", "open": float, "high": float,
        "low": float, "close": float, "volume": int} dicts.
        """
        if not self.client:
            return []

        try:

            from alpaca.data.enums import Adjustment
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame

            tf_map = {
                "1D": TimeFrame.Day,
                "1H": TimeFrame.Hour,
                "15Min": TimeFrame(15, "min"),
            }
            tf = tf_map.get(timeframe, TimeFrame.Day)
            req = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=tf,
                limit=limit,
                adjustment=Adjustment.ALL,
            )
            bars = self.client.get_stock_bars(req)
            result = []
            for bar in bars.get(symbol, []):
                result.append({
                    "date": bar.timestamp.strftime("%Y-%m-%d"),
                    "open": round(float(bar.open), 2),
                    "high": round(float(bar.high), 2),
                    "low": round(float(bar.low), 2),
                    "close": round(float(bar.close), 2),
                    "volume": int(bar.volume),
                })
            return result
        except Exception as e:
            console.print(f"[yellow]Could not fetch market bars for {symbol}: {e}[/yellow]")
            _broker_error("get_market_bars", e)
            return []

    def get_status(self):
        """Return full dashboard info."""
        account = self.get_account()
        positions = self.get_positions()

        return {
            "account": account,
            "positions": positions,
            "position_count": len(positions),
            "timestamp": datetime.now().isoformat()
        }


if __name__ == "__main__":
    client = AlpacaPaperClient()
    if client.client:
        status = client.get_status()
        console.print("\n[bold]Alpaca Paper Account Status:[/bold]")
        console.print(json.dumps(status, indent=2))
