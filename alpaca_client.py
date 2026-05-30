#!/usr/bin/env python3
"""
Alpaca Paper Client for AI Trading Sandbox

Simple, clean wrapper around alpaca-py SDK.
Designed to work with our PortfolioManager and strategies.
"""

from pathlib import Path
import json
from datetime import datetime
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from rich.console import Console

console = Console()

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
                "last_updated": datetime.now().isoformat()
            }
        except Exception as e:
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
            return 0.0

    def is_fractionable(self, symbol: str) -> bool:
        """Return True if the symbol supports fractional share orders on Alpaca."""
        if not self.client:
            return False
        try:
            asset = self.client.get_asset(symbol)
            return bool(asset.fractionable)
        except Exception:
            return False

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
