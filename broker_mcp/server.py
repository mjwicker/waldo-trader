#!/usr/bin/env python3
"""
Generic Broker MCP Server

Provides a unified MCP interface to broker accounts using the Model Context Protocol.

Supports Alpaca (via adapter) with pluggable config for future brokers.

Run standalone:
    python -m broker_mcp.server

For MCP clients (Claude Desktop, Cursor, etc.):
    Add to mcpServers config:
    {
      "broker-mcp": {
        "command": "python",
        "args": ["-m", "broker_mcp.server"],
        "env": { "ALPACA_API_KEY": "...", "ALPACA_SECRET_KEY": "..." }
      }
    }

Or use the Trader config/alpaca.json when launched from within WaldoTrader.

Tools are normalized so higher-level agents (Waldo research loop, other AIs)
can use the same interface regardless of the underlying broker.
"""

import logging
from mcp.server.fastmcp import FastMCP

from .adapters.alpaca import AlpacaAdapter
from .adapters.base import BrokerAdapter
from .config import MCPBrokerConfig, BrokerConnectionConfig

logger = logging.getLogger(__name__)

# Global config (Phase 2 foundation)
# In real use this would come from file + env merge
DEFAULT_CONFIG = MCPBrokerConfig(
    default_broker="alpaca-paper",
    brokers={
        "alpaca-paper": BrokerConnectionConfig(
            provider="alpaca",
            paper=True,
            credentials={},  # loaded from env or legacy json in adapter
        )
    },
    enabled_toolsets=["account", "positions", "orders", "market"],
)

# Lazy adapter creation to avoid global state at import time.
# This also makes it easier to inject different adapters later (Phase 2+).
_adapter: BrokerAdapter | None = None


def get_adapter(broker_name: str | None = None) -> BrokerAdapter:
    """Return (and cache) the broker adapter.

    Phase 2 will use the config model to select the right adapter + connection.
    """
    global _adapter
    if _adapter is None:
        conn = DEFAULT_CONFIG.get_connection(broker_name)
        if conn.provider == "alpaca":
            _adapter = AlpacaAdapter(connection=conn)
        else:
            # fallback for now
            _adapter = AlpacaAdapter()
        logger.debug(f"Initialized adapter for {conn.provider}")
    return _adapter


mcp = FastMCP("GenericBrokerMCP")


def _tool_enabled(name: str) -> bool:
    """Simple toolset filter (Phase 2 foundation)."""
    # map tool names to sets
    mapping = {
        "get_account_info": "account",
        "get_positions": "positions",
        "submit_market_order": "orders",
        "is_market_open": "market",
        "get_portfolio_history": "market",
    }
    toolset = mapping.get(name, "account")
    return toolset in DEFAULT_CONFIG.enabled_toolsets


if _tool_enabled("get_account_info"):
    @mcp.tool()
    def get_account_info() -> dict:
        """Get account balances, buying power, portfolio value, status, etc.

        Returns a normalized dict. Raises on connection or API errors (MCP will surface as tool error).
        """
        adapter = get_adapter()
        info = adapter.get_account_info()
        return info.to_dict()


if _tool_enabled("get_positions"):
    @mcp.tool()
    def get_positions() -> list[dict]:
        """List all open positions.

        Each position includes symbol, qty, market_value, avg_entry_price, unrealized_pl, side.
        Returns empty list on transient errors (safe for portfolio views).
        """
        adapter = get_adapter()
        return [p.to_dict() for p in adapter.get_positions()]


if _tool_enabled("submit_market_order"):
    @mcp.tool()
    def submit_market_order(symbol: str, qty: float, side: str, time_in_force: str = "day") -> dict:
        """Submit a market order.

        Args:
            symbol: Ticker (e.g. AAPL)
            qty: Number of shares (supports fractional)
            side: "buy" or "sell"
            time_in_force: "day", "gtc", etc. (default: day)

        WARNING: Phase 1 is paper-trading only. This tool will fail or be restricted in future secure modes.
        """
        adapter = get_adapter()
        result = adapter.submit_market_order(symbol, qty, side, time_in_force)
        return result.to_dict()


if _tool_enabled("is_market_open"):
    @mcp.tool()
    def is_market_open() -> bool:
        """Returns True if the US equity market is currently open according to the broker."""
        adapter = get_adapter()
        return adapter.is_market_open()


if _tool_enabled("get_portfolio_history"):
    @mcp.tool()
    def get_portfolio_history(period: str = "1M", timeframe: str = "1D") -> list[dict]:
        """Get historical equity snapshots.

        Common period values: "1M", "3M", "6M", "1A", "all"
        timeframe: "1D" (daily) is the primary supported value.
        """
        adapter = get_adapter()
        return adapter.get_portfolio_history(period, timeframe)


def _cli_main(argv: list[str] | None = None) -> None:
    """CLI entry: --help / --list-tools dry paths, otherwise start MCP stdio server."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="python -m broker_mcp.server",
        description=(
            "Generic Broker MCP server (Phase 1: Alpaca paper). "
            "Speaks MCP over stdio for Claude Desktop / Cursor / inspector."
        ),
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print enabled tool names and exit (no broker credentials required).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Same as --list-tools: validate import path without starting stdio server.",
    )
    args = parser.parse_args(argv)

    if args.list_tools or args.dry_run:
        # Tools are registered as mcp tools when this module loaded.
        names = sorted(DEFAULT_CONFIG.enabled_toolsets)
        tool_names = [
            n
            for n, s in {
                "get_account_info": "account",
                "get_positions": "positions",
                "submit_market_order": "orders",
                "is_market_open": "market",
                "get_portfolio_history": "market",
            }.items()
            if s in names
        ]
        print("Generic Broker MCP (Alpaca paper MVP)")
        print(f"Enabled toolsets: {DEFAULT_CONFIG.enabled_toolsets}")
        print("Tools:")
        for t in tool_names:
            print(f"  - {t}")
        print("Start server (stdio): python -m broker_mcp.server")
        sys.exit(0)

    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Generic Broker MCP Server (Alpaca paper MVP)...")
    logger.info(f"Enabled toolsets: {DEFAULT_CONFIG.enabled_toolsets}")
    logger.info("Use an MCP client (Claude, Cursor, inspector) to connect via stdio.")
    mcp.run()


if __name__ == "__main__":
    _cli_main()
