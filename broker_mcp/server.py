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
        "env": {
          "ALPACA_API_KEY": "...",
          "ALPACA_SECRET_KEY": "...",
          "BROKER_MCP_TOOLSETS": "account,positions,orders,market"
        }
      }
    }

Or use the Trader config/alpaca.json when launched from within WaldoTrader.

Tools are normalized so higher-level agents (Waldo research loop, other AIs)
can use the same interface regardless of the underlying broker.
"""

from __future__ import annotations

import logging

from mcp.server.fastmcp import FastMCP

from .adapters.alpaca import AlpacaAdapter
from .adapters.base import BrokerAdapter
from .config import MCPBrokerConfig

logger = logging.getLogger(__name__)

# Tool name → toolset name (used by filter)
TOOL_TO_TOOLSET: dict[str, str] = {
    "get_account_info": "account",
    "get_positions": "positions",
    "submit_market_order": "orders",
    "is_market_open": "market",
    "get_portfolio_history": "market",
    "get_market_bars": "market",
}

# Lazy config + per-broker adapter cache (import-time safe, injectable in tests)
_config: MCPBrokerConfig | None = None
_adapters: dict[str, BrokerAdapter] = {}


def get_config() -> MCPBrokerConfig:
    """Return (and cache) MCP broker config from env + optional JSON file."""
    global _config
    if _config is None:
        _config = MCPBrokerConfig.from_env()
        logger.debug(
            "Loaded MCPBrokerConfig default=%s toolsets=%s brokers=%s",
            _config.default_broker,
            _config.enabled_toolsets,
            list(_config.brokers.keys()),
        )
    return _config


def set_config(config: MCPBrokerConfig) -> None:
    """Replace active config and clear adapter cache (tests / reconfigure)."""
    global _config
    _config = config
    _adapters.clear()


def get_adapter(broker_name: str | None = None) -> BrokerAdapter:
    """Return (and cache) the broker adapter for the named connection.

    Selects provider from MCPBrokerConfig; currently implements ``alpaca``.
    """
    config = get_config()
    name = broker_name or config.default_broker
    if name not in _adapters:
        conn = config.get_connection(name)
        if conn.provider == "alpaca":
            _adapters[name] = AlpacaAdapter(connection=conn)
        else:
            msg = (
                f"Unsupported broker provider '{conn.provider}' "
                f"for connection '{name}'. Phase 2 implements alpaca only; "
                "add a new adapter for other providers."
            )
            raise ValueError(msg)
        logger.debug("Initialized %s adapter for connection '%s'", conn.provider, name)
    return _adapters[name]


def _tool_enabled(name: str, config: MCPBrokerConfig | None = None) -> bool:
    """Return True if the tool's toolset is enabled in config."""
    cfg = config if config is not None else get_config()
    toolset = TOOL_TO_TOOLSET.get(name, "account")
    return cfg.toolset_enabled(toolset)


def _enabled_tool_names(config: MCPBrokerConfig | None = None) -> list[str]:
    cfg = config if config is not None else get_config()
    return [n for n, s in TOOL_TO_TOOLSET.items() if s in cfg.enabled_toolsets]


mcp = FastMCP("GenericBrokerMCP")


def _register_tools(config: MCPBrokerConfig | None = None) -> None:
    """Register MCP tools according to enabled toolsets.

    Called at module load with live config. Tools close over get_adapter()
    so adapter selection stays dynamic after set_config().
    """
    cfg = config if config is not None else get_config()

    if _tool_enabled("get_account_info", cfg):

        @mcp.tool()
        def get_account_info() -> dict[str, object]:
            """Get account balances, buying power, portfolio value, status, etc.

            Returns a normalized dict. Raises on connection or API errors
            (MCP will surface as tool error).
            """
            adapter = get_adapter()
            info = adapter.get_account_info()
            return info.to_dict()

    if _tool_enabled("get_positions", cfg):

        @mcp.tool()
        def get_positions() -> list[dict[str, object]]:
            """List all open positions.

            Each position includes symbol, qty, market_value, avg_entry_price,
            unrealized_pl, side. Returns empty list on transient errors.
            """
            adapter = get_adapter()
            return [p.to_dict() for p in adapter.get_positions()]

    if _tool_enabled("submit_market_order", cfg):

        @mcp.tool()
        def submit_market_order(
            symbol: str, qty: float, side: str, time_in_force: str = "day"
        ) -> dict[str, object]:
            """Submit a market order.

            Args:
                symbol: Ticker (e.g. AAPL)
                qty: Number of shares (supports fractional)
                side: "buy" or "sell"
                time_in_force: "day", "gtc", etc. (default: day)

            WARNING: Paper-trading oriented. Restrict in future secure modes.
            """
            adapter = get_adapter()
            result = adapter.submit_market_order(symbol, qty, side, time_in_force)
            return result.to_dict()

    if _tool_enabled("is_market_open", cfg):

        @mcp.tool()
        def is_market_open() -> bool:
            """Returns True if the US equity market is currently open according to the broker."""
            adapter = get_adapter()
            return adapter.is_market_open()

    if _tool_enabled("get_portfolio_history", cfg):

        @mcp.tool()
        def get_portfolio_history(
            period: str = "1M", timeframe: str = "1D"
        ) -> list[dict[str, object]]:
            """Get historical equity snapshots.

            Common period values: "1M", "3M", "6M", "1A", "all"
            timeframe: "1D" (daily) is the primary supported value.
            """
            adapter = get_adapter()
            return [p.to_dict() for p in adapter.get_portfolio_history(period, timeframe)]

    if _tool_enabled("get_market_bars", cfg):

        @mcp.tool()
        def get_market_bars(
            symbol: str, timeframe: str = "1D", limit: int = 100
        ) -> list[dict[str, object]]:
            """Get historical OHLCV bars for a symbol.

            Args:
                symbol: Ticker (e.g. AAPL)
                timeframe: "1D", "1H", "15Min", "5Min", "1Min" (default: 1D)
                limit: Max number of bars (default: 100)
            """
            adapter = get_adapter()
            return [
                b.to_dict() for b in adapter.get_market_bars(symbol, timeframe, limit)
            ]


# Register tools once at import using current env config
_register_tools()


def _cli_main(argv: list[str] | None = None) -> None:
    """CLI entry: --help / --list-tools dry paths, otherwise start MCP stdio server."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="python -m broker_mcp.server",
        description=(
            "Generic Broker MCP server (Phase 2: BrokerAdapter + multi-broker config). "
            "Speaks MCP over stdio for Claude Desktop / Cursor / inspector."
        ),
    )
    _ = parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print enabled tool names and exit (no broker credentials required).",
    )
    _ = parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Same as --list-tools: validate import path without starting stdio server.",
    )
    args = parser.parse_args(argv)

    config = get_config()

    if args.list_tools or args.dry_run:
        tool_names = _enabled_tool_names(config)
        print("Generic Broker MCP (Alpaca + BrokerAdapter Phase 2)")
        print(f"Default broker: {config.default_broker}")
        print(f"Named brokers: {list(config.brokers.keys())}")
        print(f"Enabled toolsets: {config.enabled_toolsets}")
        print("Tools:")
        for t in tool_names:
            print(f"  - {t}")
        print("Start server (stdio): python -m broker_mcp.server")
        env_help = (
            "Env: BROKER_MCP_TOOLSETS, BROKER_MCP_DEFAULT_BROKER, "
            "BROKER_MCP_CONFIG, ALPACA_API_KEY, ALPACA_SECRET_KEY"
        )
        print(env_help)
        sys.exit(0)

    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Generic Broker MCP Server (Phase 2)...")
    logger.info("Default broker: %s", config.default_broker)
    logger.info("Enabled toolsets: %s", config.enabled_toolsets)
    logger.info("Use an MCP client (Claude, Cursor, inspector) to connect via stdio.")
    mcp.run()


if __name__ == "__main__":
    _cli_main()
