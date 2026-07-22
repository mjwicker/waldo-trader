"""
Generic Broker MCP Socket

A reusable MCP server that provides a unified, self-describing interface
to brokerage accounts via the Model Context Protocol (MCP).

Phase 1 (MVP): Alpaca paper trading support.
Designed to be launched as a standalone MCP server (stdio) or via
WaldoAI's mcp_adapter for safe integration.

Usage (standalone):
    python -m broker_mcp.server

Or with uvx / Claude Desktop config pointing to the entrypoint.

See plan.md for full phased roadmap.
"""

__version__ = "0.2.0-phase2"
