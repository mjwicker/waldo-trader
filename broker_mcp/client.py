"""
MCP Client wrapper for the Generic Broker MCP Socket (Phase 3).

Allows Trader (or other code) to consume broker data either:
- Directly via the adapter (efficient, default for internal use)
- Or via full MCP protocol (stdio client to the server process) - for true "MCP socket" usage

Note: The MCP path (use_mcp=True) is intended for external AI clients or
experimentation (e.g. via WaldoAI's T-MCP adapter). 

For frequent internal use in Trader research loops, the direct path is
strongly recommended for performance and to keep credential handling inside
the existing secure config/alpaca.json + env model (Zero Access).

Broker credentials must never be embedded in manifests or code; they are
provided via environment at server launch time only.

This provides the optional path mentioned in the plan.
"""

import asyncio
import json
import os
from typing import Any, cast

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from .server import get_adapter as get_direct_adapter


class BrokerMCPClient:
    """Client for broker data via MCP or direct."""

    def __init__(self, use_mcp: bool = False, broker_name: str | None = None):
        self.use_mcp = use_mcp
        self.broker_name = broker_name
        self._adapter = None
        self._session = None
        self._stdio_ctx = None  # to hold the context for cleanup

        if not use_mcp:
            # Direct efficient path (recommended inside Trader)
            self._adapter = get_direct_adapter(broker_name)

    def _require_adapter(self):
        """Return direct adapter or raise if MCP-only mode."""
        if self._adapter is None:
            raise RuntimeError("Direct adapter unavailable (use_mcp=True or not initialized)")
        return self._adapter

    async def _get_mcp_session(self):
        """Lazy MCP client session with proper context management (T-MCP aligned)."""
        if self._session is None:
            server_params = StdioServerParameters(
                command="python",
                args=["-m", "broker_mcp.server"],
                env=os.environ.copy(),
            )
            # Keep the context so we can clean it up later
            self._stdio_ctx = stdio_client(server_params)
            read, write = await self._stdio_ctx.__aenter__()
            self._session = ClientSession(read, write)
            await self._session.initialize()
        return self._session

    async def _call_tool_with_timeout(
        self,
        tool_name: str,
        arguments: dict[str, object] | None = None,
        timeout_s: int = 30,
    ) -> Any:
        """Call tool with timeout, mirroring T-MCP-DESIGN-1 subprocess patterns."""
        import threading

        session = await self._get_mcp_session()
        result: Any = None
        error: BaseException | None = None

        def do_call() -> None:
            nonlocal result, error
            try:
                coro = session.call_tool(tool_name, arguments or {})
                result = asyncio.run(coro)  # nested for simplicity in sync wrapper
            except Exception as e:
                error = e

        thread = threading.Thread(target=do_call)
        thread.start()
        thread.join(timeout=timeout_s)
        if thread.is_alive():
            # timeout - in real would kill, here raise
            raise TimeoutError(f"MCP tool {tool_name} timed out after {timeout_s}s")
        if error:
            raise error
        return result

    async def aclose(self):
        """Clean up MCP resources if in use_mcp mode."""
        if self._session is not None and self._stdio_ctx is not None:
            try:
                await self._stdio_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._session = None
            self._stdio_ctx = None

    def _parse_tool_result(self, result) -> Any:
        """Robustly extract data from MCP CallToolResult."""
        if getattr(result, "isError", False):
            raise RuntimeError(f"MCP tool error: {result}")

        if not result.content:
            return None

        # Take first content item
        item = result.content[0]
        if isinstance(item, TextContent):
            text = item.text
            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return text
        # Fallback for objects with .text attribute (e.g., mocks in tests)
        elif hasattr(item, 'text'):
            text = item.text
            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return text
        # Fallback for other content types
        return str(item)

    def get_status(self) -> dict[str, Any]:
        """Get combined account + positions (like old state_reader)."""
        if self.use_mcp:
            return asyncio.run(self._get_status_mcp())
        adapter = self._require_adapter()
        info = adapter.get_account_info()
        positions = adapter.get_positions()
        account = info.to_dict() if hasattr(info, "to_dict") else info
        return {
            "account": account,
            "positions": [p.to_dict() for p in positions],
            "position_count": len(positions),
        }

    async def _get_status_mcp(self) -> dict[str, Any]:
        account_res = await self._call_tool_with_timeout("get_account_info")
        positions_res = await self._call_tool_with_timeout("get_positions")

        account = self._parse_tool_result(account_res) or {}
        positions = self._parse_tool_result(positions_res) or []

        return {
            "account": account,
            "positions": positions,
            "position_count": len(positions) if isinstance(positions, list) else 0,
        }

    def is_market_open(self) -> bool:
        if self.use_mcp:
            return asyncio.run(self._is_market_open_mcp())
        return bool(self._require_adapter().is_market_open())

    async def _is_market_open_mcp(self) -> bool:
        res = await self._call_tool_with_timeout("is_market_open")
        parsed = self._parse_tool_result(res)
        if isinstance(parsed, bool):
            return parsed
        if isinstance(parsed, str):
            return parsed.lower() == "true"
        return bool(parsed)

    def get_portfolio_history(
        self, period: str = "1M", timeframe: str = "1D"
    ) -> list[dict[str, object]]:
        if self.use_mcp:
            return asyncio.run(self._get_portfolio_history_mcp(period, timeframe))
        history = self._require_adapter().get_portfolio_history(period, timeframe)
        out: list[dict[str, object]] = []
        for p in history:
            if hasattr(p, "to_dict"):
                out.append(p.to_dict())
            elif isinstance(p, dict):
                out.append(cast(dict[str, object], p))
        return out

    async def _get_portfolio_history_mcp(
        self, period: str, timeframe: str
    ) -> list[dict[str, object]]:
        res = await self._call_tool_with_timeout(
            "get_portfolio_history",
            {"period": period, "timeframe": timeframe},
        )
        parsed = self._parse_tool_result(res) or []
        if not isinstance(parsed, list):
            return []
        return [cast(dict[str, object], item) for item in parsed if isinstance(item, dict)]


# Sync helper for state_reader
def read_broker_state(use_mcp: bool = False) -> dict[str, Any]:
    client = BrokerMCPClient(use_mcp=use_mcp)
    return client.get_status()
