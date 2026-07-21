# Generic Broker MCP Socket (Phase 1 MVP)

Unified MCP server exposing normalized brokerage tools.

**Current status**: Alpaca paper trading only. Uses the same `config/alpaca.json` as the rest of WaldoTrader.

## Quick Start (standalone)

```bash
# From the WaldoTrader directory (after installing deps)
# Dry check (no credentials, no stdio hang):
python -m broker_mcp.server --help
python -m broker_mcp.server --list-tools

# MCP stdio server (for a real client):
python -m broker_mcp.server
```

The server speaks MCP over stdio. Connect it from Claude Desktop, Cursor, VS Code + Copilot, or the MCP Inspector.

### Phase 1 acceptance checklist

- [x] `python -m broker_mcp.server --help` works (does not start stdio server)
- [x] At least one tool callable in test/mock mode (`broker_mcp/tests`)
- [x] This README has MCP client config snippet (below)
- [x] No live secrets committed under `broker_mcp/`

### Claude Desktop example config

Add to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "broker-mcp": {
      "command": "python",
      "args": ["-m", "broker_mcp.server"],
      "cwd": "/path/to/WaldoTrader",
      "env": {
        "ALPACA_API_KEY": "your_paper_key",
        "ALPACA_SECRET_KEY": "your_paper_secret"
      }
    }
  }
}
```

The adapter will also automatically use `config/alpaca.json` if present.

## Available Tools (Phase 1)

- `get_account_info`
- `get_positions`
- `submit_market_order(symbol, qty, side, time_in_force="day")`
- `is_market_open`
- `get_portfolio_history(period="1M", timeframe="1D")`

All responses are normalized dicts/lists.

## Testing locally

You can use the MCP Inspector or a tiny Python client:

```python
# quick_test.py (run after `pip install "mcp[cli]"`)
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import asyncio

async def main():
    params = StdioServerParameters(command="python", args=["-m", "broker_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print([t.name for t in tools.tools])
            result = await session.call_tool("get_account_info")
            print(result.content)

if __name__ == "__main__":
    asyncio.run(main())
```

## Current Status (Phases 2 + 3 complete per plan)

- BrokerAdapter ABC (base.py)
- Normalized response models (models.py)
- Config model with named brokers + toolsets (config.py)
- MCP server with lazy/dynamic adapter selection and toolset filtering
- BrokerMCPClient (client.py) supporting direct (preferred) and full MCP paths
- Integrated into state_reader.py via BROKER_DATA_PATH=mcp (backward compatible)

## Housekeeping completed
- Client robustness (better parsing, context management, error handling)
- Unit tests for client + adapter
- mcp dependency declared in pyproject.toml
- Updated Trader CLAUDE.md and docs

## Phase 4 (Security / WaldoAI Reuse) - starting notes
- Broker credentials are passed only via environment variables at launch time (never in manifests or code) to respect Zero Access.
- The broker-mcp server can be registered as a standard MCP server via WaldoAI's T-MCP adapter + user gate (T-SELF-2).

Example launch command for mcp adapter registration (env keys only):
    python -m broker_mcp.server

(When registering, provide ALPACA_API_KEY and ALPACA_SECRET_KEY in the env block of the MCP server spec. The server must be approved through the human gate before its tools become available to agents.)

See architecture.md (T-MCP-DESIGN-1) and self-improvement-gate.md for the registration flow.

## Dependencies

Requires:
- alpaca-py (already in Trader)
- mcp (FastMCP) — `pip install "mcp[cli]"` or add to your environment

**Paper trading only in Phase 1.**
