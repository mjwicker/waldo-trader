#!/usr/bin/env python3
"""Quick standalone test of the Alpaca adapter (no MCP dependency needed).

Run from WaldoTrader/:
    python -m broker_mcp.test_adapter

Uses the same config/alpaca.json as the rest of Trader.

Phase 1 weaknesses addressed:
- Proper logging (stdlib)
- Better error handling (raises instead of error dicts where appropriate)
- Lazy adapter in server
- ABC base introduced
- Enhanced config (env + legacy json)
- Tool metadata improved
"""

from broker_mcp.adapters.alpaca import AlpacaAdapter

def main():
    print("=== Generic Broker MCP Socket - Phase 1 Adapter Test ===")
    adapter = AlpacaAdapter()

    print("\n[account_info]")
    info = adapter.get_account_info()
    for k, v in info.items():
        print(f"  {k}: {v}")

    print("\n[positions] (count)")
    positions = adapter.get_positions()
    print(f"  count: {len(positions)}")
    for p in positions[:3]:  # show first few
        print(f"  {p['symbol']}: qty={p['qty']}, mv={p['market_value']}")

    print("\n[market_open]")
    print(f"  {adapter.is_market_open()}")

    print("\n[portfolio_history] (last 3)")
    hist = adapter.get_portfolio_history("1M", "1D")
    for entry in hist[-3:]:
        print(f"  {entry}")

    print("\nPhase 1 adapter test complete. (submit_market_order not called in this test)")
    print("To test the full MCP server, install 'mcp[cli]' and run:")
    print("  python -m broker_mcp.server")

if __name__ == "__main__":
    main()
