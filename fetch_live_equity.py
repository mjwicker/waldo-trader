#!/usr/bin/env python3
"""
Fetch live paper account equity history from Alpaca and save to
waldotrader_data/live_equity.json for the Command Center chart.

Run manually or add to cron alongside the executor:
  python fetch_live_equity.py          # last 1 month (default)
  python fetch_live_equity.py --period all  # full account history

The Command Center indexer reads waldotrader_data/live_equity.json and
overlays the live series against the backtest projection on the Trader tab.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).parent / "waldotrader_data" / "live_equity.json"


def fetch_and_save(period: str = "all", client=None) -> None:
    """Fetch portfolio equity history and write to live_equity.json.

    Accepts an already-connected AlpacaPaperClient to avoid a second auth
    round-trip when called from live_executor.py at close phase.
    """
    if client is None:
        from alpaca_client import AlpacaPaperClient
        client = AlpacaPaperClient()
        if not client.client:
            print("[fetch_live_equity] Not connected — skipping.")
            return

    print(f"[fetch_live_equity] Fetching portfolio history (period={period})…")
    series = client.get_portfolio_history(period=period, timeframe="1D")

    if not series:
        print("[fetch_live_equity] No data returned.")
        return

    # Drop leading zeroes — Alpaca pads the series with 0.0 before the
    # account was funded. Find the first non-zero equity point.
    first_real = next((i for i, p in enumerate(series) if p["value"] > 0), 0)
    series = series[first_real:]

    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "period": period,
        "equity_series": series,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"[fetch_live_equity] Saved {len(series)} data points → {OUT}")
    if series:
        print(f"  Range: {series[0]['date']} ${series[0]['value']:,.2f}"
              f" → {series[-1]['date']} ${series[-1]['value']:,.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", default="all",
                        help="Alpaca period: 1M, 3M, 6M, 1A, all (default: all)")
    args = parser.parse_args()
    fetch_and_save(period=args.period)


if __name__ == "__main__":
    main()
