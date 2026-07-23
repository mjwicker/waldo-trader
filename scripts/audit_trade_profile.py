#!/usr/bin/env python3
"""Offline trade-profile audit for research backtest JSON files.

Usage:
    python scripts/audit_trade_profile.py results/backtest_*.json
    python scripts/audit_trade_profile.py results/backtest_20260722_portfolio_meta_*.json

Prints n_buys / n_sells / partials / median hold / bounce rates and top symbols.
Works on legacy trades[] (no is_partial) via FIFO hold inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Repo root on path when invoked as scripts/audit_trade_profile.py
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from research.trade_profile import compute_trade_profile  # noqa: E402


def _load_trades(path: Path) -> list:
    data = json.loads(path.read_text())
    trades = data.get("trades")
    if trades is None and isinstance(data.get("result"), dict):
        trades = data["result"].get("trades")
    return list(trades or [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit trade_profile for backtest JSON(s)")
    parser.add_argument("paths", nargs="+", help="Path(s) to backtest_*.json")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one JSON object per file (machine-readable)",
    )
    args = parser.parse_args(argv)

    rc = 0
    for raw in args.paths:
        path = Path(raw)
        if not path.is_file():
            print(f"MISSING: {path}", file=sys.stderr)
            rc = 1
            continue
        try:
            trades = _load_trades(path)
            profile = compute_trade_profile(trades)
        except Exception as e:
            print(f"ERROR: {path}: {e}", file=sys.stderr)
            rc = 1
            continue

        if args.json:
            out = {"path": str(path), "n_trades": len(trades), **profile}
            print(json.dumps(out, indent=2))
        else:
            print(f"=== {path.name}  (n_trades={len(trades)}) ===")
            for k in (
                "n_buys",
                "n_sells",
                "n_partial_sells",
                "median_hold_days",
                "pct_holds_lt_2d",
                "pct_holds_lt_5d",
                "trades_per_year",
                "trades_per_symbol_per_year_mean",
                "trades_per_symbol_per_year_max",
                "span_years",
                "n_hold_samples",
            ):
                print(f"  {k}: {profile.get(k)}")
            top = profile.get("top_symbols_by_trades") or []
            if top:
                print("  top_symbols_by_trades:")
                for row in top:
                    print(f"    {row['symbol']}: {row['n']}")
            print()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
