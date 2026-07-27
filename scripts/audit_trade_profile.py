#!/usr/bin/env python3
"""Offline trade-profile audit for research backtest JSON files.

Usage:
    python scripts/audit_trade_profile.py results/backtest_*.json
    python scripts/audit_trade_profile.py results/backtest_20260722_portfolio_meta_*.json

    # TR-PERF-LOG-1d — cost stress (no live path change)
    python scripts/audit_trade_profile.py results/backtest_*.json \\
        --commission-bps 10 --slippage-bps 5
    python scripts/audit_trade_profile.py champ.json low_trade.json \\
        --commission-bps 10 --slippage-bps 5 --compare

Prints n_buys / n_sells / partials / median hold / bounce rates and top symbols.
With bps flags, also prints friction-adjusted PnL and optional multi-run ranking.
Works on legacy trades[] (no is_partial) via FIFO hold inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Repo root on path when invoked as scripts/audit_trade_profile.py
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from research.trade_profile import (  # noqa: E402
    compare_cost_stress,
    compute_trade_profile,
    cost_stress,
)


def _load_payload(path: Path) -> Tuple[list, Dict[str, Any]]:
    """Return (trades, meta scalars from keep JSON)."""
    data = json.loads(path.read_text())
    trades = data.get("trades")
    if trades is None and isinstance(data.get("result"), dict):
        nested = data["result"]
        trades = nested.get("trades")
        meta_src = nested
    else:
        meta_src = data
    meta = {
        "capital": meta_src.get("capital"),
        "total_return": meta_src.get("total_return"),
        "num_trades": meta_src.get("num_trades"),
        "composite_score": meta_src.get("composite_score"),
        "sharpe": meta_src.get("sharpe"),
        "status": meta_src.get("status"),
        "run_id": meta_src.get("run_id"),
        "strategy": meta_src.get("strategy"),
    }
    return list(trades or []), meta


def _resolve_capital(
    meta: Dict[str, Any],
    cli_capital: Optional[float],
) -> Optional[float]:
    if cli_capital is not None:
        return float(cli_capital)
    cap = meta.get("capital")
    if cap is None:
        return None
    try:
        return float(cap)
    except (TypeError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit trade_profile for backtest JSON(s); optional cost stress (1d)"
    )
    parser.add_argument("paths", nargs="+", help="Path(s) to backtest_*.json")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one JSON object per file (machine-readable)",
    )
    parser.add_argument(
        "--commission-bps",
        type=float,
        default=0.0,
        help="Commission in basis points per fill side (TR-PERF-LOG-1d)",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=0.0,
        help="Slippage in basis points per fill side (TR-PERF-LOG-1d)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=None,
        help="Override initial capital for return drag (else JSON capital field)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help=(
            "With 2+ files and cost bps: rank by net PnL and flag if a lower-trade "
            "run beats the highest-trade run after costs"
        ),
    )
    args = parser.parse_args(argv)

    want_cost = (
        float(args.commission_bps or 0) != 0.0
        or float(args.slippage_bps or 0) != 0.0
        or args.compare
    )

    rc = 0
    cost_rows: List[Dict[str, Any]] = []

    for raw in args.paths:
        path = Path(raw)
        if not path.is_file():
            print(f"MISSING: {path}", file=sys.stderr)
            rc = 1
            continue
        try:
            trades, meta = _load_payload(path)
            profile = compute_trade_profile(trades)
        except Exception as e:
            print(f"ERROR: {path}: {e}", file=sys.stderr)
            rc = 1
            continue

        cost: Optional[Dict[str, Any]] = None
        if want_cost:
            capital = _resolve_capital(meta, args.capital)
            cost = cost_stress(
                trades,
                commission_bps=args.commission_bps,
                slippage_bps=args.slippage_bps,
                initial_capital=capital,
            )
            cost_rows.append(
                {
                    "path": str(path),
                    "label": meta.get("run_id") or path.name,
                    **cost,
                }
            )

        if args.json:
            out: Dict[str, Any] = {
                "path": str(path),
                "n_trades": len(trades),
                **profile,
            }
            if meta.get("composite_score") is not None:
                out["composite_score"] = meta["composite_score"]
            if meta.get("total_return") is not None:
                out["file_total_return"] = meta["total_return"]
            if cost is not None:
                out["cost_stress"] = cost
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
            if cost is not None:
                print("  -- cost stress --")
                for k in (
                    "commission_bps",
                    "slippage_bps",
                    "combined_bps",
                    "total_notional",
                    "total_friction",
                    "gross_realized_pnl",
                    "net_realized_pnl",
                    "friction_per_trade",
                    "initial_capital",
                    "gross_return",
                    "net_return",
                    "return_drag",
                ):
                    print(f"  {k}: {cost.get(k)}")
            print()

    if args.compare and cost_rows:
        cmp = compare_cost_stress(cost_rows)
        if args.json:
            print(json.dumps({"compare": cmp}, indent=2))
        else:
            print("=== cost stress compare ===")
            for row in cmp["ranking"]:
                print(
                    f"  #{row['rank']}  n_trades={row['n_trades']}  "
                    f"net_pnl={row['net_realized_pnl']}  "
                    f"gross_pnl={row['gross_realized_pnl']}  "
                    f"{Path(str(row['path'])).name}"
                )
            print(f"  winner_path: {cmp['winner_path']}")
            print(f"  highest_trade_path: {cmp['highest_trade_path']}")
            print(f"  cost_prefers_lower_trade: {cmp['cost_prefers_lower_trade']}")
            print(f"  note: {cmp['note']}")
            print()
    elif args.compare and not cost_rows:
        print(
            "COMPARE: no successful cost-stress rows (need readable keep JSON paths)",
            file=sys.stderr,
        )
        rc = 1

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
