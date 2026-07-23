"""Trade profile summaries for research forensics and performance optimization.

Computes compact run-level metrics from a backtest `trades[]` list so keep/discard
index rows and offline audits do not require opening multi-MB JSON every time.

Works with legacy trade dicts (symbol/action/qty/price/timestamp/pnl/reason) and
enriched TR-PERF-LOG fields (is_partial, qty_remaining, exit_kind, strategy_family).
Hold lengths use FIFO lot matching when entry↔exit links are absent.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def _parse_ts(ts: Any) -> Optional[datetime]:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts
    s = str(ts).strip()
    if not s:
        return None
    try:
        # Handle trailing Z
        if s.endswith("Z"):
            s = s[:-1]
        return datetime.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def compute_trade_profile(
    trades: Optional[Sequence[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build a trade_profile dict from backtest trade records.

    Returns keys used by research_loop index rows and audit_trade_profile.py:
      n_buys, n_sells, n_partial_sells,
      median_hold_days, pct_holds_lt_2d, pct_holds_lt_5d,
      trades_per_year, trades_per_symbol_per_year_mean/max,
      top_symbols_by_trades, span_years, n_hold_samples
    """
    trades_list: List[Dict[str, Any]] = list(trades or [])
    empty: Dict[str, Any] = {
        "n_buys": 0,
        "n_sells": 0,
        "n_partial_sells": 0,
        "median_hold_days": None,
        "pct_holds_lt_2d": None,
        "pct_holds_lt_5d": None,
        "trades_per_year": None,
        "trades_per_symbol_per_year_mean": None,
        "trades_per_symbol_per_year_max": None,
        "top_symbols_by_trades": [],
        "span_years": None,
        "n_hold_samples": 0,
    }
    if not trades_list:
        return empty

    n_buys = sum(1 for t in trades_list if t.get("action") == "buy")
    n_sells = sum(1 for t in trades_list if t.get("action") == "sell")

    n_partial = 0
    for t in trades_list:
        if t.get("action") != "sell":
            continue
        if t.get("is_partial") is True:
            n_partial += 1
        elif t.get("is_partial") is False:
            continue
        elif t.get("qty_remaining") is not None:
            try:
                if float(t.get("qty_remaining") or 0) > 1e-12:
                    n_partial += 1
            except (TypeError, ValueError):
                pass

    # FIFO hold samples (days from buy lot to sell consume)
    open_lots: Dict[str, List[List[Union[datetime, float]]]] = defaultdict(list)
    hold_days: List[float] = []

    for t in trades_list:
        sym = str(t.get("symbol") or "")
        action = t.get("action")
        ts = _parse_ts(t.get("timestamp"))
        try:
            qty = float(t.get("quantity") or 0)
        except (TypeError, ValueError):
            qty = 0.0
        if action == "buy" and ts is not None and qty > 0:
            open_lots[sym].append([ts, qty])
        elif action == "sell" and ts is not None and qty > 0:
            remaining = qty
            while remaining > 1e-12 and open_lots[sym]:
                lot_ts, lot_qty = open_lots[sym][0]
                assert isinstance(lot_ts, datetime)
                take = min(remaining, float(lot_qty))
                days = (ts - lot_ts).total_seconds() / 86400.0
                hold_days.append(days)
                new_lot_qty = float(lot_qty) - take
                remaining -= take
                if new_lot_qty <= 1e-12:
                    open_lots[sym].pop(0)
                else:
                    open_lots[sym][0][1] = new_lot_qty

    median_hold: Optional[float] = (
        float(statistics.median(hold_days)) if hold_days else None
    )
    pct_lt_2: Optional[float] = (
        sum(1 for d in hold_days if d < 2.0) / len(hold_days) if hold_days else None
    )
    pct_lt_5: Optional[float] = (
        sum(1 for d in hold_days if d < 5.0) / len(hold_days) if hold_days else None
    )

    tss = [t for t in (_parse_ts(x.get("timestamp")) for x in trades_list) if t is not None]
    span_years: Optional[float] = None
    if len(tss) >= 2:
        span_days = (max(tss) - min(tss)).total_seconds() / 86400.0
        span_years = max(span_days / 365.25, 1.0 / 365.25)

    n_all = len(trades_list)
    trades_per_year: Optional[float] = (
        n_all / span_years if span_years else None
    )

    by_sym: Dict[str, int] = defaultdict(int)
    for t in trades_list:
        by_sym[str(t.get("symbol") or "?")] += 1

    per_sym_yr: List[float] = []
    if span_years:
        for c in by_sym.values():
            per_sym_yr.append(c / span_years)

    top: List[Tuple[str, int]] = sorted(by_sym.items(), key=lambda x: -x[1])[:5]

    def _round_opt(v: Optional[float], nd: int) -> Optional[float]:
        return round(v, nd) if v is not None else None

    return {
        "n_buys": n_buys,
        "n_sells": n_sells,
        "n_partial_sells": n_partial,
        "median_hold_days": _round_opt(median_hold, 3),
        "pct_holds_lt_2d": _round_opt(pct_lt_2, 4),
        "pct_holds_lt_5d": _round_opt(pct_lt_5, 4),
        "trades_per_year": _round_opt(trades_per_year, 2),
        "trades_per_symbol_per_year_mean": (
            round(sum(per_sym_yr) / len(per_sym_yr), 2) if per_sym_yr else None
        ),
        "trades_per_symbol_per_year_max": (
            round(max(per_sym_yr), 2) if per_sym_yr else None
        ),
        "top_symbols_by_trades": [{"symbol": s, "n": n} for s, n in top],
        "span_years": _round_opt(span_years, 3),
        "n_hold_samples": len(hold_days),
    }
