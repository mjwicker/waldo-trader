"""Trade profile summaries for research forensics and performance optimization.

Computes compact run-level metrics from a backtest `trades[]` list so keep/discard
index rows and offline audits do not require opening multi-MB JSON every time.

Works with legacy trade dicts (symbol/action/qty/price/timestamp/pnl/reason) and
enriched TR-PERF-LOG fields (is_partial, qty_remaining, exit_kind, strategy_family).
Hold lengths use FIFO lot matching when entry↔exit links are absent.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_logger = logging.getLogger("waldotrader.trade_profile")

# TR-RELIABILITY-CV-1 skip-gate. Same small-sample family as prepare.py's
# Sharpe floor: _MIN_SHARPE_NONZERO = 10. Windowed PF uses 10 non-empty
# finite-PF bins (1-2 bins must not bonus or discount). The daily-obs
# floor of 30 would make quarterly 5y books (~20 bins) always skip.
# Near-zero stdev is a numerical floor, not a performance filter: identical
# window PFs make mean/stdev explode. Hand-picked; not a scorer search.
_MIN_SNR_WINDOWS = 10
_MIN_PF_STDEV = 1e-6

_SKIP_NO_TRADES = "no_trades"
_SKIP_NO_FINITE_PF = "no_finite_window_pf"
_SKIP_TOO_FEW = "too_few_windows"
_SKIP_NEAR_ZERO_STDEV = "near_zero_stdev"
_SKIP_BAD_PATH = "unreadable_backtest_json"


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


def _trade_notional(t: Dict[str, Any]) -> float:
    try:
        qty = abs(float(t.get("quantity") or 0))
        price = abs(float(t.get("price") or 0))
    except (TypeError, ValueError):
        return 0.0
    return qty * price


def _trade_pnl(t: Dict[str, Any]) -> float:
    try:
        return float(t.get("pnl") or 0)
    except (TypeError, ValueError):
        return 0.0


def cost_stress(
    trades: Optional[Sequence[Dict[str, Any]]],
    *,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
    initial_capital: Optional[float] = None,
) -> Dict[str, Any]:
    """Offline cost stress: apply commission + slippage bps to every fill.

    No live / backtest path change — re-scores keep JSON ``trades[]`` only.

    Each side (buy and sell) pays ``notional * (commission_bps + slippage_bps) / 1e4``.
    Gross realized PnL is ``sum(trade.pnl)`` (sells usually carry the realized PnL;
    buys are typically 0). Net = gross − total friction.

    When ``initial_capital`` is set (>0), also report gross/net return as fractions
    of capital (same unit as keep JSON ``total_return`` when capital is the
    backtest starting equity).
    """
    trades_list: List[Dict[str, Any]] = list(trades or [])
    bps = float(commission_bps or 0.0) + float(slippage_bps or 0.0)
    rate = bps / 10_000.0

    n_fills = 0
    total_notional = 0.0
    total_friction = 0.0
    gross_pnl = 0.0
    for t in trades_list:
        notional = _trade_notional(t)
        if notional > 0:
            n_fills += 1
            total_notional += notional
            total_friction += notional * rate
        gross_pnl += _trade_pnl(t)

    net_pnl = gross_pnl - total_friction
    profile = compute_trade_profile(trades_list)
    n_trades = len(trades_list)

    out: Dict[str, Any] = {
        "commission_bps": float(commission_bps or 0.0),
        "slippage_bps": float(slippage_bps or 0.0),
        "combined_bps": bps,
        "n_fills": n_fills,
        "n_trades": n_trades,
        "total_notional": round(total_notional, 4),
        "total_friction": round(total_friction, 4),
        "gross_realized_pnl": round(gross_pnl, 4),
        "net_realized_pnl": round(net_pnl, 4),
        "friction_per_trade": (
            round(total_friction / n_trades, 4) if n_trades else None
        ),
        "n_buys": profile["n_buys"],
        "n_sells": profile["n_sells"],
        "n_partial_sells": profile["n_partial_sells"],
        "trades_per_year": profile["trades_per_year"],
    }

    if initial_capital is not None:
        try:
            cap = float(initial_capital)
        except (TypeError, ValueError):
            cap = 0.0
        if cap > 0:
            out["initial_capital"] = cap
            out["gross_return"] = round(gross_pnl / cap, 6)
            out["net_return"] = round(net_pnl / cap, 6)
            out["return_drag"] = round((gross_pnl - net_pnl) / cap, 6)
        else:
            out["initial_capital"] = None
            out["gross_return"] = None
            out["net_return"] = None
            out["return_drag"] = None
    else:
        out["initial_capital"] = None
        out["gross_return"] = None
        out["net_return"] = None
        out["return_drag"] = None

    return out


def compare_cost_stress(
    runs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Rank cost-stress rows and flag champion-vs-lower-trade inversion.

    Each item in ``runs`` must include at least:
      path, n_trades (or n_fills), net_realized_pnl
    Optional: label, gross_realized_pnl, net_return, trades_per_year.

    Returns ranking by net_realized_pnl (desc) plus whether the highest-trade
    run loses to a lower-trade run after costs (classic zero-cost overfitting).
    """
    if not runs:
        return {
            "ranking": [],
            "winner_path": None,
            "highest_trade_path": None,
            "cost_prefers_lower_trade": False,
            "note": "no runs",
        }

    def _net(r: Dict[str, Any]) -> float:
        try:
            return float(r.get("net_realized_pnl") or 0)
        except (TypeError, ValueError):
            return 0.0

    def _n(r: Dict[str, Any]) -> int:
        for k in ("n_trades", "num_trades", "n_fills"):
            if r.get(k) is not None:
                try:
                    return int(r[k])
                except (TypeError, ValueError):
                    pass
        return 0

    ranked = sorted(runs, key=_net, reverse=True)
    ranking = []
    for i, r in enumerate(ranked, 1):
        ranking.append(
            {
                "rank": i,
                "path": r.get("path"),
                "label": r.get("label"),
                "n_trades": _n(r),
                "gross_realized_pnl": r.get("gross_realized_pnl"),
                "net_realized_pnl": r.get("net_realized_pnl"),
                "net_return": r.get("net_return"),
                "trades_per_year": r.get("trades_per_year"),
            }
        )

    by_trades = sorted(runs, key=_n, reverse=True)
    high_trade = by_trades[0]
    winner = ranked[0]
    high_path = high_trade.get("path")
    win_path = winner.get("path")
    prefers_lower = (
        high_path is not None
        and win_path is not None
        and high_path != win_path
        and _n(winner) < _n(high_trade)
    )

    note = (
        "After costs, a lower-trade run beats the highest-trade run — "
        "zero-cost champion may be overfit to churn."
        if prefers_lower
        else "Highest-trade run remains best after costs (or only one run)."
    )

    return {
        "ranking": ranking,
        "winner_path": win_path,
        "highest_trade_path": high_path,
        "cost_prefers_lower_trade": prefers_lower,
        "note": note,
    }


def _normalize_snr_grain(grain: str) -> str:
    g = (grain or "").strip().lower()
    if g in ("month", "monthly"):
        return "monthly"
    if g in ("quarter", "quarterly"):
        return "quarterly"
    raise ValueError(f"unsupported SNR grain {grain!r}")


def _window_key(ts: datetime, grain: str) -> Tuple[int, int]:
    if grain == "monthly":
        return (ts.year, ts.month)
    return (ts.year, (ts.month - 1) // 3 + 1)


def _window_profit_factor(pnls: Sequence[float]) -> Optional[float]:
    """Finite PF for one window. None when empty, all-zero, or zero-loss (+inf)."""
    wins = 0.0
    losses = 0.0
    for p in pnls:
        if p > 0:
            wins += p
        else:
            losses += abs(p)
    if losses > 0.0:
        pf = wins / losses
        if math.isfinite(pf):
            return float(pf)
        return None
    # wins>0 and losses==0 is +inf; both zero is empty. Skip both.
    return None


def _snr_skip(grain: str, reason: str, n_windows: int = 0) -> Dict[str, Any]:
    return {
        "grain": grain,
        "snr": None,
        "mean_pf": None,
        "stdev_pf": None,
        "n_windows": n_windows,
        "skipped": True,
        "skip_reason": reason,
    }


def windowed_profit_factors(
    trades: Optional[Sequence[Dict[str, Any]]],
    grain: str = "month",
) -> List[float]:
    """Finite profit-factor per non-empty window.

    Empty calendar bins are omitted (not filled with 0). A window with only
    winning trades (PF +inf) is omitted so it cannot explode the SNR mean.
    """
    grain_n = _normalize_snr_grain(grain)
    grouped: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for t in trades or []:
        ts = _parse_ts(t.get("timestamp"))
        if ts is None:
            continue
        grouped[_window_key(ts, grain_n)].append(_trade_pnl(t))
    pfs: List[float] = []
    for pnls in grouped.values():
        pf = _window_profit_factor(pnls)
        if pf is not None:
            pfs.append(pf)
    return pfs


def compute_windowed_pf_snr(
    trades: Optional[Sequence[Dict[str, Any]]],
    grain: str = "month",
) -> Dict[str, Any]:
    """Windowed profit-factor signal-to-noise: mean(PF) / stdev(PF).

    Skip (snr=None, no bonus, no discount) when there are fewer than
    ``_MIN_SNR_WINDOWS`` finite non-empty windows, or when stdev is near
    zero. Does not resurrect ``trade_rate / sigma(profit)``.
    """
    grain_n = _normalize_snr_grain(grain)
    trades_list: List[Dict[str, Any]] = list(trades or [])
    if not trades_list:
        return _snr_skip(grain_n, _SKIP_NO_TRADES, 0)

    pfs = windowed_profit_factors(trades_list, grain_n)
    n = len(pfs)
    if n == 0:
        return _snr_skip(grain_n, _SKIP_NO_FINITE_PF, 0)
    if n < _MIN_SNR_WINDOWS:
        return _snr_skip(grain_n, _SKIP_TOO_FEW, n)
    try:
        mean_pf = float(statistics.mean(pfs))
        stdev_pf = float(statistics.stdev(pfs))
    except statistics.StatisticsError:
        return _snr_skip(grain_n, _SKIP_TOO_FEW, n)
    if not math.isfinite(mean_pf) or not math.isfinite(stdev_pf):
        return _snr_skip(grain_n, _SKIP_NEAR_ZERO_STDEV, n)
    if stdev_pf < _MIN_PF_STDEV:
        return _snr_skip(grain_n, _SKIP_NEAR_ZERO_STDEV, n)
    snr = mean_pf / stdev_pf
    if not math.isfinite(snr):
        return _snr_skip(grain_n, _SKIP_NEAR_ZERO_STDEV, n)
    return {
        "grain": grain_n,
        "snr": float(snr),
        "mean_pf": float(mean_pf),
        "stdev_pf": float(stdev_pf),
        "n_windows": n,
        "skipped": False,
        "skip_reason": None,
    }


def compute_windowed_pf_snr_both(
    trades: Optional[Sequence[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Monthly and quarterly windowed-PF SNR. Combo into composite is still open."""
    return {
        "monthly": compute_windowed_pf_snr(trades, "month"),
        "quarterly": compute_windowed_pf_snr(trades, "quarter"),
    }


def load_trades_from_backtest_json(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read ``trades[]`` from a full ``backtest_*.json``. Compact index has none."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        _logger.error("Failed to read backtest JSON %s", path, exc_info=True)
        return []
    if not isinstance(data, dict):
        _logger.error("Backtest JSON %s is not an object", path)
        return []
    trades = data.get("trades")
    if not isinstance(trades, list):
        return []
    return [t for t in trades if isinstance(t, dict)]


def compute_windowed_pf_snr_from_backtest_json(
    path: Union[str, Path],
) -> Dict[str, Any]:
    """Windowed-PF SNR from a full keep JSON. Compact index/result rows cannot."""
    try:
        trades = load_trades_from_backtest_json(path)
    except Exception:
        _logger.error("Windowed PF SNR failed for %s", path, exc_info=True)
        return {
            "monthly": _snr_skip("monthly", _SKIP_BAD_PATH, 0),
            "quarterly": _snr_skip("quarterly", _SKIP_BAD_PATH, 0),
            "path": str(path),
        }
    both = compute_windowed_pf_snr_both(trades)
    both["path"] = str(path)
    return both
