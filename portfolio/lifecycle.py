"""
Layer A lifecycle helpers — pure functions for partial fills, multi-buy ranking,
and sell-first session order planning.

Used by live_executor (3×/day tactical path). Unit-testable without Alpaca.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeVar

T = TypeVar("T")

# Treat near-full sell intent as full close (float dust from dollar→share math).
_FULL_CLOSE_EPS = 1e-6


def resolve_sell_quantity(
    signal_quantity: Optional[float],
    held_quantity: float,
) -> float:
    """
    Resolve how many shares to sell given a strategy signal and held size.

    Layer A rules (backward compatible):
      - If signal_quantity is None, 0, negative, NaN, or non-finite → full close.
      - If signal_quantity >= held_quantity (or within eps of held) → full close.
      - If 0 < signal_quantity < held_quantity → partial trim.

    Returns 0.0 when nothing is held (caller should skip).
    """
    held = float(held_quantity or 0.0)
    if held <= 0:
        return 0.0

    if signal_quantity is None:
        return held

    try:
        qty = float(signal_quantity)
    except (TypeError, ValueError):
        return held

    # NaN / ±inf → full close (NaN comparisons are always False)
    if not math.isfinite(qty):
        return held

    if qty <= 0 or qty >= held or (held - qty) < _FULL_CLOSE_EPS:
        return held
    return qty


def rank_buy_signals(
    buy_signals: Sequence[T],
    trend_scores: Mapping[str, float],
    *,
    symbol_attr: str = "symbol",
) -> List[T]:
    """
    Sort buy signals by trend score descending (highest first), then symbol.

    Symbols missing from trend_scores sort last (score = -inf).
    Does **not** strip to one buy — PortfolioManager x*y/z sizes across all.
    """
    scores = trend_scores or {}

    def _symbol(sig: T) -> str:
        if isinstance(sig, Mapping):
            return str(sig.get("symbol", ""))
        return str(getattr(sig, symbol_attr, ""))

    def _key(sig: T) -> tuple:
        symbol = _symbol(sig)
        score = scores.get(symbol, float("-inf"))
        return (-score, symbol)

    return sorted(buy_signals, key=_key)


def _signal_strength(sig: Any) -> Optional[float]:
    """Extract optional strength ∈ (0, 1] from a TradeSignal or mapping."""
    raw = (
        sig.get("strength") if isinstance(sig, Mapping)
        else getattr(sig, "strength", None)
    )
    if raw is None:
        return None
    try:
        s = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(s):
        return None
    return s


def plan_session_orders(
    buy_signals: Sequence[Any],
    sell_signals: Sequence[Any],
    current_positions: Mapping[str, float],
    settled_cash: float,
    compute_position_size: Callable[[float, int, float, bool], float],
    is_fractionable: Optional[Callable[[str], bool]] = None,
    *,
    credit_sell_proceeds: bool = True,
    min_strength: float = 0.1,
) -> List[Dict[str, Any]]:
    """
    Build Layer A order plan: **sells first**, then buys sized on updated cash.

    Each row: ``{symbol, action, qty, price, reason, cash_after, strength?}``.
    Skipped legs (no position / qty too small) are omitted.

    Strength (T-MR-3):
      - Sell with strength set → shares = strength * held (then resolve_sell_quantity).
      - Buy with strength set → base_slot * clipped strength (None → 1.0).
      - Sell without strength uses quantity rules as before.

    When ``credit_sell_proceeds`` is True, each sell notional (qty * price) is
    added to ``settled_cash`` before buy sizing so same-session exits can fund
    new entries (approximate; cash-account T+1 may lag in live).
    """
    cash = float(settled_cash or 0.0)
    planned: List[Dict[str, Any]] = []
    floor = max(0.0, float(min_strength or 0.0))

    for sig in sell_signals:
        symbol = getattr(sig, "symbol", None) or (sig.get("symbol") if isinstance(sig, Mapping) else None)
        if not symbol:
            continue
        held = float(current_positions.get(symbol, 0) or 0)
        strength = _signal_strength(sig)
        sig_qty = (
            sig.get("quantity") if isinstance(sig, Mapping)
            else getattr(sig, "quantity", None)
        )
        if strength is not None:
            s = max(floor, min(1.0, strength))
            # strength * held → share intent; resolve_sell_quantity handles full close
            sig_qty = s * held
        qty = resolve_sell_quantity(sig_qty, held)
        if qty <= 0:
            continue
        price = float(
            sig.get("price", 0) if isinstance(sig, Mapping)
            else getattr(sig, "price", 0) or 0
        )
        reason = (
            sig.get("reason", "") if isinstance(sig, Mapping)
            else getattr(sig, "reason", "")
        )
        if credit_sell_proceeds and price > 0:
            cash += qty * price
        row = {
            "symbol": str(symbol),
            "action": "sell",
            "qty": qty,
            "price": price,
            "reason": reason,
            "cash_after": cash,
        }
        if strength is not None:
            row["strength"] = max(floor, min(1.0, strength))
        planned.append(row)

    buy_list = list(buy_signals)
    n_buys = len(buy_list)
    for sig in buy_list:
        symbol = getattr(sig, "symbol", None) or (sig.get("symbol") if isinstance(sig, Mapping) else None)
        if not symbol:
            continue
        price = float(
            sig.get("price", 0) if isinstance(sig, Mapping)
            else getattr(sig, "price", 0) or 0
        )
        if price <= 0 or n_buys <= 0:
            continue
        fractionable = True
        if is_fractionable is not None:
            fractionable = bool(is_fractionable(str(symbol)))
        base = compute_position_size(cash, n_buys, price, fractionable)
        strength = _signal_strength(sig)
        if strength is None:
            s = 1.0
        else:
            s = max(floor, min(1.0, strength))
        qty = base * s
        if qty < 0.001:
            continue
        reason = (
            sig.get("reason", "") if isinstance(sig, Mapping)
            else getattr(sig, "reason", "")
        )
        row = {
            "symbol": str(symbol),
            "action": "buy",
            "qty": qty,
            "price": price,
            "reason": reason,
            "cash_after": cash,
            "n_signals": n_buys,
            "strength": s,
        }
        planned.append(row)

    return planned
