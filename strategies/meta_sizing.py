"""Family cash clips for MetaStrategy (TR-META-SPLIT-CASH-1).

Mean-reversion buys take ``mr_cash_clip`` of *current* cash, sequentially, and
must clear two floors:

  1. at least ``min_shares`` shares (default 1: no sub-share dust)
  2. notional >= ``mr_min_ticket_frac`` of account equity

With the starting genome (clip 0.10, min ticket 0.05) that second floor is
equivalent to ``cash >= 0.50 * equity``. Momentum uses ``momentum_cash_clip``
of current cash and the share floor only; it may spend into the cash MR cannot
touch.

Sells pass through unchanged. Momentum buys are sized before MR buys so the
fisherman gets first claim on a bar where both fire.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, List, Optional, Sequence, Tuple

PORTFOLIO_KEY = "_portfolio"

FAMILY_MOMENTUM = "momentum"
FAMILY_MEAN_REVERSION = "mean_reversion"


def mr_cash_floor(mr_cash_clip: float, mr_min_ticket_frac: float) -> float:
    """Cash/equity ratio below which an MR buy fails the min-ticket test."""
    clip = float(mr_cash_clip)
    if clip <= 0:
        return 1.0
    return min(1.0, float(mr_min_ticket_frac) / clip)


def attach_portfolio(market_data: dict, cash: float, equity: float) -> dict:
    """Return a shallow copy of market_data with cash/equity attached."""
    out = dict(market_data)
    out[PORTFOLIO_KEY] = {"cash": float(cash), "equity": float(equity)}
    return out


def extract_portfolio(market_data: Optional[dict]) -> Tuple[Optional[float], Optional[float]]:
    """Read attached cash/equity. Missing or invalid → (None, None)."""
    if not isinstance(market_data, dict):
        return None, None
    raw = market_data.get(PORTFOLIO_KEY)
    if not isinstance(raw, dict):
        return None, None
    try:
        cash = float(raw.get("cash"))
        equity = float(raw.get("equity"))
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(cash) or not math.isfinite(equity) or equity <= 0:
        return None, None
    return cash, equity


def iter_symbol_items(market_data: dict) -> Iterable[Tuple[str, Any]]:
    """Yield (symbol, data) pairs, skipping bookkeeping keys."""
    for key, value in market_data.items():
        if str(key).startswith("_"):
            continue
        yield key, value


def family_of_signal(signal: Any) -> str:
    """Prefer an explicit stamp; fall back to reason heuristics."""
    stamped = str(getattr(signal, "strategy_family", "") or "").lower()
    if stamped in (FAMILY_MOMENTUM, FAMILY_MEAN_REVERSION):
        return stamped
    reason = str(getattr(signal, "reason", "") or "").lower()
    if "oversold" in reason or "rsi" in reason or "bb lower" in reason:
        return FAMILY_MEAN_REVERSION
    if "take profit" in reason or "stop loss" in reason:
        return FAMILY_MEAN_REVERSION
    if "momentum" in reason or "cross" in reason or "ma " in reason or "breakout" in reason:
        return FAMILY_MOMENTUM
    return stamped or "unknown"


def _whole_shares(notional: float, price: float, min_shares: float) -> float:
    if price <= 0 or notional <= 0:
        return 0.0
    raw = notional / price
    floor_n = max(1.0, float(min_shares))
    shares = math.floor(raw)
    if shares < floor_n:
        return 0.0
    return float(shares)


def apply_family_cash_clips(
    signals: Sequence[Any],
    *,
    cash: float,
    equity: float,
    mr_cash_clip: float = 0.10,
    momentum_cash_clip: float = 0.70,
    mr_min_ticket_frac: float = 0.05,
    min_shares: float = 1.0,
) -> List[Any]:
    """Size buy signals as whole shares from family clips; drop those that fail.

    Same-bar sells are credited to working cash before any buy is sized, matching
    live_executor (exits free cash first). Momentum buys are then sized, then MR.
    """
    working = float(cash)
    min_ticket = float(mr_min_ticket_frac) * float(equity)
    min_n = float(min_shares)

    sells: List[Any] = []
    mom_buys: List[Any] = []
    mr_buys: List[Any] = []
    other: List[Any] = []

    for sig in signals:
        action = getattr(sig, "action", "")
        if action == "sell":
            sells.append(sig)
            qty = float(getattr(sig, "quantity", 0.0) or 0.0)
            price = float(getattr(sig, "price", 0.0) or 0.0)
            if qty > 0 and price > 0:
                working += qty * price
            continue
        if action != "buy":
            other.append(sig)
            continue
        fam = family_of_signal(sig)
        if fam == FAMILY_MOMENTUM:
            mom_buys.append(sig)
        elif fam == FAMILY_MEAN_REVERSION:
            mr_buys.append(sig)
        else:
            other.append(sig)

    sized_buys: List[Any] = []

    def _size_buy(sig: Any, clip: float, require_min_ticket: bool) -> None:
        nonlocal working
        price = float(getattr(sig, "price", 0.0) or 0.0)
        if price <= 0 or working <= 0 or clip <= 0:
            return
        notional = clip * working
        if require_min_ticket and notional < min_ticket:
            return
        shares = _whole_shares(notional, price, min_n)
        if shares <= 0:
            return
        spend = shares * price
        if spend > working + 1e-9:
            return
        if require_min_ticket:
            floor = mr_cash_floor(clip, mr_min_ticket_frac)
            if (working - spend) / float(equity) < floor - 1e-12:
                return
        sig.quantity = shares
        sig.qty_is_shares = True
        if not getattr(sig, "strategy_family", None):
            sig.strategy_family = family_of_signal(sig)
        working -= spend
        sized_buys.append(sig)

    for sig in mom_buys:
        _size_buy(sig, float(momentum_cash_clip), require_min_ticket=False)
    for sig in mr_buys:
        _size_buy(sig, float(mr_cash_clip), require_min_ticket=True)

    return sells + sized_buys + other


def mark_to_market_equity(
    cash: float,
    positions: dict,
    market_data: dict,
) -> float:
    """Cash plus last price × qty for each open symbol in market_data."""
    equity = float(cash)
    for symbol, qty in (positions or {}).items():
        try:
            q = float(qty)
        except (TypeError, ValueError):
            continue
        if q == 0:
            continue
        data = market_data.get(symbol) if isinstance(market_data, dict) else None
        if not isinstance(data, dict):
            continue
        prices = data.get("prices") or []
        if not prices:
            continue
        try:
            equity += q * float(prices[-1])
        except (TypeError, ValueError):
            continue
    return equity
