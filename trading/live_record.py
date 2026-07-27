"""Record live paper orders into trade_log + sparse HMAC audit.

Called from live_executor / weekly_rotation after a successful submit.
Never raises into the trading path.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

from trading.trade_log import TradeLog, TradeEntry, HoldDurationType

_REPO = Path(__file__).resolve().parent.parent
_DEFAULT_TRADE_CSV = _REPO / "data" / "trades.csv"


def _infer_hold_type(side: str, reason: str = "", job: str = "") -> HoldDurationType:
    r = (reason or "").lower()
    if "prune" in r or "risk" in r or "liquidate" in r:
        return HoldDurationType.FLASH
    if job == "weekly_rotation" or "rotation" in r:
        return HoldDurationType.POSITION_BUILD
    if "swing" in r:
        return HoldDurationType.SWING_TRADE
    if "news" in r or "event" in r:
        return HoldDurationType.NEWS_EVENT
    if side.lower() == "sell":
        return HoldDurationType.SWING_TRADE
    return HoldDurationType.SWING_TRADE


def _infer_regime(reason: str = "", strategy: str = "") -> str:
    s = (strategy or "").lower()
    r = (reason or "").lower()
    if "momentum" in s or "trend" in r:
        return "trend"
    if "mean" in s or "reversion" in r or "ranging" in r:
        return "mean_revert"
    return "unknown"


def resolve_is_partial(
    side: str,
    qty: float,
    held_qty: Optional[float] = None,
    is_partial: Optional[bool] = None,
) -> Optional[bool]:
    """True when a sell leaves residual held qty; None for buys / unknown held."""
    if is_partial is not None:
        return bool(is_partial)
    if str(side).lower() != "sell" or held_qty is None:
        return None
    try:
        return float(qty) < float(held_qty) - 1e-12
    except (TypeError, ValueError):
        return None


def record_live_order(
    *,
    side: str,
    symbol: str,
    qty: float,
    price: float,
    reason: str = "",
    strategy: str = "",
    order_id: str = "",
    job: str = "executor",
    dry_run: bool = False,
    trade_csv: Optional[Path] = None,
    held_qty: Optional[float] = None,
    phase: Optional[str] = None,
    is_partial: Optional[bool] = None,
) -> Optional[str]:
    """Write trade_log row + lifecycle audit for a submitted order.

    Returns trade_id if trade_log wrote, else None. Never raises.

    TR-PERF-LOG-1c: optional ``held_qty`` / ``is_partial`` (sell qty < held),
    and ``phase`` / ``order_id`` on the lifecycle payload for live forensics.
    """
    if dry_run:
        return None

    side_l = side.lower()
    trade_id: Optional[str] = None
    partial = resolve_is_partial(side_l, qty, held_qty, is_partial)
    qty_remaining: Optional[float] = None
    if partial is True and held_qty is not None:
        try:
            qty_remaining = max(0.0, float(held_qty) - float(qty))
        except (TypeError, ValueError):
            qty_remaining = None

    def _note_bits() -> str:
        bits = []
        if order_id:
            bits.append(f"order_id={order_id}")
        if phase:
            bits.append(f"phase={phase}")
        if partial is True:
            bits.append("is_partial=1")
            if qty_remaining is not None:
                bits.append(f"qty_remaining={qty_remaining:.6g}")
        elif partial is False and side_l == "sell":
            bits.append("is_partial=0")
        return " ".join(bits)

    try:
        hold = _infer_hold_type(side_l, reason, job)
        maturity = (datetime.now() + timedelta(days=7)).date().isoformat()
        if hold == HoldDurationType.FLASH:
            maturity = (datetime.now() + timedelta(days=1)).date().isoformat()
        elif hold == HoldDurationType.POSITION_BUILD:
            maturity = (datetime.now() + timedelta(days=28)).date().isoformat()

        csv_path = trade_csv or _DEFAULT_TRADE_CSV
        log = TradeLog(str(csv_path))
        note = _note_bits()

        if side_l == "buy":
            entry = TradeEntry(
                symbol=symbol,
                quantity=float(qty),
                entry_price=float(price),
                agent_reasoning=(reason or f"{job} buy")[:500],
                confidence=0.5,
                market_regime=_infer_regime(reason, strategy),
                hold_duration_type=hold,
                expected_maturity=maturity,
                maturity_reason="time-based",
            )
            if note:
                entry.adjustment_notes = note
            log.add(entry)
            trade_id = entry.trade_id
        else:
            # Close matching open position if present; else log a closed stub
            active = [t for t in log.trades if t.symbol == symbol and not t.exit_date]
            if active:
                t = active[-1]
                t.close_trade(float(price))
                extra = f" close {note}".strip() if note else ""
                if extra:
                    t.adjustment_notes = (t.adjustment_notes + extra).strip()
                log.update(
                    t.trade_id,
                    exit_price=t.exit_price,
                    exit_date=t.exit_date,
                    actual_outcome=t.actual_outcome,
                    outcome_percent=t.outcome_percent,
                    adjustment_notes=t.adjustment_notes,
                )
                trade_id = t.trade_id
            else:
                entry = TradeEntry(
                    symbol=symbol,
                    quantity=float(qty),
                    entry_price=float(price),
                    exit_price=float(price),
                    exit_date=datetime.now().isoformat(),
                    agent_reasoning=(reason or f"{job} sell")[:500],
                    confidence=0.5,
                    market_regime=_infer_regime(reason, strategy),
                    hold_duration_type=hold,
                    maturity_reason="exit-without-open-log",
                    adjustment_notes=note,
                )
                log.add(entry)
                trade_id = entry.trade_id
    except Exception as exc:
        try:
            from logging_utils import emit_event
            emit_event(
                "JOB_FAIL",
                job=job,
                severity="WARN",
                message=f"trade_log write failed: {exc}"[:400],
                symbol=symbol,
                error_class=type(exc).__name__,
            )
        except Exception:
            pass

    # Sparse HMAC audit
    try:
        from security.lifecycle import try_append_lifecycle
        action = "TRADE_OPENED" if side_l == "buy" else "TRADE_CLOSED"
        payload: Dict[str, Any] = {
            "symbol": symbol,
            "qty": float(qty),
            "price": float(price),
            "side": side_l,
            "order_id": order_id,
            "strategy": strategy,
            "reason": (reason or "")[:200],
            "trade_id": trade_id,
            "job": job,
        }
        if phase:
            payload["phase"] = phase
        if partial is not None:
            payload["is_partial"] = partial
        if qty_remaining is not None:
            payload["qty_remaining"] = qty_remaining
        if held_qty is not None:
            try:
                payload["held_qty"] = float(held_qty)
            except (TypeError, ValueError):
                pass
        try_append_lifecycle(action, payload, job=job)
    except Exception:
        pass

    return trade_id
