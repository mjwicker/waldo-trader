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
) -> Optional[str]:
    """Write trade_log row + lifecycle audit for a submitted order.

    Returns trade_id if trade_log wrote, else None. Never raises.
    """
    if dry_run:
        return None

    side_l = side.lower()
    trade_id: Optional[str] = None

    try:
        hold = _infer_hold_type(side_l, reason, job)
        maturity = (datetime.now() + timedelta(days=7)).date().isoformat()
        if hold == HoldDurationType.FLASH:
            maturity = (datetime.now() + timedelta(days=1)).date().isoformat()
        elif hold == HoldDurationType.POSITION_BUILD:
            maturity = (datetime.now() + timedelta(days=28)).date().isoformat()

        csv_path = trade_csv or _DEFAULT_TRADE_CSV
        log = TradeLog(str(csv_path))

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
            if order_id:
                entry.adjustment_notes = f"order_id={order_id}"
            log.add(entry)
            trade_id = entry.trade_id
        else:
            # Close matching open position if present; else log a closed stub
            active = [t for t in log.trades if t.symbol == symbol and not t.exit_date]
            if active:
                t = active[-1]
                t.close_trade(float(price))
                if order_id:
                    t.adjustment_notes = (t.adjustment_notes + f" close_order={order_id}").strip()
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
                    adjustment_notes=f"order_id={order_id}" if order_id else "",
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
        try_append_lifecycle(
            action,
            {
                "symbol": symbol,
                "qty": float(qty),
                "price": float(price),
                "side": side_l,
                "order_id": order_id,
                "strategy": strategy,
                "reason": (reason or "")[:200],
                "trade_id": trade_id,
                "job": job,
            },
            job=job,
        )
    except Exception:
        pass

    return trade_id
