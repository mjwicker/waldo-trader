"""Deterministic Form-4 scouts (n=5 by default).

Each scout inspects the filings for one symbol and returns a ScoutVote.
No LLM calls — pure rules so consensus math is unit-testable.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Callable, List, Sequence

from .config import Form4ConsensusConfig
from .models import Form4Filing, ScoutVote

ScoutFn = Callable[[Sequence[Form4Filing], Form4ConsensusConfig], ScoutVote]


def _parse_date(s: str) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d")
    except ValueError:
        return None


def _is_purchase(code: str, config: Form4ConsensusConfig) -> bool:
    c = (code or "").strip().upper()
    for p in config.purchase_codes:
        if c == p.upper() or c.startswith("P"):
            return True
    return c == "P"


def _is_sale(code: str, config: Form4ConsensusConfig) -> bool:
    c = (code or "").strip().upper()
    for s in config.sale_codes:
        if c == s.upper():
            return True
    return c in ("S", "D")


def purchase_scout(filings: Sequence[Form4Filing], config: Form4ConsensusConfig) -> ScoutVote:
    """Yes if any open-market purchase exists; no if only sales / empty."""
    if not filings:
        return ScoutVote("purchase_scout", False, "no filings")
    purchases = [f for f in filings if _is_purchase(f.transaction_code, config)]
    sales = [f for f in filings if _is_sale(f.transaction_code, config)]
    if purchases:
        return ScoutVote(
            "purchase_scout",
            True,
            f"{len(purchases)} purchase(s) among {len(filings)} filing(s)",
        )
    if sales:
        return ScoutVote("purchase_scout", False, f"only sales ({len(sales)}) — no purchase")
    return ScoutVote("purchase_scout", False, "no purchase transaction codes")


def size_scout(filings: Sequence[Form4Filing], config: Form4ConsensusConfig) -> ScoutVote:
    """Yes if any purchase notional meets min_transaction_value."""
    threshold = config.min_transaction_value
    purchases = [f for f in filings if _is_purchase(f.transaction_code, config)]
    if not purchases:
        return ScoutVote("size_scout", False, "no purchases to size")
    best = max(purchases, key=lambda f: f.notional_value)
    if best.notional_value >= threshold:
        return ScoutVote(
            "size_scout",
            True,
            f"max purchase notional ${best.notional_value:,.0f} >= ${threshold:,.0f}",
        )
    return ScoutVote(
        "size_scout",
        False,
        f"max purchase notional ${best.notional_value:,.0f} < ${threshold:,.0f}",
    )


def role_scout(filings: Sequence[Form4Filing], config: Form4ConsensusConfig) -> ScoutVote:
    """Yes if an officer or 10% owner purchased (directors-only is weaker)."""
    _ = config
    purchases = [f for f in filings if _is_purchase(f.transaction_code, config)]
    if not purchases:
        return ScoutVote("role_scout", False, "no purchases")
    for f in purchases:
        rel = f.owner_relationship
        if rel in ("officer", "ten_percent_owner", "officer_director"):
            return ScoutVote("role_scout", True, f"{f.owner_name} relationship={rel}")
    return ScoutVote(
        "role_scout",
        False,
        "purchases present but no officer/10% owner",
    )


def cluster_scout(filings: Sequence[Form4Filing], config: Form4ConsensusConfig) -> ScoutVote:
    """Yes if >= min_cluster_insiders distinct buyers within cluster_window_days."""
    purchases = [f for f in filings if _is_purchase(f.transaction_code, config)]
    if not purchases:
        return ScoutVote("cluster_scout", False, "no purchases")

    # Group by date windows using latest purchase as anchor
    dated = [(f, _parse_date(f.transaction_date)) for f in purchases]
    dated = [(f, d) for f, d in dated if d is not None]
    if not dated:
        # No parseable dates — fall back to unique owners across all purchases
        owners = {f.owner_name for f in purchases}
        ok = len(owners) >= config.min_cluster_insiders
        return ScoutVote(
            "cluster_scout",
            ok,
            f"{len(owners)} unique buyer(s) (no dates); need {config.min_cluster_insiders}",
        )

    dated.sort(key=lambda x: x[1])
    window = timedelta(days=config.cluster_window_days)
    best_count = 0
    best_note = ""
    for i, (_, anchor) in enumerate(dated):
        owners = set()
        for f, d in dated:
            if abs((d - anchor).days) <= config.cluster_window_days:
                owners.add(f.owner_name)
        if len(owners) > best_count:
            best_count = len(owners)
            best_note = f"{best_count} unique buyers within {config.cluster_window_days}d of {anchor.date()}"
        # also check forward windows from each point
        owners_fwd = {f.owner_name for f, d in dated[i:] if d - anchor <= window}
        if len(owners_fwd) > best_count:
            best_count = len(owners_fwd)
            best_note = (
                f"{best_count} unique buyers in {config.cluster_window_days}d window "
                f"starting {anchor.date()}"
            )

    ok = best_count >= config.min_cluster_insiders
    return ScoutVote(
        "cluster_scout",
        ok,
        best_note or f"{best_count} unique buyers; need {config.min_cluster_insiders}",
    )


def non_plan_scout(filings: Sequence[Form4Filing], config: Form4ConsensusConfig) -> ScoutVote:
    """Yes if there is at least one non-10b5-1 purchase (discretionary buy)."""
    purchases = [f for f in filings if _is_purchase(f.transaction_code, config)]
    if not purchases:
        return ScoutVote("non_plan_scout", False, "no purchases")
    discretionary = [f for f in purchases if not f.is_10b5_1]
    if discretionary:
        return ScoutVote(
            "non_plan_scout",
            True,
            f"{len(discretionary)} discretionary (non-10b5-1) purchase(s)",
        )
    return ScoutVote("non_plan_scout", False, "all purchases tagged 10b5-1 plan")


# Default scout roster (n=5). Order is stable for audit readability.
DEFAULT_SCOUTS: List[tuple[str, ScoutFn]] = [
    ("purchase_scout", purchase_scout),
    ("size_scout", size_scout),
    ("role_scout", role_scout),
    ("cluster_scout", cluster_scout),
    ("non_plan_scout", non_plan_scout),
]


def run_scouts(
    filings: Sequence[Form4Filing],
    config: Form4ConsensusConfig,
    scouts: Sequence[tuple[str, ScoutFn]] | None = None,
) -> List[ScoutVote]:
    roster = list(scouts) if scouts is not None else list(DEFAULT_SCOUTS)
    return [fn(filings, config) for _, fn in roster]
