"""k-of-n consensus over scout votes for Form-4 signals."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

from .config import Form4ConsensusConfig, DEFAULT_CONFIG
from .models import ConsensusDecision, Form4Filing
from .scouts import DEFAULT_SCOUTS, ScoutFn, run_scouts


def evaluate_symbol(
    symbol: str,
    filings: Sequence[Form4Filing],
    config: Form4ConsensusConfig | None = None,
    scouts: Sequence[tuple[str, ScoutFn]] | None = None,
) -> ConsensusDecision:
    """Run scouts on one symbol's filings and apply k-of-n threshold."""
    cfg = config or DEFAULT_CONFIG
    sym = symbol.strip().upper()
    relevant = [f for f in filings if f.symbol.upper() == sym]

    if not relevant:
        return ConsensusDecision(
            symbol=sym,
            approved=False,
            yes_votes=0,
            total_votes=0,
            k=cfg.k,
            votes=[],
            filings_considered=0,
            note="no filings for symbol",
        )

    votes = run_scouts(relevant, cfg, scouts=scouts)
    yes = sum(1 for v in votes if v.yes)
    total = len(votes)
    approved = yes >= cfg.k
    return ConsensusDecision(
        symbol=sym,
        approved=approved,
        yes_votes=yes,
        total_votes=total,
        k=cfg.k,
        votes=votes,
        filings_considered=len(relevant),
        note=f"{yes}-of-{total} (need {cfg.k})",
    )


def run_consensus(
    filings: Sequence[Form4Filing],
    config: Form4ConsensusConfig | None = None,
    symbols: Sequence[str] | None = None,
    scouts: Sequence[tuple[str, ScoutFn]] | None = None,
) -> Dict[str, ConsensusDecision]:
    """Evaluate consensus for each requested symbol (or every symbol in filings)."""
    cfg = config or DEFAULT_CONFIG
    if symbols is None:
        seen = []
        for f in filings:
            s = f.symbol.upper()
            if s not in seen:
                seen.append(s)
        symbols = seen
    return {
        s.strip().upper(): evaluate_symbol(s, filings, cfg, scouts=scouts)
        for s in symbols
    }


def group_filings_by_symbol(
    filings: Sequence[Form4Filing],
) -> Dict[str, List[Form4Filing]]:
    grouped: Dict[str, List[Form4Filing]] = defaultdict(list)
    for f in filings:
        grouped[f.symbol.upper()].append(f)
    return dict(grouped)


# Re-export scout count for docs / introspection
DEFAULT_SCOUT_COUNT = len(DEFAULT_SCOUTS)
