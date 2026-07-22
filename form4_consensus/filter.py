"""Universe filter interface for paper strategy candidates.

Clear public API:

    from form4_consensus import filter_universe, Form4ConsensusConfig, load_filings_from_path

    filings = load_filings_from_path("form4_consensus/fixtures/sample_filings.json")
    result = filter_universe(["AAPL", "MSFT", "XYZ"], filings, Form4ConsensusConfig(enabled=True))
    candidates = result.kept_symbols

When config.enabled is False (default), returns the input universe unchanged
and does not run scouts. Never call from live_executor buy path in Phase 1.
"""

from __future__ import annotations

from typing import Sequence

from .config import Form4ConsensusConfig, DEFAULT_CONFIG
from .consensus import evaluate_symbol
from .models import ConsensusDecision, Form4Filing, UniverseFilterResult


def is_enabled(config: Form4ConsensusConfig | None = None) -> bool:
    cfg = config or DEFAULT_CONFIG
    return bool(cfg.enabled and cfg.paper_only)


def filter_universe(
    universe: Sequence[str],
    filings: Sequence[Form4Filing],
    config: Form4ConsensusConfig | None = None,
) -> UniverseFilterResult:
    """Filter a paper strategy universe through Form-4 k-of-n consensus.

    Behavior:
      - enabled=False: identity pass-through (kept == input order preserved).
      - enabled=True: keep symbols that have consensus approve (yes_votes >= k).
        Symbols with no filings are dropped when enabled (no signal ≠ approve).

    Paper-only invariant: config.paper_only must be True (enforced by config).
    """
    cfg = config or DEFAULT_CONFIG
    input_symbols = [str(s).strip().upper() for s in universe if str(s).strip()]

    if not cfg.enabled:
        return UniverseFilterResult(
            input_symbols=list(input_symbols),
            kept_symbols=list(input_symbols),
            dropped_symbols=[],
            enabled=False,
            decisions={},
            config_snapshot=cfg.to_dict(),
            note="filter disabled — pass-through (TR-FORM4-1 default)",
        )

    # paper_only already enforced by Form4ConsensusConfig.__post_init__
    decisions: dict[str, ConsensusDecision] = {}
    kept: list[str] = []
    dropped: list[str] = []

    for sym in input_symbols:
        decision = evaluate_symbol(sym, filings, cfg)
        decisions[sym] = decision
        if decision.approved:
            kept.append(sym)
        else:
            dropped.append(sym)

    return UniverseFilterResult(
        input_symbols=list(input_symbols),
        kept_symbols=kept,
        dropped_symbols=dropped,
        enabled=True,
        decisions=decisions,
        config_snapshot=cfg.to_dict(),
        note=(
            f"Form-4 consensus {cfg.k}-of-{cfg.n}: "
            f"kept {len(kept)}/{len(input_symbols)} (paper only)"
        ),
    )
