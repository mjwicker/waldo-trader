"""Configuration for the Form-4 consensus filter.

Design choice (documented, TR-FORM4-1):
  Default consensus is **3-of-5** scouts (k=3, n=5).
  subjects.md mentioned a 7-agent / 3-of-5 scouts pattern; we implement the
  scout layer as five deterministic rule-based voters (no LLM) so math is
  unit-testable without network or model cost. k and n remain configurable.

Flag default is **off** — paper path must opt in explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass(frozen=True)
class Form4ConsensusConfig:
    """Paper-only Form-4 consensus settings.

    Attributes:
        enabled: Master switch. False → filter_universe is identity.
        k: Minimum yes-votes required for consensus approve.
        n: Expected scout count (informational; actual scouts define n).
        min_transaction_value: USD notional for size_scout to vote yes.
        cluster_window_days: Lookback for multi-insider cluster scout.
        min_cluster_insiders: Distinct insiders needed for cluster yes.
        purchase_codes: Transaction codes treated as open-market buys.
        sale_codes: Transaction codes treated as sales (bearish / reject).
        paper_only: Hard invariant — must stay True in Phase 1.
    """

    enabled: bool = False
    k: int = 3
    n: int = 5
    min_transaction_value: float = 50_000.0
    cluster_window_days: int = 14
    min_cluster_insiders: int = 2
    purchase_codes: tuple[str, ...] = ("P", "P-Purchase")
    sale_codes: tuple[str, ...] = ("S", "S-Sale", "D")
    paper_only: bool = True

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")
        if self.k > self.n:
            raise ValueError(f"k ({self.k}) cannot exceed n ({self.n})")
        if not self.paper_only:
            raise ValueError(
                "Form4ConsensusConfig.paper_only must be True in Phase 1 "
                "(TR-FORM4-1: do not enable non-paper paths)"
            )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["purchase_codes"] = list(self.purchase_codes)
        d["sale_codes"] = list(self.sale_codes)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any] | None) -> "Form4ConsensusConfig":
        if not data:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs: Dict[str, Any] = {}
        for key, val in data.items():
            if key not in known:
                continue
            if key in ("purchase_codes", "sale_codes") and val is not None:
                kwargs[key] = tuple(val)
            else:
                kwargs[key] = val
        return cls(**kwargs)


DEFAULT_CONFIG = Form4ConsensusConfig()
