"""Data models for Form-4 consensus filter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Form4Filing:
    """Normalized Form-4 style insider transaction record.

    Field names deliberately mirror common EDGAR-derived JSON shapes so
    fixtures and a future live feed adapter share one parse path. Phase 1
    uses fixtures only — no live SEC network calls.
    """

    symbol: str
    transaction_date: str  # ISO date YYYY-MM-DD
    transaction_code: str  # P / S / A / D / …
    shares: float
    price_per_share: float
    owner_name: str
    owner_relationship: str  # officer | director | ten_percent_owner | other
    is_10b5_1: bool = False
    accession: str = ""
    filing_date: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def notional_value(self) -> float:
        return abs(float(self.shares) * float(self.price_per_share))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "transaction_date": self.transaction_date,
            "transaction_code": self.transaction_code,
            "shares": self.shares,
            "price_per_share": self.price_per_share,
            "owner_name": self.owner_name,
            "owner_relationship": self.owner_relationship,
            "is_10b5_1": self.is_10b5_1,
            "accession": self.accession,
            "filing_date": self.filing_date,
            "notional_value": self.notional_value,
            "extra": self.extra,
        }


@dataclass(frozen=True)
class ScoutVote:
    """One scout's yes/no vote with a short reason."""

    scout: str
    yes: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {"scout": self.scout, "yes": self.yes, "reason": self.reason}


@dataclass(frozen=True)
class ConsensusDecision:
    """k-of-n consensus outcome for one symbol."""

    symbol: str
    approved: bool
    yes_votes: int
    total_votes: int
    k: int
    votes: List[ScoutVote] = field(default_factory=list)
    filings_considered: int = 0
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "approved": self.approved,
            "yes_votes": self.yes_votes,
            "total_votes": self.total_votes,
            "k": self.k,
            "votes": [v.to_dict() for v in self.votes],
            "filings_considered": self.filings_considered,
            "note": self.note,
        }


@dataclass(frozen=True)
class UniverseFilterResult:
    """Result of applying the Form-4 consensus filter to a symbol universe."""

    input_symbols: List[str]
    kept_symbols: List[str]
    dropped_symbols: List[str]
    enabled: bool
    decisions: Dict[str, ConsensusDecision] = field(default_factory=dict)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_symbols": list(self.input_symbols),
            "kept_symbols": list(self.kept_symbols),
            "dropped_symbols": list(self.dropped_symbols),
            "enabled": self.enabled,
            "decisions": {s: d.to_dict() for s, d in self.decisions.items()},
            "config_snapshot": dict(self.config_snapshot),
            "note": self.note,
        }
