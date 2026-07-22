"""
Form-4 consensus filter (TR-FORM4-1) — paper-only side lane.

Multi-scout k-of-n consensus over SEC Form 4 style insider-transaction signals.
Orthogonal to research_loop / live_executor evolution path.

Default: disabled. When disabled, filter_universe is a no-op (pass-through).
Do not wire into live_executor buys until paper metrics + Michael OK.

This is a research sandbox helper, not investment advice.
"""

from .config import Form4ConsensusConfig, DEFAULT_CONFIG
from .models import Form4Filing, ScoutVote, ConsensusDecision, UniverseFilterResult
from .parser import parse_filings, load_filings_from_path
from .consensus import evaluate_symbol, run_consensus
from .filter import filter_universe, is_enabled

__version__ = "0.1.0-phase1"

__all__ = [
    "Form4ConsensusConfig",
    "DEFAULT_CONFIG",
    "Form4Filing",
    "ScoutVote",
    "ConsensusDecision",
    "UniverseFilterResult",
    "parse_filings",
    "load_filings_from_path",
    "evaluate_symbol",
    "run_consensus",
    "filter_universe",
    "is_enabled",
    "__version__",
]
