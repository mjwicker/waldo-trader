"""Tests for TR-FORM4-1: Form-4 consensus filter (paper Phase 1).

Covers:
- default disabled pass-through
- k-of-n consensus math
- scout behavior on fixture filings
- parser aliases / load from path
- paper_only invariant
- filter_universe keep/drop interface
- no live network required
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from form4_consensus import (  # noqa: E402
    DEFAULT_CONFIG,
    Form4ConsensusConfig,
    Form4Filing,
    evaluate_symbol,
    filter_universe,
    is_enabled,
    load_filings_from_path,
    parse_filings,
    run_consensus,
)
from form4_consensus.scouts import (  # noqa: E402
    cluster_scout,
    non_plan_scout,
    purchase_scout,
    role_scout,
    size_scout,
)

FIXTURE = _REPO / "form4_consensus" / "fixtures" / "sample_filings.json"


@pytest.fixture
def filings():
    return load_filings_from_path(FIXTURE)


# ─────────────────────────── Config ───────────────────────────────────────────


class TestConfig:
    def test_default_disabled(self):
        assert DEFAULT_CONFIG.enabled is False
        assert is_enabled() is False
        assert is_enabled(DEFAULT_CONFIG) is False

    def test_default_k_of_n_is_3_of_5(self):
        assert DEFAULT_CONFIG.k == 3
        assert DEFAULT_CONFIG.n == 5

    def test_paper_only_hard(self):
        with pytest.raises(ValueError, match="paper_only"):
            Form4ConsensusConfig(paper_only=False)

    def test_k_cannot_exceed_n(self):
        with pytest.raises(ValueError, match="cannot exceed"):
            Form4ConsensusConfig(k=6, n=5)

    def test_from_dict_roundtrip(self):
        cfg = Form4ConsensusConfig(enabled=True, k=2, n=5, min_transaction_value=10_000)
        restored = Form4ConsensusConfig.from_dict(cfg.to_dict())
        assert restored.enabled is True
        assert restored.k == 2
        assert restored.min_transaction_value == 10_000
        assert restored.paper_only is True

    def test_enabled_requires_paper_only_for_is_enabled(self):
        cfg = Form4ConsensusConfig(enabled=True)
        assert is_enabled(cfg) is True


# ─────────────────────────── Parser ───────────────────────────────────────────


class TestParser:
    def test_load_fixture(self, filings):
        assert len(filings) >= 5
        symbols = {f.symbol for f in filings}
        assert "AAPL" in symbols
        assert "MSFT" in symbols

    def test_alias_keys(self):
        raw = [
            {
                "ticker": "zzz",
                "transactionCode": "P",
                "transactionShares": 100,
                "transactionPricePerShare": 10,
                "reportingOwnerName": "X",
                "reportingOwnerRelationship": "CEO",
                "transactionDate": "2026-01-15",
                "is10b51": "false",
            }
        ]
        parsed = parse_filings(raw)
        assert len(parsed) == 1
        f = parsed[0]
        assert f.symbol == "ZZZ"
        assert f.shares == 100
        assert f.price_per_share == 10
        assert f.owner_relationship == "officer"  # CEO → officer
        assert f.is_10b5_1 is False
        assert f.notional_value == 1000

    def test_missing_symbol_raises(self):
        with pytest.raises(ValueError, match="symbol"):
            parse_filings([{"transaction_code": "P", "shares": 1, "price_per_share": 1}])


# ─────────────────────────── Scouts ───────────────────────────────────────────


class TestScouts:
    def test_purchase_scout_yes_on_aapl(self, filings):
        aapl = [f for f in filings if f.symbol == "AAPL"]
        v = purchase_scout(aapl, DEFAULT_CONFIG)
        assert v.yes is True

    def test_purchase_scout_no_on_msft_sales(self, filings):
        msft = [f for f in filings if f.symbol == "MSFT"]
        v = purchase_scout(msft, DEFAULT_CONFIG)
        assert v.yes is False

    def test_size_scout_rejects_tiny_goog(self, filings):
        goog = [f for f in filings if f.symbol == "GOOG"]
        v = size_scout(goog, DEFAULT_CONFIG)
        assert v.yes is False
        assert goog[0].notional_value < DEFAULT_CONFIG.min_transaction_value

    def test_size_scout_accepts_aapl(self, filings):
        aapl = [f for f in filings if f.symbol == "AAPL"]
        assert size_scout(aapl, DEFAULT_CONFIG).yes is True

    def test_role_scout_officer(self, filings):
        aapl = [f for f in filings if f.symbol == "AAPL"]
        assert role_scout(aapl, DEFAULT_CONFIG).yes is True

    def test_role_scout_director_only(self, filings):
        goog = [f for f in filings if f.symbol == "GOOG"]
        assert role_scout(goog, DEFAULT_CONFIG).yes is False

    def test_cluster_scout_two_buyers(self, filings):
        aapl = [f for f in filings if f.symbol == "AAPL"]
        assert cluster_scout(aapl, DEFAULT_CONFIG).yes is True

    def test_cluster_scout_solo(self, filings):
        amzn = [f for f in filings if f.symbol == "AMZN"]
        assert cluster_scout(amzn, DEFAULT_CONFIG).yes is False

    def test_non_plan_scout_rejects_all_plan(self):
        only_plan = [
            Form4Filing(
                symbol="X",
                transaction_date="2026-01-01",
                transaction_code="P",
                shares=1000,
                price_per_share=100,
                owner_name="Plan",
                owner_relationship="officer",
                is_10b5_1=True,
            )
        ]
        assert non_plan_scout(only_plan, DEFAULT_CONFIG).yes is False

    def test_non_plan_scout_accepts_discretionary(self, filings):
        aapl = [f for f in filings if f.symbol == "AAPL"]
        assert non_plan_scout(aapl, DEFAULT_CONFIG).yes is True


# ─────────────────────────── Consensus math ───────────────────────────────────


class TestConsensus:
    def test_aapl_approves_at_3_of_5(self, filings):
        dec = evaluate_symbol("AAPL", filings, Form4ConsensusConfig(enabled=True))
        assert dec.total_votes == 5
        assert dec.yes_votes >= 3
        assert dec.approved is True
        assert dec.filings_considered == 2

    def test_msft_rejects(self, filings):
        dec = evaluate_symbol("MSFT", filings, Form4ConsensusConfig(enabled=True))
        assert dec.approved is False
        assert dec.yes_votes < dec.k

    def test_goog_weak_signal_rejects(self, filings):
        """Tiny director-only buy should fail size + role + cluster → under k."""
        dec = evaluate_symbol("GOOG", filings, Form4ConsensusConfig(enabled=True))
        assert dec.approved is False
        assert dec.yes_votes < 3

    def test_amzn_solo_but_strong_still_approves(self, filings):
        """4 of 5 (cluster fails) still meets k=3."""
        dec = evaluate_symbol("AMZN", filings, Form4ConsensusConfig(enabled=True))
        assert dec.yes_votes == 4
        assert dec.approved is True

    def test_unknown_symbol_no_filings(self, filings):
        dec = evaluate_symbol("XYZ", filings, Form4ConsensusConfig(enabled=True))
        assert dec.approved is False
        assert dec.filings_considered == 0
        assert dec.total_votes == 0

    def test_stricter_k_blocks_amzn(self, filings):
        cfg = Form4ConsensusConfig(enabled=True, k=5, n=5)
        dec = evaluate_symbol("AMZN", filings, cfg)
        assert dec.yes_votes == 4
        assert dec.approved is False

    def test_run_consensus_batch(self, filings):
        out = run_consensus(filings, Form4ConsensusConfig(enabled=True))
        assert "AAPL" in out and out["AAPL"].approved
        assert "MSFT" in out and not out["MSFT"].approved


# ─────────────────────────── filter_universe interface ────────────────────────


class TestFilterUniverse:
    def test_disabled_passthrough(self, filings):
        universe = ["MSFT", "AAPL", "XYZ"]
        result = filter_universe(universe, filings)  # default disabled
        assert result.enabled is False
        assert result.kept_symbols == ["MSFT", "AAPL", "XYZ"]
        assert result.dropped_symbols == []
        assert result.decisions == {}
        assert "disabled" in result.note.lower() or "pass-through" in result.note.lower()

    def test_enabled_keeps_consensus_approves(self, filings):
        universe = ["AAPL", "MSFT", "GOOG", "NVDA", "AMZN", "XYZ"]
        cfg = Form4ConsensusConfig(enabled=True)
        result = filter_universe(universe, filings, cfg)

        assert result.enabled is True
        assert "AAPL" in result.kept_symbols
        assert "AMZN" in result.kept_symbols
        assert "NVDA" in result.kept_symbols
        assert "MSFT" in result.dropped_symbols
        assert "GOOG" in result.dropped_symbols
        assert "XYZ" in result.dropped_symbols
        # order of kept follows input order
        kept_order = [s for s in universe if s in result.kept_symbols]
        assert result.kept_symbols == kept_order

    def test_enabled_empty_universe(self, filings):
        result = filter_universe([], filings, Form4ConsensusConfig(enabled=True))
        assert result.kept_symbols == []
        assert result.dropped_symbols == []

    def test_result_to_dict_serializable(self, filings):
        result = filter_universe(
            ["AAPL", "MSFT"], filings, Form4ConsensusConfig(enabled=True)
        )
        d = result.to_dict()
        # must be JSON-serializable for paper audit trails
        json.dumps(d)
        assert d["enabled"] is True
        assert "AAPL" in d["decisions"]

    def test_symbol_case_normalized(self, filings):
        result = filter_universe(
            ["aapl", "msft"], filings, Form4ConsensusConfig(enabled=True)
        )
        assert "AAPL" in result.kept_symbols
        assert "MSFT" in result.dropped_symbols


# ─────────────────────────── Fixture integrity ────────────────────────────────


class TestFixtureIntegrity:
    def test_fixture_file_exists(self):
        assert FIXTURE.is_file()

    def test_fixture_marks_synthetic(self):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        desc = (data.get("description") or "").lower()
        assert "synthetic" in desc or "not real" in desc
