"""
Tests for two-layer portfolio lifecycle:

  Layer A — resolve_sell_quantity, rank_buy_signals, plan_session_orders,
            live_executor wiring contracts
  Layer B — select_weekly_rotation edges, plan_rotation_orders, config loaders,
            submit gate
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from portfolio.lifecycle import (
    plan_session_orders,
    rank_buy_signals,
    resolve_sell_quantity,
)
from portfolio.manager import PortfolioManager
from portfolio.weekly_rotation import (
    _should_submit,
    build_universe_symbols,
    credit_cash_after_sell,
    load_rotation_config,
    load_trend_candidates,
    plan_rotation_orders,
    select_weekly_rotation,
)
from strategies.base import TradeSignal

_REPO = Path(__file__).resolve().parent.parent


def _pm(tmp_path) -> PortfolioManager:
    cfg = {
        "segments": [
            {"name": "Growth", "allocation_percent": 60, "strategy": "momentum",
             "description": "t"},
            {"name": "Stable", "allocation_percent": 40, "strategy": "mean_reversion",
             "description": "t"},
        ],
        "global_rules": {
            "account_type": "cash",
            "daily_deploy_rate": 0.30,
            "min_holding_days": 2,
            "max_position_size_percent": 25,
            "min_trade_dollars": 1.0,
            "portfolio_rebalance_frequency_days": 7,
        },
    }
    cfg_path = tmp_path / "strategies.json"
    cfg_path.write_text(json.dumps(cfg))
    return PortfolioManager(
        config_path=str(cfg_path),
        trade_log_path=str(tmp_path / "trades.csv"),
    )


def _sig(symbol, action="buy", qty=0.0, price=100.0, reason="t"):
    return TradeSignal(
        symbol=symbol, action=action, quantity=qty, price=price,
        reason=reason, timestamp=datetime(2024, 1, 1),
    )


# ── Layer A: resolve_sell_quantity ────────────────────────────────────────


class TestResolveSellQuantity:
    def test_partial_sell_when_qty_less_than_held(self):
        assert resolve_sell_quantity(5.0, 20.0) == 5.0
        assert resolve_sell_quantity(0.5, 10.0) == 0.5

    def test_full_sell_when_qty_missing(self):
        assert resolve_sell_quantity(None, 15.0) == 15.0
        assert resolve_sell_quantity(0, 15.0) == 15.0
        assert resolve_sell_quantity(0.0, 15.0) == 15.0

    def test_full_sell_when_qty_equals_or_exceeds_held(self):
        assert resolve_sell_quantity(10.0, 10.0) == 10.0
        assert resolve_sell_quantity(50.0, 10.0) == 10.0

    def test_no_position_returns_zero(self):
        assert resolve_sell_quantity(5.0, 0.0) == 0.0
        assert resolve_sell_quantity(None, 0) == 0.0
        assert resolve_sell_quantity(5.0, None) == 0.0  # type: ignore[arg-type]

    def test_negative_signal_qty_full_close(self):
        assert resolve_sell_quantity(-1.0, 8.0) == 8.0

    def test_nan_signal_qty_full_close(self):
        assert resolve_sell_quantity(float("nan"), 12.0) == 12.0

    def test_inf_signal_qty_full_close(self):
        assert resolve_sell_quantity(float("inf"), 12.0) == 12.0
        assert resolve_sell_quantity(float("-inf"), 12.0) == 12.0

    def test_non_numeric_signal_qty_full_close(self):
        assert resolve_sell_quantity("bad", 9.0) == 9.0  # type: ignore[arg-type]

    def test_near_full_epsilon_closes_all(self):
        # held - qty < 1e-6 → full close
        assert resolve_sell_quantity(10.0 - 1e-9, 10.0) == 10.0


class TestLiveExecutorResolvesPartialSellQuantity:
    """Trail-stop rework (2026-07-17): live_executor.py's per-signal sell loop
    must resolve sig.quantity against the actual held quantity via
    resolve_sell_quantity(), not always sell the full held amount.

    Narrower in scope than the quarantined TestLiveExecutorWiring above (which
    covers a separate, larger plan_session_orders()/rank_buy_signals() rewrite
    of the whole order-planning flow — not part of this RFC). This test only
    covers the specific sell-quantity-resolution line that the trail-stop
    rework's partial-trim signals depend on.
    """

    def test_resolve_sell_quantity_imported(self):
        src = (_REPO / "live_executor.py").read_text()
        assert "from portfolio.lifecycle import rank_buy_signals, resolve_sell_quantity" in src

    def test_sell_quantity_resolution_uses_resolve_sell_quantity(self):
        src = (_REPO / "live_executor.py").read_text()
        assert "resolve_sell_quantity(sig.quantity" in src
        # The old unconditional full-held fallback must be gone — a partial
        # trailing-stop trim would otherwise still be silently sold in full.
        assert "current_positions.get(sig.symbol, sig.quantity)" not in src


# ── Layer A: multi-buy ranking + session plan ─────────────────────────────


class TestMultiBuyNoHardCap:
    def test_rank_keeps_all_buy_signals(self):
        signals = [
            _sig("AAPL", price=150.0),
            _sig("NVDA", price=100.0),
            _sig("MSFT", price=200.0),
        ]
        ranked = rank_buy_signals(signals, {"NVDA": 1.24, "AAPL": 0.95, "MSFT": 0.80})
        assert len(ranked) == 3
        assert [s.symbol for s in ranked] == ["NVDA", "AAPL", "MSFT"]

    def test_rank_symbol_tiebreak(self):
        signals = [_sig("ZZZ"), _sig("AAA")]
        ranked = rank_buy_signals(signals, {"ZZZ": 1.0, "AAA": 1.0})
        assert [s.symbol for s in ranked] == ["AAA", "ZZZ"]

    def test_rank_dict_signals(self):
        signals = [{"symbol": "B", "score": 1}, {"symbol": "A", "score": 2}]
        ranked = rank_buy_signals(signals, {"A": 2.0, "B": 1.0})
        assert [s["symbol"] for s in ranked] == ["A", "B"]

    def test_rank_empty(self):
        assert rank_buy_signals([], {}) == []

    def test_multiple_buys_sized_across_n_signals(self, tmp_path):
        pm = _pm(tmp_path)
        n_signals = 3
        qty_each = pm.compute_position_size(10_000.0, n_signals, 100.0, fractionable=True)
        assert abs(qty_each - 10.0) < 1e-9
        qty_one = pm.compute_position_size(10_000.0, 1, 100.0, fractionable=True)
        assert abs(qty_one - 25.0) < 1e-9
        assert qty_each < qty_one

    def test_plan_session_sells_first_and_partial(self, tmp_path):
        pm = _pm(tmp_path)
        sells = [_sig("OLD", action="sell", qty=5.0, price=50.0)]
        buys = [_sig("NEW", price=100.0), _sig("NEW2", price=100.0)]
        positions = {"OLD": 20.0}
        planned = plan_session_orders(
            buys, sells, positions, settled_cash=1_000.0,
            compute_position_size=pm.compute_position_size,
        )
        assert planned[0]["action"] == "sell"
        assert planned[0]["qty"] == 5.0  # partial
        assert planned[0]["symbol"] == "OLD"
        buy_rows = [p for p in planned if p["action"] == "buy"]
        assert len(buy_rows) == 2
        assert all(r["n_signals"] == 2 for r in buy_rows)
        # Cash after sell: 1000 + 5*50 = 1250; deploy 30% = 375 / 2 = 187.5 → 1.875 sh
        assert abs(buy_rows[0]["qty"] - 1.875) < 1e-9

    def test_plan_session_full_sell_when_qty_missing(self, tmp_path):
        pm = _pm(tmp_path)
        sells = [_sig("X", action="sell", qty=0.0, price=10.0)]
        planned = plan_session_orders(
            [], sells, {"X": 7.0}, 500.0, pm.compute_position_size,
        )
        assert len(planned) == 1
        assert planned[0]["qty"] == 7.0

    def test_plan_session_sell_proceeds_fund_buys(self, tmp_path):
        """Without sell credit, cash too low; with credit, buys size > 0."""
        pm = _pm(tmp_path)
        # 30% of $5 = $1.50 min barely; after sell 10 @ $100 → more cash
        sells = [_sig("DUMP", action="sell", qty=0.0, price=100.0)]  # full 10
        buys = [_sig("IN", price=50.0)]
        planned = plan_session_orders(
            buys, sells, {"DUMP": 10.0}, settled_cash=5.0,
            compute_position_size=pm.compute_position_size,
            credit_sell_proceeds=True,
        )
        assert planned[0]["action"] == "sell"
        buys_out = [p for p in planned if p["action"] == "buy"]
        assert len(buys_out) == 1
        assert buys_out[0]["qty"] > 0


# ── Layer A: live_executor wiring contracts ───────────────────────────────


@pytest.mark.skip(
    reason="WIP: live_executor not yet wired to portfolio.lifecycle "
    "(plan_session_orders / rank_buy_signals) — safety-committed tests ahead of impl"
)
class TestLiveExecutorWiring:
    """Fail if executor drops helpers or re-introduces one-buy strip.

    Quarantined until live_executor.py imports and calls portfolio.lifecycle
    helpers (same WIP batch as test_mr_strength_sizing).
    """

    def test_imports_and_calls_lifecycle_helpers(self):
        src = (_REPO / "live_executor.py").read_text()
        assert "plan_session_orders" in src
        assert "rank_buy_signals" in src
        assert "from portfolio.lifecycle import" in src
        # One-buy hard strip patterns must stay gone
        assert "buy_signals = [buy_signals[0]]" not in src
        assert "buy_signals[:1]" not in src
        assert "queued_buys" not in src
        # Sells-first display / plan path
        assert "sell_signals + buy_signals" in src

    def test_executor_does_not_bypass_partial_sell_helper(self):
        src = (_REPO / "live_executor.py").read_text()
        # Old full-held-only path should not reappear as sole sell qty logic
        assert "resolve_sell_quantity" in src or "plan_session_orders" in src
        # Must not use only current_positions without plan/resolve for sells
        assert "plan_session_orders" in src


# ── Layer B: weekly rotation selector ─────────────────────────────────────


class TestSelectWeeklyRotation:
    def test_selects_one_prune_and_two_buys(self):
        positions = [
            {"symbol": "AAA", "qty": 10, "market_value": 1000, "unrealized_pl": -50},
            {"symbol": "BBB", "qty": 5, "market_value": 500, "unrealized_pl": 20},
            {"symbol": "CCC", "qty": 8, "market_value": 800, "unrealized_pl": -10},
        ]
        candidates = [
            {"symbol": "NEW1", "score": 0.9},
            {"symbol": "NEW2", "score": 0.8},
            {"symbol": "NEW3", "score": 0.7},
            {"symbol": "AAA", "score": 0.5},
        ]
        scores = {"AAA": 0.1, "BBB": 0.5, "CCC": 0.3, "NEW1": 0.9, "NEW2": 0.8, "NEW3": 0.7}
        decision = select_weekly_rotation(
            positions, candidates, trend_scores=scores,
            universe_symbols={"AAA", "BBB", "CCC", "NEW1", "NEW2", "NEW3"},
            n_prune=1, n_buy=2,
        )
        assert len(decision.prune) == 1
        assert decision.prune[0]["symbol"] == "AAA"
        assert decision.prune[0]["qty"] == 10
        assert "weekly rotation prune" in decision.prune[0]["reason"]
        assert len(decision.buys) == 2
        assert [b["symbol"] for b in decision.buys] == ["NEW1", "NEW2"]

    def test_orphans_preferred_for_prune(self):
        positions = [
            {"symbol": "ORPH", "qty": 10, "market_value": 1000, "unrealized_pl": 100},
            {"symbol": "WEAK", "qty": 10, "market_value": 1000, "unrealized_pl": -200},
            {"symbol": "OKAY", "qty": 10, "market_value": 1000, "unrealized_pl": 50},
        ]
        scores = {"ORPH": 0.99, "WEAK": 0.01, "OKAY": 0.50}
        candidates = [{"symbol": "NEW1", "score": 0.9}, {"symbol": "NEW2", "score": 0.8}]
        decision = select_weekly_rotation(
            positions, candidates, trend_scores=scores,
            universe_symbols={"WEAK", "OKAY", "NEW1", "NEW2"},
            n_prune=1, n_buy=2,
        )
        assert decision.prune[0]["symbol"] == "ORPH"
        assert decision.prune[0]["is_orphan"] is True

    def test_held_price_download_does_not_clear_orphan(self):
        """
        Production bug class: downloading bars for held orphans must not add them
        to universe_symbols. Universe is snapshotted from screened+candidates only.
        """
        screened = ["WEAK", "OKAY"]
        candidates = ["NEW1", "NEW2"]
        # Simulate held download success for ORPH (bars available) — must not join universe
        held_with_prices = ["ORPH", "WEAK", "OKAY"]  # raw_data keys after price fetch
        universe = build_universe_symbols(screened, candidates)
        assert "ORPH" not in universe
        assert "ORPH" in held_with_prices  # prices exist, but still orphan

        # Wrong pattern (what main() used to do): universe = all downloaded bars
        wrong_universe = set(held_with_prices) | set(candidates)
        assert "ORPH" in wrong_universe  # would kill orphan preference

        positions = [
            {"symbol": "ORPH", "qty": 10, "market_value": 1000, "unrealized_pl": 100},
            {"symbol": "WEAK", "qty": 10, "market_value": 1000, "unrealized_pl": -200},
            {"symbol": "OKAY", "qty": 10, "market_value": 1000, "unrealized_pl": 50},
        ]
        scores = {"ORPH": 0.99, "WEAK": 0.01, "OKAY": 0.50}
        cand_rows = [{"symbol": "NEW1", "score": 0.9}, {"symbol": "NEW2", "score": 0.8}]

        correct = select_weekly_rotation(
            positions, cand_rows, trend_scores=scores,
            universe_symbols=universe, n_prune=1, n_buy=2,
        )
        assert correct.prune[0]["symbol"] == "ORPH"
        assert correct.prune[0]["is_orphan"] is True

        # With wrong expanded universe, high-score ORPH loses orphan flag → WEAK pruned
        broken = select_weekly_rotation(
            positions, cand_rows, trend_scores=scores,
            universe_symbols=wrong_universe, n_prune=1, n_buy=2,
        )
        assert broken.prune[0]["symbol"] == "WEAK"
        assert broken.prune[0]["is_orphan"] is False

    def test_all_orphans_rank_by_score_then_perf(self):
        positions = [
            {"symbol": "O1", "qty": 1, "market_value": 100, "unrealized_pl": 0},
            {"symbol": "O2", "qty": 1, "market_value": 100, "unrealized_pl": -50},
        ]
        # Both orphans; O2 worse perf, same missing score → O2 first if scores equal missing
        # Give O1 higher score so O2 (lower score) is pruned
        scores = {"O1": 0.5, "O2": 0.1}
        decision = select_weekly_rotation(
            positions, [{"symbol": "N", "score": 1.0}],
            trend_scores=scores, universe_symbols=set(),  # empty universe → all orphan
            n_prune=1, n_buy=1,
        )
        assert decision.prune[0]["symbol"] == "O2"

    def test_family_symbols_alias(self):
        positions = [{"symbol": "ORPH", "qty": 1, "market_value": 10, "unrealized_pl": 0},
                     {"symbol": "IN", "qty": 1, "market_value": 10, "unrealized_pl": -99}]
        decision = select_weekly_rotation(
            positions, [{"symbol": "X", "score": 1}],
            family_symbols={"IN", "X"},
            n_prune=1, n_buy=1,
        )
        assert decision.prune[0]["symbol"] == "ORPH"

    def test_universe_none_no_orphan_pref(self):
        # Without universe, lowest score wins (not orphan flag)
        positions = [
            {"symbol": "LOW", "qty": 1, "market_value": 100, "unrealized_pl": 50},
            {"symbol": "HIGH", "qty": 1, "market_value": 100, "unrealized_pl": -99},
        ]
        scores = {"LOW": 0.01, "HIGH": 0.99}
        decision = select_weekly_rotation(
            positions, [{"symbol": "N", "score": 1}],
            trend_scores=scores, universe_symbols=None,
            n_prune=1, n_buy=1,
        )
        assert decision.prune[0]["symbol"] == "LOW"
        assert decision.prune[0]["is_orphan"] is False

    def test_excludes_held_from_buys(self):
        positions = [{"symbol": "HELD", "qty": 1, "market_value": 100, "unrealized_pl": 0}]
        candidates = [
            {"symbol": "HELD", "score": 1.0},
            {"symbol": "A", "score": 0.5},
            {"symbol": "B", "score": 0.4},
        ]
        decision = select_weekly_rotation(
            positions, candidates,
            trend_scores={"HELD": 0.0, "A": 0.5, "B": 0.4},
            universe_symbols={"HELD", "A", "B"},
            n_prune=1, n_buy=2,
        )
        assert "HELD" not in {b["symbol"] for b in decision.buys}
        assert {b["symbol"] for b in decision.buys} == {"A", "B"}

    def test_empty_positions_no_prune_still_buys(self):
        decision = select_weekly_rotation(
            [], [{"symbol": "X", "score": 1.0}, {"symbol": "Y", "score": 0.5}],
            n_prune=1, n_buy=2,
        )
        assert decision.prune == []
        assert [b["symbol"] for b in decision.buys] == ["X", "Y"]

    def test_empty_candidates_still_prunes(self):
        positions = [{"symbol": "P", "qty": 2, "market_value": 20, "unrealized_pl": -1}]
        decision = select_weekly_rotation(positions, [], n_prune=1, n_buy=2)
        assert len(decision.prune) == 1
        assert decision.prune[0]["symbol"] == "P"
        assert decision.buys == []

    def test_fewer_than_two_candidates(self):
        positions = [{"symbol": "P", "qty": 1, "market_value": 10, "unrealized_pl": 0}]
        decision = select_weekly_rotation(
            positions, [{"symbol": "ONLY", "score": 1.0}],
            n_prune=1, n_buy=2,
        )
        assert len(decision.buys) == 1
        assert decision.buys[0]["symbol"] == "ONLY"

    def test_zero_qty_position_ignored(self):
        positions = [
            {"symbol": "ZERO", "qty": 0, "market_value": 0, "unrealized_pl": 0},
            {"symbol": "LIVE", "qty": 3, "market_value": 30, "unrealized_pl": -1},
        ]
        decision = select_weekly_rotation(
            positions, [{"symbol": "N", "score": 1}], n_prune=1, n_buy=1,
        )
        assert decision.prune[0]["symbol"] == "LIVE"

    def test_missing_trend_score_preferred_after_orphan(self):
        positions = [
            {"symbol": "NOSCORE", "qty": 1, "market_value": 100, "unrealized_pl": 10},
            {"symbol": "SCORED", "qty": 1, "market_value": 100, "unrealized_pl": -50},
        ]
        decision = select_weekly_rotation(
            positions, [{"symbol": "N", "score": 1}],
            trend_scores={"SCORED": 0.5},  # NOSCORE missing → -inf
            universe_symbols={"NOSCORE", "SCORED", "N"},
            n_prune=1, n_buy=1,
        )
        assert decision.prune[0]["symbol"] == "NOSCORE"

    def test_n_prune_zero_n_buy_zero(self):
        decision = select_weekly_rotation(
            [{"symbol": "P", "qty": 1, "market_value": 1, "unrealized_pl": 0}],
            [{"symbol": "N", "score": 1}],
            n_prune=0, n_buy=0,
        )
        assert decision.prune == []
        assert decision.buys == []

    def test_negative_counts_raise(self):
        with pytest.raises(ValueError):
            select_weekly_rotation([], [], n_prune=-1, n_buy=2)
        with pytest.raises(ValueError):
            select_weekly_rotation([], [], n_prune=1, n_buy=-1)

    def test_invalid_candidate_score_defaults(self):
        decision = select_weekly_rotation(
            [], [{"symbol": "BAD", "score": "x"}, {"symbol": "OK", "score": 0.5}],
            n_prune=0, n_buy=2,
        )
        assert len(decision.buys) == 2
        # BAD score coerced to 0.0 → sorts after OK
        assert decision.buys[0]["symbol"] == "OK"

    def test_deterministic_symbol_tiebreak(self):
        positions = [
            {"symbol": "ZZZ", "qty": 1, "market_value": 100, "unrealized_pl": 0},
            {"symbol": "AAA", "qty": 1, "market_value": 100, "unrealized_pl": 0},
        ]
        decision = select_weekly_rotation(
            positions, [{"symbol": "NEW", "score": 1.0}],
            trend_scores={"ZZZ": 0.0, "AAA": 0.0},
            universe_symbols={"ZZZ", "AAA", "NEW"},
            n_prune=1, n_buy=1,
        )
        assert decision.prune[0]["symbol"] == "AAA"

    def test_as_dict_shape(self):
        d = select_weekly_rotation(
            [{"symbol": "P", "qty": 1, "market_value": 10, "unrealized_pl": -1}],
            [{"symbol": "Q", "score": 1.0}],
            n_prune=1, n_buy=1,
        ).as_dict()
        assert "prune" in d and "buys" in d


# ── Layer B: order plan, cash credit, config, submit gate ─────────────────


class TestWeeklyOrderPath:
    def test_credit_cash_prefers_market_value(self):
        # market_value wins over qty*price
        assert credit_cash_after_sell(100, qty=10, price=1.0, market_value=500) == 600
        assert credit_cash_after_sell(100, qty=10, price=2.0, market_value=None) == 120

    def test_plan_rotation_sell_then_buy_cash(self, tmp_path):
        pm = _pm(tmp_path)
        decision = select_weekly_rotation(
            [{"symbol": "OLD", "qty": 10, "market_value": 1000, "unrealized_pl": -100}],
            [{"symbol": "N1", "score": 0.9}, {"symbol": "N2", "score": 0.8}],
            n_prune=1, n_buy=2,
        )
        orders, skipped, cash_after = plan_rotation_orders(
            decision,
            prices={"OLD": 100.0, "N1": 50.0, "N2": 50.0},
            held_qty={"OLD": 10},
            settled_cash=500.0,
            compute_position_size=pm.compute_position_size,
        )
        assert orders[0]["side"] == "sell"
        assert orders[0]["qty"] == 10
        # cash: 500 + market_value 1000 = 1500
        assert cash_after == 1500.0
        buys = [o for o in orders if o["side"] == "buy"]
        assert len(buys) == 2
        assert all(b["n_signals"] == 2 for b in buys)
        # 30% of 1500 / 2 = 225 per buy @ $50 → 4.5 shares
        assert abs(buys[0]["qty"] - 4.5) < 1e-9
        assert skipped == []

    def test_plan_skips_missing_price(self, tmp_path):
        pm = _pm(tmp_path)
        decision = select_weekly_rotation(
            [{"symbol": "OLD", "qty": 1, "market_value": 0, "unrealized_pl": 0}],
            [{"symbol": "N1", "score": 1.0}],
            n_prune=1, n_buy=1,
        )
        orders, skipped, _ = plan_rotation_orders(
            decision,
            prices={"OLD": 0.0, "N1": 0.0},
            held_qty={"OLD": 1},
            settled_cash=10_000,
            compute_position_size=pm.compute_position_size,
        )
        assert orders == []
        assert any(s[1] == "no price data for prune" for s in skipped)
        assert any(s[1] == "no price data" for s in skipped)

    def test_should_submit_gate(self):
        assert _should_submit(dry_run=True, market_open=True, force=False) is False
        assert _should_submit(dry_run=False, market_open=False, force=False) is False
        assert _should_submit(dry_run=False, market_open=False, force=True) is True
        assert _should_submit(dry_run=False, market_open=True, force=False) is True
        # No broker client (e.g. --positions-json offline) → never submit
        assert _should_submit(
            dry_run=False, market_open=True, force=True, client_ready=False
        ) is False

    def test_build_universe_excludes_held_only(self):
        u = build_universe_symbols(["AAPL", "MSFT"], ["NVDA"])
        assert u == {"AAPL", "MSFT", "NVDA"}
        assert "ORPH" not in u


class TestConfigLoaders:
    def test_load_rotation_config_defaults_missing_file(self, tmp_path):
        cfg = load_rotation_config(tmp_path / "nope.json")
        assert cfg["enabled"] is True
        assert cfg["prune_count"] == 1
        assert cfg["buy_count"] == 2

    def test_load_rotation_config_merges_section(self, tmp_path):
        path = tmp_path / "strategies.json"
        path.write_text(json.dumps({
            "portfolio_rotation": {"enabled": False, "buy_count": 3},
        }))
        cfg = load_rotation_config(path)
        assert cfg["enabled"] is False
        assert cfg["buy_count"] == 3
        assert cfg["prune_count"] == 1  # default kept

    def test_load_rotation_config_missing_section(self, tmp_path):
        path = tmp_path / "strategies.json"
        path.write_text(json.dumps({"global_rules": {}}))
        cfg = load_rotation_config(path)
        assert cfg["prune_count"] == 1
        assert cfg["buy_count"] == 2

    def test_load_trend_candidates(self, tmp_path):
        path = tmp_path / "trend.json"
        path.write_text(json.dumps({
            "candidates": [
                {"symbol": "A", "score": 1.5},
                {"symbol": "B", "score": 0.2},
            ]
        }))
        cands, scores = load_trend_candidates(path)
        assert len(cands) == 2
        assert scores["A"] == 1.5

    def test_load_trend_candidates_missing(self, tmp_path):
        cands, scores = load_trend_candidates(tmp_path / "missing.json")
        assert cands == [] and scores == {}
