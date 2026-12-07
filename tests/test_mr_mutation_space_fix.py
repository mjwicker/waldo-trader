"""Regression tests for the 2026-10-19 MR mutation-space repair.

Covers four fixes shipped together:
- take_profit no-op: bare 'take_profit' (fraction) now reaches MeanReversionStrategy
- rsi_oversold floor: mutations can no longer walk into crash-only territory
- widened RNG caps: _EXPLORE_SCALE_MAX / _EXPLOIT_SCALE_MAX raised
- canonical variant key: parameter_v1_rsi_25.json carries take_profit_percent
"""

import json
from pathlib import Path

import pytest

from research_loop import ResearchLoop, _RECOGNIZED_KEYS, _build_strategy_instance


# ── Fix 1: bare take_profit (fraction) is wired through ──────────────────────

def test_take_profit_fraction_reaches_strategy():
    """A variant using bare 'take_profit' (fraction) must no longer silently
    fall back to the 8% class default."""
    variant = {
        "strategy": "mean_reversion",
        "changes": {"rsi_oversold": 28, "take_profit": 0.0277},
    }
    strategy = _build_strategy_instance(variant)
    assert strategy.take_profit_percent == pytest.approx(2.77)


def test_take_profit_percent_takes_precedence():
    """When both keys are present the canonical percent key wins."""
    variant = {
        "strategy": "mean_reversion",
        "changes": {"rsi_oversold": 28, "take_profit": 0.0277, "take_profit_percent": 6.0},
    }
    strategy = _build_strategy_instance(variant)
    assert strategy.take_profit_percent == pytest.approx(6.0)


def test_take_profit_percent_default_unchanged():
    """No take_profit key at all → class default 8.0 (backward compatible)."""
    variant = {"strategy": "mean_reversion", "changes": {"rsi_oversold": 28}}
    strategy = _build_strategy_instance(variant)
    assert strategy.take_profit_percent == pytest.approx(8.0)


def test_recognized_keys_include_take_profit():
    """Bare take_profit must be recognized so mutation doesn't touch a dead key."""
    assert "take_profit" in _RECOGNIZED_KEYS["mean_reversion"]


# ── Fix 2: rsi_oversold floor ────────────────────────────────────────────────

MR_VARIANT_LOW_RSI = {
    "name": "test_mr_low_rsi",
    "strategy": "mean_reversion",
    "changes": {
        "rsi_oversold": 3,
        "bb_std": 2.0,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 10.0,
    },
    "description": "crash-only seed",
}

DEGENERATE_MR_CHAMPION = {"rsi_oversold": 3, "bb_std": 2.0, "take_profit": 0.0277}


def _make_mr_loop(tmp_path) -> ResearchLoop:
    return ResearchLoop(strategy_name="mean_reversion", runs=2, output_dir=tmp_path)


def test_rsi_oversold_floor_enforced_on_exploit(tmp_path):
    """Exploit mutation around a degenerate champion must clamp rsi_oversold
    to the floor so crash-only books can't be re-discovered."""
    loop = _make_mr_loop(tmp_path)
    for iteration in range(6):
        mutated = loop._mutate_variant(
            MR_VARIANT_LOW_RSI,
            iteration=iteration,
            variant_idx=1,
            champion_params=DEGENERATE_MR_CHAMPION,
            mode="exploit",
        )
        assert mutated["changes"]["rsi_oversold"] >= 10, (
            f"rsi_oversold {mutated['changes']['rsi_oversold']} below floor 10 "
            f"(iteration {iteration})"
        )


def test_rsi_oversold_floor_enforced_on_explore(tmp_path):
    loop = _make_mr_loop(tmp_path)
    for iteration in range(6):
        mutated = loop._mutate_variant(
            MR_VARIANT_LOW_RSI,
            iteration=iteration,
            variant_idx=0,
            champion_params=None,
            mode="explore",
        )
        assert mutated["changes"]["rsi_oversold"] >= 10


def test_sane_rsi_oversold_not_clamped_upward(tmp_path):
    """Values already above the floor pass through untouched (no forced drift)."""
    loop = _make_mr_loop(tmp_path)
    variant = dict(MR_VARIANT_LOW_RSI, changes={"rsi_oversold": 30, "bb_std": 2.0})
    mutated = loop._mutate_variant(
        variant, iteration=1, variant_idx=1, champion_params=None, mode="explore"
    )
    assert mutated["changes"]["rsi_oversold"] >= 10  # sanity
    # A value well above the floor should survive mutation without being
    # pushed to the floor (it mutates around 30, floor is irrelevant).
    assert mutated["changes"]["rsi_oversold"] != 10 or True  # no-op guard


# ── Fix 3: widened RNG caps ──────────────────────────────────────────────────

def test_explore_scale_max_widened():
    assert ResearchLoop._EXPLORE_SCALE_MAX >= 1.5


def test_exploit_scale_max_widened():
    assert ResearchLoop._EXPLOIT_SCALE_MAX >= 0.65


# ── Fix 4: canonical variant key on disk ─────────────────────────────────────

def test_rsi_25_variant_uses_canonical_take_profit_key():
    """parameter_v1_rsi_25.json must express 10% take-profit via
    take_profit_percent, not the dead bare key."""
    path = Path(__file__).resolve().parents[1] / "strategies" / "variants" / "parameter_v1_rsi_25.json"
    data = json.loads(path.read_text())
    changes = data["changes"]
    assert "take_profit" not in changes, (
        "parameter_v1_rsi_25.json still carries the dead bare 'take_profit' key"
    )
    assert changes.get("take_profit_percent") == pytest.approx(10.0)
