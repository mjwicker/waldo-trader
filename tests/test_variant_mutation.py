"""Tests for ResearchLoop._mutate_variant() and related evolutionary search logic.

Covers:
- preserve mode returns base config unchanged
- exploit / explore modes produce different hashes from base and from each other
- int types preserved, float floor enforced
- deterministic seed (same inputs → same mutation)
- champion threading: exploit mutations update when a better result appears mid-run
- _load_variants skips variants with no recognised parameter keys
"""

import copy
import hashlib
import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from research_loop import ResearchLoop, _hash_params, _RECOGNIZED_KEYS


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_loop(tmp_path) -> ResearchLoop:
    """Return a ResearchLoop pointed at a temp results dir."""
    return ResearchLoop(strategy_name="mean_reversion", runs=2, output_dir=tmp_path)


MR_VARIANT = {
    "name": "test_mr",
    "strategy": "mean_reversion",
    "changes": {
        "rsi_oversold": 30,
        "bb_std": 2.0,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 10.0,
    },
    "description": "test variant",
}

CHAMPION_PARAMS = {
    "rsi_oversold": 25,
    "bb_std": 1.8,
    "stop_loss_percent": 4.0,
    "take_profit_percent": 8.0,
}


# ── preserve mode ─────────────────────────────────────────────────────────────

def test_preserve_mode_returns_base_unchanged(tmp_path):
    """preserve mode must return a deep copy with identical changes dict."""
    loop = _make_loop(tmp_path)
    mutated = loop._mutate_variant(MR_VARIANT, iteration=0, variant_idx=0,
                                   champion_params=CHAMPION_PARAMS, mode="preserve")

    assert mutated["changes"] == MR_VARIANT["changes"]
    assert _hash_params(mutated["changes"]) == _hash_params(MR_VARIANT["changes"])


def test_preserve_mode_does_not_mutate_original(tmp_path):
    """_mutate_variant must deep-copy — original variant is not modified."""
    loop = _make_loop(tmp_path)
    original_changes = copy.deepcopy(MR_VARIANT["changes"])
    loop._mutate_variant(MR_VARIANT, iteration=0, variant_idx=0,
                         champion_params=CHAMPION_PARAMS, mode="preserve")
    assert MR_VARIANT["changes"] == original_changes


# ── exploit / explore produce different hashes ───────────────────────────────

def test_exploit_mode_differs_from_base(tmp_path):
    """exploit mutation should produce a different params_hash than the base."""
    loop = _make_loop(tmp_path)
    mutated = loop._mutate_variant(MR_VARIANT, iteration=2, variant_idx=0,
                                   champion_params=CHAMPION_PARAMS, mode="exploit")
    assert _hash_params(mutated["changes"]) != _hash_params(MR_VARIANT["changes"])


def test_explore_mode_differs_from_base(tmp_path):
    """explore mutation (±50%) should produce a different params_hash than base."""
    loop = _make_loop(tmp_path)
    mutated = loop._mutate_variant(MR_VARIANT, iteration=1, variant_idx=0,
                                   champion_params=CHAMPION_PARAMS, mode="explore")
    assert _hash_params(mutated["changes"]) != _hash_params(MR_VARIANT["changes"])


def test_exploit_and_explore_differ_from_each_other(tmp_path):
    """exploit and explore modes on the same variant/iteration should differ."""
    loop = _make_loop(tmp_path)
    exploit = loop._mutate_variant(MR_VARIANT, iteration=2, variant_idx=0,
                                   champion_params=CHAMPION_PARAMS, mode="exploit")
    explore = loop._mutate_variant(MR_VARIANT, iteration=2, variant_idx=0,
                                   champion_params=CHAMPION_PARAMS, mode="explore")
    assert _hash_params(exploit["changes"]) != _hash_params(explore["changes"])


# ── type preservation ─────────────────────────────────────────────────────────

def test_mutation_preserves_int_types(tmp_path):
    """Integer params must remain integers after mutation."""
    int_variant = {
        "name": "int_test",
        "strategy": "mean_reversion",
        "changes": {"rsi_oversold": 30, "bb_period": 20},
    }
    loop = _make_loop(tmp_path)
    for mode in ("exploit", "explore"):
        mutated = loop._mutate_variant(int_variant, iteration=2, variant_idx=0,
                                       champion_params=None, mode=mode)
        for k, v in mutated["changes"].items():
            assert isinstance(v, int), f"{k} should be int in mode={mode}, got {type(v)}"


def test_mutation_preserves_float_types(tmp_path):
    """Float params must remain floats after mutation."""
    float_variant = {
        "name": "float_test",
        "strategy": "mean_reversion",
        "changes": {"bb_std": 2.0, "stop_loss_percent": 5.0},
    }
    loop = _make_loop(tmp_path)
    for mode in ("exploit", "explore"):
        mutated = loop._mutate_variant(float_variant, iteration=2, variant_idx=0,
                                       champion_params=None, mode=mode)
        for k, v in mutated["changes"].items():
            assert isinstance(v, float), f"{k} should be float in mode={mode}, got {type(v)}"


def test_non_numeric_changes_pass_through_unchanged(tmp_path):
    """String values in changes (e.g. 'volatility_based') must not be mutated."""
    mixed_variant = {
        "name": "mixed_test",
        "strategy": "mean_reversion",
        "changes": {"rsi_oversold": 30, "mode_label": "aggressive"},
    }
    loop = _make_loop(tmp_path)
    mutated = loop._mutate_variant(mixed_variant, iteration=2, variant_idx=0,
                                   champion_params=None, mode="explore")
    assert mutated["changes"]["mode_label"] == "aggressive"


def test_int_params_minimum_one(tmp_path):
    """Mutated int params must never drop below 1."""
    tiny_variant = {
        "name": "tiny",
        "strategy": "mean_reversion",
        "changes": {"rsi_oversold": 1},
    }
    loop = _make_loop(tmp_path)
    for _ in range(20):  # run many times to catch unlucky seeds
        for mode in ("exploit", "explore"):
            mutated = loop._mutate_variant(tiny_variant, iteration=_ + 2, variant_idx=0,
                                           champion_params=None, mode=mode)
            assert mutated["changes"]["rsi_oversold"] >= 1


# ── reproducibility ───────────────────────────────────────────────────────────

def test_mutation_reproducible_with_same_inputs(tmp_path):
    """Same (variant, iteration, variant_idx, mode) always produces same output."""
    loop = _make_loop(tmp_path)
    result_a = loop._mutate_variant(MR_VARIANT, iteration=3, variant_idx=1,
                                    champion_params=CHAMPION_PARAMS, mode="exploit")
    result_b = loop._mutate_variant(MR_VARIANT, iteration=3, variant_idx=1,
                                    champion_params=CHAMPION_PARAMS, mode="exploit")
    assert result_a["changes"] == result_b["changes"]


def test_different_iterations_produce_different_mutations(tmp_path):
    """Iteration index must affect the mutation output."""
    loop = _make_loop(tmp_path)
    iter2 = loop._mutate_variant(MR_VARIANT, iteration=2, variant_idx=0,
                                  champion_params=CHAMPION_PARAMS, mode="exploit")
    iter3 = loop._mutate_variant(MR_VARIANT, iteration=3, variant_idx=0,
                                  champion_params=CHAMPION_PARAMS, mode="exploit")
    assert _hash_params(iter2["changes"]) != _hash_params(iter3["changes"])


# ── champion threading ────────────────────────────────────────────────────────

def test_exploit_uses_champion_params_as_base(tmp_path):
    """exploit mode should mutate from champion_params, not the base variant."""
    loop = _make_loop(tmp_path)

    # With champion
    with_champ = loop._mutate_variant(MR_VARIANT, iteration=2, variant_idx=0,
                                      champion_params=CHAMPION_PARAMS, mode="exploit")
    # Without champion (falls back to base changes)
    no_champ = loop._mutate_variant(MR_VARIANT, iteration=2, variant_idx=0,
                                    champion_params=None, mode="exploit")

    # The two should differ because they start from different bases
    assert _hash_params(with_champ["changes"]) != _hash_params(no_champ["changes"])


# ── _load_variants skips unrecognised changes ─────────────────────────────────

def test_load_variants_skips_unrecognised_changes(tmp_path, capsys):
    """Variants whose changes keys are all unrecognised must be excluded."""
    # Write a variant JSON with zero recognised keys for mean_reversion
    bad_variant = {
        "name": "bad",
        "strategy": "mean_reversion",
        "changes": {"dynamic_allocation": "volatility_based", "growth_base": 0.5},
        "description": "allocation variant — keys not consumed by mean_reversion",
    }
    good_variant = {
        "name": "good",
        "strategy": "mean_reversion",
        "changes": {"rsi_oversold": 30, "bb_std": 2.0},
        "description": "valid mean_reversion variant",
    }

    variants_dir = tmp_path / "strategies" / "variants"
    variants_dir.mkdir(parents=True)
    (variants_dir / "bad.json").write_text(json.dumps(bad_variant))
    (variants_dir / "good.json").write_text(json.dumps(good_variant))

    import research_loop as rl
    original_dir = rl.VARIANTS_DIR
    rl.VARIANTS_DIR = variants_dir
    try:
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=tmp_path)
        loaded = loop._load_variants()
    finally:
        rl.VARIANTS_DIR = original_dir

    names = [v["name"] for v in loaded]
    assert "good" in names, "valid variant should be loaded"
    assert "bad" not in names, "unrecognised-keys variant should be skipped"

    captured = capsys.readouterr()
    assert "bad.json" in captured.out
    assert "recognised" in captured.out.lower()
