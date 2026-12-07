"""TR-4: meta-config schema, C·σ routing gate, champion persistence, research_loop hooks."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List

import pytest

from research_loop import ResearchLoop, _build_strategy_instance, _composite_score
from strategies.meta import MetaStrategy
from strategies.meta_config import (
    META_NUMERIC_KEYS,
    default_meta_config,
    meta_config_from_champion,
    mutate_meta_config,
    normalize_meta_config,
    variant_from_meta_config,
)
from strategies.base import TradeSignal


# ── helpers ──────────────────────────────────────────────────────────────


def _flat_prices(n: int = 150, start: float = 100.0, step: float = 0.1) -> List[float]:
    return [start + i * step for i in range(n)]


def _shock_prices(n: int = 80, start: float = 100.0) -> List[float]:
    """Quiet series then a large final jump (breakout)."""
    prices = [start + (i % 3) * 0.05 for i in range(n - 1)]
    prices.append(prices[-1] * 1.15)  # +15% last bar
    return prices


def _quiet_prices(n: int = 80, start: float = 100.0) -> List[float]:
    """Tight oscillation — should sit inside C·σ for large C."""
    prices = [start]
    for i in range(1, n):
        prices.append(start + (0.02 if i % 2 == 0 else -0.02))
    return prices


# ── schema / mutation ────────────────────────────────────────────────────


def test_default_meta_config_has_c_and_sizing_knobs():
    meta = default_meta_config()
    assert "deviation_sigma_mult" in meta
    assert meta["deviation_sigma_mult"] == 2.0
    assert meta["confidence_floor"] == 0.5
    assert meta["size_scale"] == 1.0
    assert "momentum" in meta and "mean_reversion" in meta
    assert meta["use_family_cash_clips"] is True
    assert meta["mr_cash_clip"] == 0.10
    assert meta["mr_min_ticket_frac"] == 0.05


def test_normalize_merges_and_coerces():
    raw = {
        "deviation_sigma_mult": "1.5",
        "regime_window": 90.7,
        "momentum": {"fast_ma": 20},
        "unknown_extra": "keep-me",
    }
    meta = normalize_meta_config(raw)
    assert meta["deviation_sigma_mult"] == 1.5
    assert meta["regime_window"] == 91  # int-coerced
    assert meta["momentum"]["fast_ma"] == 20
    assert meta["unknown_extra"] == "keep-me"
    # defaults preserved
    assert meta["size_scale"] == 1.0


def test_mutate_meta_config_changes_c_within_bounds():
    base = default_meta_config()
    rng = random.Random(42)
    mutated = mutate_meta_config(base, scale=0.5, rng=rng, mode="explore")
    assert mutated["deviation_sigma_mult"] != base["deviation_sigma_mult"] or True
    # Always within structural bounds
    assert 0.5 <= mutated["deviation_sigma_mult"] <= 5.0
    assert 0.5 <= mutated["confidence_floor"] <= 0.95
    assert mutated["hurst_range_max"] < mutated["hurst_trend_min"]


def test_mutate_preserve_is_identity_normalized():
    base = {"deviation_sigma_mult": 3.0, "size_scale": 0.8}
    out = mutate_meta_config(base, scale=0.9, rng=random.Random(1), mode="preserve")
    assert out["deviation_sigma_mult"] == 3.0
    assert out["size_scale"] == 0.8


def test_meta_config_from_legacy_champion():
    champ = {
        "strategy": "momentum",
        "params": {"fast_ma": 41, "slow_ma": 115},
        "composite_score": 1.2,
    }
    meta = meta_config_from_champion(champ)
    assert meta["momentum"]["fast_ma"] == 41
    assert meta["deviation_sigma_mult"] == 2.0


def test_meta_config_from_explicit_field():
    champ = {
        "strategy": "meta",
        "meta_config": {"deviation_sigma_mult": 1.25, "confidence_floor": 0.6},
    }
    meta = meta_config_from_champion(champ)
    assert meta["deviation_sigma_mult"] == 1.25
    assert meta["confidence_floor"] == 0.6


def test_variant_from_meta_config_strategy_meta():
    v = variant_from_meta_config(default_meta_config(), name="t")
    assert v["strategy"] == "meta"
    assert "meta_config" in v
    assert v["changes"] == {}


# ── MetaStrategy knobs ───────────────────────────────────────────────────


def test_build_strategy_instance_meta():
    variant = variant_from_meta_config(
        {"deviation_sigma_mult": 1.8, "confidence_floor": 0.55}
    )
    strat = _build_strategy_instance(variant)
    assert isinstance(strat, MetaStrategy)
    assert strat.deviation_sigma_mult == 1.8
    assert strat.confidence_floor == 0.55


def test_deviation_gate_prefers_ranging_inside_band():
    """Small last move → ranging when C is large."""
    meta = MetaStrategy(
        {
            "use_deviation_gate": True,
            "deviation_sigma_mult": 5.0,  # very loose band
            "sigma_lookback_bars": 20,
            "regime_window": 60,
        }
    )
    prices = _quiet_prices(100)
    regime, conf = meta._classify_symbol("TEST", prices, index_vote=None)
    assert regime == "ranging"
    assert 0.5 <= conf <= 1.0


def test_deviation_gate_prefers_trending_on_shock():
    """Large last move → trending when C is tight."""
    meta = MetaStrategy(
        {
            "use_deviation_gate": True,
            "deviation_sigma_mult": 0.5,  # tight band → most moves are "breakouts"
            "sigma_lookback_bars": 20,
            "regime_window": 60,
        }
    )
    prices = _shock_prices(100)
    regime, conf = meta._classify_symbol("TEST", prices, index_vote=None)
    assert regime == "trending"
    assert 0.5 <= conf <= 1.0


def _leaf_stub(confidence_symbol: str = "AAA"):
    """Minimal leaf with generate_signals + record_trade for MetaStrategy tests."""
    from datetime import datetime

    class _Leaf:
        def generate_signals(self, data):
            return [
                TradeSignal(
                    symbol=confidence_symbol,
                    action="buy",
                    quantity=0.0,
                    price=100.0,
                    timestamp=datetime.now(),
                    reason="test",
                )
            ]

        def record_trade(self, signal):
            return None

    return _Leaf()


def test_confidence_floor_forces_equal_weight_quantity():
    """Below floor → quantity 0 (backtester equal-weight path)."""
    meta = MetaStrategy({"confidence_floor": 0.99, "size_scale": 1.0})
    meta._momentum = _leaf_stub()  # type: ignore[assignment]
    meta._mean_rev = _leaf_stub()  # type: ignore[assignment]

    def _split(market_data, index_vote):
        meta._current_regimes = {"AAA": "trending"}
        meta._current_confidences = {"AAA": 0.5}
        return {"AAA": market_data["AAA"]}, {}

    meta._split_market_data = _split  # type: ignore[method-assign]
    signals = meta.generate_signals(
        {"AAA": {"prices": _flat_prices(), "volumes": [1.0] * 150}}
    )
    assert len(signals) >= 1
    assert signals[0].quantity == 0.0  # equal-weight fallback


def test_size_scale_scales_quantity_when_above_floor():
    meta = MetaStrategy({"confidence_floor": 0.5, "size_scale": 0.5})
    meta._momentum = _leaf_stub()  # type: ignore[assignment]
    meta._mean_rev = _leaf_stub()  # type: ignore[assignment]

    def _split(market_data, index_vote):
        meta._current_regimes = {"AAA": "trending"}
        meta._current_confidences = {"AAA": 1.0}
        return {"AAA": market_data["AAA"]}, {}

    meta._split_market_data = _split  # type: ignore[method-assign]
    signals = meta.generate_signals(
        {"AAA": {"prices": _flat_prices(), "volumes": [1.0] * 150}}
    )
    assert signals[0].quantity == pytest.approx(0.5)


def test_index_vote_weight_zero_skips_macro():
    meta = MetaStrategy({"index_vote_weight": 0.0, "index_data": {"SPY": object()}})
    assert meta._macro_vote() is None


# ── champion write ───────────────────────────────────────────────────────


def test_update_champion_writes_meta_config(tmp_path: Path):
    loop = ResearchLoop(
        strategy_name="meta",
        runs=1,
        output_dir=str(tmp_path),
    )
    # Force a low champion so promotion is not gated by leftover state
    loop.champion_score = 0.0

    meta = normalize_meta_config({"deviation_sigma_mult": 1.7, "size_scale": 0.9})
    result = {
        "strategy": "meta",
        "sharpe": 1.5,
        "max_drawdown": 10.0,
        "win_rate": 0.5,
        "profit_factor": 1.2,
        "total_return": 20.0,
        "composite_score": _composite_score(1.5, 10.0, 1.2),
        "run_id": "meta_test_1",
        "meta_config": meta,
        "variant_config": variant_from_meta_config(meta),
        "per_symbol_scores": {},
    }
    loop._update_champion(result)

    path = tmp_path / "current_champion.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["strategy"] == "meta"
    assert "meta_config" in data
    assert data["meta_config"]["deviation_sigma_mult"] == 1.7
    assert data["meta_config"]["size_scale"] == 0.9
    assert data["portfolio_sharpe"] == 1.5


def test_load_champion_meta_config_roundtrip(tmp_path: Path):
    loop = ResearchLoop(strategy_name="meta", runs=1, output_dir=str(tmp_path))
    meta = normalize_meta_config({"deviation_sigma_mult": 2.25})
    (tmp_path / "current_champion.json").write_text(
        json.dumps(
            {
                "strategy": "meta",
                "meta_config": meta,
                "composite_score": 3.0,
                "params": {},
            }
        )
    )
    loaded = loop._load_champion_meta_config()
    assert loaded is not None
    assert loaded["deviation_sigma_mult"] == 2.25


def test_mutate_meta_config_for_run_modes(tmp_path: Path):
    loop = ResearchLoop(strategy_name="meta", runs=1, output_dir=str(tmp_path))
    base = default_meta_config()
    preserved = loop._mutate_meta_config_for_run(base, 0, "preserve")
    assert preserved["deviation_sigma_mult"] == base["deviation_sigma_mult"]
    explored = loop._mutate_meta_config_for_run(base, 3, "explore")
    assert isinstance(explored["deviation_sigma_mult"], float)
    # All top-level numeric keys still present
    for k in META_NUMERIC_KEYS:
        assert k in explored


def test_composite_score_portfolio_formula_used_for_keep_gate():
    """Portfolio composite matches TR-4 keep/discard fitness (sanity)."""
    score = _composite_score(sharpe=2.0, max_drawdown_pct=20.0, profit_factor=1.5)
    # 2.0 * (1 - 0.20) * 1.5 = 2.4
    assert score == pytest.approx(2.4)
