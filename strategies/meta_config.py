"""
strategies/meta_config.py — TR-4 meta-strategy genome

Bare-bones meta object: named numeric knobs that control *when* the book uses
momentum vs mean-reversion, how hard confidence scales size, and the C·σ
deviation gate (recent move vs historical volatility).

Serialized as JSON on the champion (`meta_config` field). Nested leaf blocks
(`momentum`, `mean_reversion`) hold optional indicator params forwarded to
MetaStrategy's leaf strategies.

This module is pure data helpers — no I/O, no backtest imports.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

# Top-level numeric knobs the research loop may mutate (exploit/explore).
META_NUMERIC_KEYS: tuple[str, ...] = (
    "regime_window",
    "confidence_floor",
    "size_scale",
    "deviation_sigma_mult",  # C in |move| ≶ C · σ
    "sigma_lookback_bars",
    "index_vote_weight",
    "hurst_trend_min",
    "hurst_range_max",
    "adx_trend_min",
    # TR-META-SPLIT-CASH-1 family clips
    "mr_cash_clip",
    "momentum_cash_clip",
    "mr_min_ticket_frac",
    "min_shares",
)

# Nested leaf blocks (not mutated as a whole; their numeric children are).
LEAF_BLOCKS: tuple[str, ...] = ("momentum", "mean_reversion")

DEFAULT_META_CONFIG: Dict[str, Any] = {
    "regime_window": 120,
    "confidence_floor": 0.5,
    "size_scale": 1.0,
    # C in: prefer mean-reversion when |recent return| < C · σ(lookback)
    "deviation_sigma_mult": 2.0,
    "sigma_lookback_bars": 20,  # trading days; ~504 ≈ 2y if desired
    "index_vote_weight": 1.0,  # 0 = ignore macro vote; 1 = full vote (current)
    "hurst_trend_min": 0.55,
    "hurst_range_max": 0.45,
    "adx_trend_min": 25.0,
    "use_deviation_gate": True,
    # 5% min ticket / 0.10 MR clip ⇒ cash floor 50%. Momentum 0.70 clip, n=1 share.
    "use_family_cash_clips": True,
    "mr_cash_clip": 0.10,
    "momentum_cash_clip": 0.70,
    "mr_min_ticket_frac": 0.05,
    "min_shares": 1.0,
    "momentum": {},
    "mean_reversion": {},
}

# Structural floors / ceilings for mutated knobs (TR-PARAM-BOUNDS style).
_META_BOUNDS: Dict[str, tuple[float, float]] = {
    "regime_window": (30.0, 500.0),
    "confidence_floor": (0.5, 0.95),
    "size_scale": (0.25, 2.0),
    "deviation_sigma_mult": (0.5, 5.0),
    "sigma_lookback_bars": (10.0, 600.0),
    "index_vote_weight": (0.0, 1.0),
    "hurst_trend_min": (0.50, 0.70),
    "hurst_range_max": (0.30, 0.50),
    "adx_trend_min": (10.0, 40.0),
    "mr_cash_clip": (0.02, 0.30),
    "momentum_cash_clip": (0.20, 0.95),
    "mr_min_ticket_frac": (0.02, 0.12),
    "min_shares": (1.0, 10.0),
}

# Integer knobs after mutation.
_META_INT_KEYS = frozenset({"regime_window", "sigma_lookback_bars", "min_shares"})


def default_meta_config() -> Dict[str, Any]:
    """Return a deep copy of the default meta-config genome."""
    return copy.deepcopy(DEFAULT_META_CONFIG)


def normalize_meta_config(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Merge *raw* onto defaults; coerce known numeric types; preserve unknown keys.

    Nested momentum/mean_reversion dicts are shallow-merged onto empty defaults.
    """
    out = default_meta_config()
    if not raw:
        return out

    for key, value in raw.items():
        if key in LEAF_BLOCKS and isinstance(value, dict):
            base = out.get(key) if isinstance(out.get(key), dict) else {}
            merged = dict(base)
            merged.update(value)
            out[key] = merged
        else:
            out[key] = value

    # Coerce numerics
    for k in META_NUMERIC_KEYS:
        if k not in out:
            continue
        try:
            if k in _META_INT_KEYS:
                out[k] = int(round(float(out[k])))
            else:
                out[k] = float(out[k])
        except (TypeError, ValueError):
            out[k] = DEFAULT_META_CONFIG[k]

    out["use_deviation_gate"] = bool(out.get("use_deviation_gate", True))
    out["use_family_cash_clips"] = bool(out.get("use_family_cash_clips", True))

    # Ensure leaf blocks are dicts
    for leaf in LEAF_BLOCKS:
        if not isinstance(out.get(leaf), dict):
            out[leaf] = {}

    return out


def clamp_meta_numeric(key: str, value: float) -> float:
    """Clamp a meta numeric knob to its allowed range."""
    lo, hi = _META_BOUNDS.get(key, (None, None))
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    if key in _META_INT_KEYS:
        return float(int(round(value)))
    return float(value)


def mutate_meta_config(
    base: Dict[str, Any],
    *,
    scale: float,
    rng: Any,
    mode: str = "exploit",
) -> Dict[str, Any]:
    """
    Return a deep-copied meta-config with numeric knobs jittered by ±scale.

    mode:
      preserve — return normalize(base) unchanged (caller may still copy).
      exploit / explore — same numeric mutation; scale is chosen by the loop.
    Nested leaf numeric fields are also mutated when present.
    """
    meta = normalize_meta_config(base)
    if mode == "preserve":
        return meta

    for key in META_NUMERIC_KEYS:
        if key not in meta:
            continue
        try:
            base_val = float(meta[key])
        except (TypeError, ValueError):
            continue
        factor = 1.0 + rng.uniform(-scale, scale)
        meta[key] = clamp_meta_numeric(key, base_val * factor)

    # Nested leaf indicator params (optional)
    for leaf in LEAF_BLOCKS:
        block = meta.get(leaf)
        if not isinstance(block, dict):
            continue
        new_block: Dict[str, Any] = {}
        for k, v in block.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                new_block[k] = v
                continue
            factor = 1.0 + rng.uniform(-scale, scale)
            new_v = float(v) * factor
            if isinstance(v, int):
                new_block[k] = max(1, int(round(new_v)))
            else:
                new_block[k] = max(abs(float(v)) * 0.05, new_v)
        meta[leaf] = new_block

    # Keep hurst_range_max < hurst_trend_min
    if meta["hurst_range_max"] >= meta["hurst_trend_min"]:
        mid = (meta["hurst_range_max"] + meta["hurst_trend_min"]) / 2.0
        meta["hurst_range_max"] = clamp_meta_numeric("hurst_range_max", mid - 0.02)
        meta["hurst_trend_min"] = clamp_meta_numeric("hurst_trend_min", mid + 0.02)

    return meta


def meta_config_from_champion(champion: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract a meta-config genome from a champion JSON object.

    Prefers explicit ``meta_config``; otherwise wraps legacy leaf ``params`` +
    ``strategy`` into a default meta shell so exploit can still start.
    """
    if not champion:
        return default_meta_config()

    if isinstance(champion.get("meta_config"), dict):
        return normalize_meta_config(champion["meta_config"])

    # Legacy leaf champion → seed nested block matching strategy family
    meta = default_meta_config()
    params = champion.get("params") or {}
    if not isinstance(params, dict):
        params = {}
    strategy = str(champion.get("strategy") or "momentum")
    if strategy == "mean_reversion":
        meta["mean_reversion"] = dict(params)
    elif strategy == "meta":
        # params may already be a flat meta dict without nested field
        return normalize_meta_config(params if params else None)
    else:
        meta["momentum"] = dict(params)
    return meta


def variant_from_meta_config(
    meta: Dict[str, Any],
    *,
    name: str = "meta_genome",
) -> Dict[str, Any]:
    """Build a research_loop variant dict that _build_strategy_instance understands."""
    mc = normalize_meta_config(meta)
    return {
        "name": name,
        "strategy": "meta",
        "meta_config": mc,
        # changes stays empty for leaf-only mutators; meta lives in meta_config
        "changes": {},
        "description": "TR-4 meta-strategy genome",
    }


def list_mutable_keys(meta: Optional[Dict[str, Any]] = None) -> List[str]:
    """Debug helper: list top-level numeric keys present after normalize."""
    m = normalize_meta_config(meta)
    return [k for k in META_NUMERIC_KEYS if k in m]
