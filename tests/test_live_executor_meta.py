"""Live executor MetaStrategy path (TR-4 live migration)."""

from live_executor import (
    build_strategy_from_champion,
    champion_uses_meta,
)
from strategies.meta import MetaStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy


def test_champion_uses_meta_opt_in_only():
    assert champion_uses_meta({"strategy": "meta"}) is True
    assert champion_uses_meta({"strategy": "META"}) is True
    # Nested meta_config alone must not flip leaf champions
    assert champion_uses_meta({"strategy": "momentum", "meta_config": {"size_scale": 1.0}}) is False
    assert champion_uses_meta({"strategy": "mean_reversion"}) is False


def test_build_meta_strategy_from_champion():
    champ = {
        "strategy": "meta",
        "meta_config": {
            "deviation_sigma_mult": 1.75,
            "confidence_floor": 0.55,
            "momentum": {"fast_ma": 50, "slow_ma": 200},
            "mean_reversion": {"bb_length": 20},
        },
    }
    s = build_strategy_from_champion(champ)
    assert isinstance(s, MetaStrategy)
    assert s.deviation_sigma_mult == 1.75
    assert s.confidence_floor == 0.55


def test_build_leaf_strategies_unchanged():
    m = build_strategy_from_champion({"strategy": "momentum", "params": {"fast_ma": 20}})
    assert isinstance(m, MomentumStrategy)
    r = build_strategy_from_champion(
        {"strategy": "mean_reversion", "params": {"bb_length": 20}}
    )
    assert isinstance(r, MeanReversionStrategy)
