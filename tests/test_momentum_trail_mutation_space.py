"""Tests for the trail-stop rework's mutation-space wiring (RFC resolved 2026-07-17).

Covers:
  - trailing_stop_pct and trim_fraction are in _RECOGNIZED_KEYS["momentum"], so
    research variants that mutate them aren't silently filtered out.
  - _build_strategy_instance() actually threads trailing_stop_pct, trim_fraction,
    AND stop_loss_percent (a pre-existing gap found alongside this work — it was
    already "recognized" but never wired through) into MomentumStrategy's config.
  - Defaults match MomentumStrategy's own class defaults when a key is absent
    from changes, so an unmutated variant behaves identically to before.
"""

from research_loop import _RECOGNIZED_KEYS, _build_strategy_instance


class TestRecognizedKeys:
    def test_trailing_stop_pct_recognized_for_momentum(self):
        assert "trailing_stop_pct" in _RECOGNIZED_KEYS["momentum"]

    def test_trim_fraction_recognized_for_momentum(self):
        assert "trim_fraction" in _RECOGNIZED_KEYS["momentum"]

    def test_stop_loss_percent_still_recognized_for_momentum(self):
        assert "stop_loss_percent" in _RECOGNIZED_KEYS["momentum"]


class TestBuildStrategyInstanceThreadsTrailParams:
    def test_trailing_stop_pct_threaded_through(self):
        variant_config = {
            "strategy": "momentum",
            "changes": {"trailing_stop_pct": 7.5},
        }
        strategy = _build_strategy_instance(variant_config)
        assert strategy.trailing_stop_pct == 7.5

    def test_trim_fraction_threaded_through(self):
        variant_config = {
            "strategy": "momentum",
            "changes": {"trim_fraction": 0.25},
        }
        strategy = _build_strategy_instance(variant_config)
        assert strategy.trim_fraction == 0.25

    def test_stop_loss_percent_threaded_through(self):
        """Pre-existing gap fixed alongside this rework: stop_loss_percent was
        already in _RECOGNIZED_KEYS but never appeared in the momentum config
        dict, so a variant's mutation silently had zero effect (always fell
        back to MomentumStrategy's class default)."""
        variant_config = {
            "strategy": "momentum",
            "changes": {"stop_loss_percent": 3.0},
        }
        strategy = _build_strategy_instance(variant_config)
        assert strategy.stop_loss_percent == 3.0

    def test_defaults_match_class_defaults_when_unspecified(self):
        """A variant that doesn't mutate these keys must produce a strategy
        identical to MomentumStrategy's own class defaults — no accidental
        behavior change for existing/unmutated variants."""
        variant_config = {
            "strategy": "momentum",
            "changes": {"fast_ma": 50, "slow_ma": 200},
        }
        strategy = _build_strategy_instance(variant_config)
        assert strategy.stop_loss_percent == 8.0
        assert strategy.trailing_stop_pct == 5.0
        assert strategy.trim_fraction == 0.4

    def test_all_three_mutated_together(self):
        variant_config = {
            "strategy": "momentum",
            "changes": {
                "stop_loss_percent": 6.0,
                "trailing_stop_pct": 4.0,
                "trim_fraction": 0.5,
            },
        }
        strategy = _build_strategy_instance(variant_config)
        assert strategy.stop_loss_percent == 6.0
        assert strategy.trailing_stop_pct == 4.0
        assert strategy.trim_fraction == 0.5
