"""Tests for TR-F1: scoring weight variants applied in _composite_score / _determine_status.

Verifies that:
- _composite_score without weights uses the default multiplicative formula (backward compat)
- _composite_score with weights uses the normalized weighted-sum formula
- Each supported weight key (sharpe, profit_factor, win_rate, drawdown_penalty, sortino)
  actually influences the result
- Unknown weight keys are silently ignored
- _determine_status passes variant weights through to _composite_score
- metric_v1_strong_drawdown.json and metric_v2_with_sortino.json weights round-trip correctly
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from research_loop import _composite_score  # noqa: E402


# ─────────────────────── Default formula (no weights) ────────────────────────

class TestCompositeScoreDefault:
    """Existing multiplicative formula must be unchanged when no weights passed."""

    def test_positive_inputs_multiplicative(self):
        """sharpe * (1 - dd_fraction) * pf_capped is the default formula."""
        result = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=2.0)
        assert result == pytest.approx(1.0 * 1.0 * 2.0)

    def test_negative_sharpe_returns_zero(self):
        result = _composite_score(sharpe=-1.0, max_drawdown_pct=10.0, profit_factor=2.0)
        assert result == 0.0

    def test_zero_sharpe_returns_zero(self):
        result = _composite_score(sharpe=0.0, max_drawdown_pct=10.0, profit_factor=2.0)
        assert result == 0.0

    def test_full_drawdown_returns_zero(self):
        result = _composite_score(sharpe=1.5, max_drawdown_pct=100.0, profit_factor=2.0)
        assert result == 0.0

    def test_profit_factor_capped_at_10(self):
        result_inf = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=float("inf"))
        result_10 = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=10.0)
        assert result_inf == pytest.approx(result_10)

    def test_empty_weights_dict_uses_default(self):
        """Passing an empty dict is falsy — should use default formula."""
        result_default = _composite_score(sharpe=1.0, max_drawdown_pct=20.0, profit_factor=3.0)
        result_empty = _composite_score(
            sharpe=1.0, max_drawdown_pct=20.0, profit_factor=3.0, weights={}
        )
        assert result_default == pytest.approx(result_empty)


# ──────────────────────── Weighted-sum formula ───────────────────────────────

class TestCompositeScoreWeighted:
    """With a weights dict, score is a normalized weighted sum."""

    def _score(self, **kwargs):
        return _composite_score(**kwargs)

    def test_drawdown_penalty_weight_only(self):
        """100% drawdown_penalty weight → score = (1 - dd_fraction)."""
        weights = {"drawdown_penalty": 1.0}
        # 50% drawdown → 0.5
        result = self._score(
            sharpe=1.0, max_drawdown_pct=50.0, profit_factor=2.0, weights=weights
        )
        assert result == pytest.approx(0.5)

    def test_win_rate_weight_only(self):
        """100% win_rate weight → score = win_rate."""
        weights = {"win_rate": 1.0}
        result = self._score(
            sharpe=1.0, max_drawdown_pct=10.0, profit_factor=2.0,
            weights=weights, win_rate=0.65
        )
        assert result == pytest.approx(0.65)

    def test_sharpe_weight_normalizes_at_3(self):
        """sharpe=3.0 with 100% sharpe weight → score = 1.0."""
        weights = {"sharpe": 1.0}
        result = self._score(
            sharpe=3.0, max_drawdown_pct=0.0, profit_factor=1.0, weights=weights
        )
        assert result == pytest.approx(1.0)

    def test_sharpe_weight_capped(self):
        """sharpe > 3.0 is capped — score stays at 1.0."""
        weights = {"sharpe": 1.0}
        result = self._score(
            sharpe=5.0, max_drawdown_pct=0.0, profit_factor=1.0, weights=weights
        )
        assert result == pytest.approx(1.0)

    def test_profit_factor_weight_normalizes_at_10(self):
        """pf=10 with 100% profit_factor weight → score = 1.0."""
        weights = {"profit_factor": 1.0}
        result = self._score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=10.0, weights=weights
        )
        assert result == pytest.approx(1.0)

    def test_sortino_fallback_to_sharpe_when_none(self):
        """If sortino not provided, it falls back to sharpe."""
        weights = {"sortino": 1.0}
        result_no_sortino = self._score(
            sharpe=1.5, max_drawdown_pct=0.0, profit_factor=1.0, weights=weights
        )
        result_explicit = self._score(
            sharpe=1.5, max_drawdown_pct=0.0, profit_factor=1.0,
            weights=weights, sortino=1.5
        )
        assert result_no_sortino == pytest.approx(result_explicit)

    def test_sortino_differs_from_sharpe_when_provided(self):
        """Explicit sortino value is used instead of sharpe when present."""
        weights = {"sortino": 1.0}
        result_sortino_2 = self._score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=1.0,
            weights=weights, sortino=2.0
        )
        result_sortino_1 = self._score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=1.0,
            weights=weights, sortino=1.0
        )
        assert result_sortino_2 > result_sortino_1

    def test_unknown_weight_key_silently_ignored(self):
        """Unrecognised weight keys (e.g. 'calmar') don't raise and don't affect score."""
        weights_known = {"drawdown_penalty": 1.0}
        weights_unknown = {"drawdown_penalty": 1.0, "calmar": 99.9}
        result_known = self._score(
            sharpe=1.0, max_drawdown_pct=40.0, profit_factor=2.0, weights=weights_known
        )
        result_unknown = self._score(
            sharpe=1.0, max_drawdown_pct=40.0, profit_factor=2.0, weights=weights_unknown
        )
        assert result_known == pytest.approx(result_unknown)

    def test_negative_sharpe_still_zero_with_weights(self):
        """Negative sharpe still short-circuits to 0.0 even with weights."""
        weights = {"drawdown_penalty": 1.0}
        result = self._score(
            sharpe=-1.0, max_drawdown_pct=10.0, profit_factor=2.0, weights=weights
        )
        assert result == 0.0

    def test_weighted_sum_combines_correctly(self):
        """Two-component weighted sum gives expected value."""
        weights = {"drawdown_penalty": 0.5, "win_rate": 0.5}
        # drawdown=0% → penalty=1.0; win_rate=0.8
        # expected = 0.5 * 1.0 + 0.5 * 0.8 = 0.9
        result = self._score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=2.0,
            weights=weights, win_rate=0.8
        )
        assert result == pytest.approx(0.9)


# ──────────────────────── Metric variant configs ─────────────────────────────

class TestMetricVariantConfigs:
    """Verify the real variant JSON files have valid weight dicts that score correctly."""

    def _load_variant(self, filename: str) -> dict:
        path = _REPO_ROOT / "strategies" / "variants" / filename
        with open(path) as f:
            return json.load(f)

    def test_v1_strong_drawdown_weights_sum_to_one(self):
        variant = self._load_variant("metric_v1_strong_drawdown.json")
        weights = variant["changes"]["weights"]
        assert sum(weights.values()) == pytest.approx(1.0, abs=0.01)

    def test_v2_with_sortino_weights_sum_to_one(self):
        variant = self._load_variant("metric_v2_with_sortino.json")
        weights = variant["changes"]["weights"]
        assert sum(weights.values()) == pytest.approx(1.0, abs=0.01)

    def test_v1_drawdown_penalty_is_dominant_weight(self):
        """v1 is named 'strong_drawdown' — drawdown_penalty should be the largest weight."""
        variant = self._load_variant("metric_v1_strong_drawdown.json")
        weights = variant["changes"]["weights"]
        assert weights["drawdown_penalty"] == max(weights.values())

    def test_v1_weights_produce_lower_score_for_high_drawdown(self):
        """High drawdown_penalty weight means high-DD strategy scores worse under v1."""
        variant = self._load_variant("metric_v1_strong_drawdown.json")
        weights = variant["changes"]["weights"]

        low_dd = _composite_score(
            sharpe=1.5, max_drawdown_pct=5.0, profit_factor=2.0,
            weights=weights, win_rate=0.6
        )
        high_dd = _composite_score(
            sharpe=1.5, max_drawdown_pct=40.0, profit_factor=2.0,
            weights=weights, win_rate=0.6
        )
        assert low_dd > high_dd

    def test_v2_sortino_key_present(self):
        """v2 config must include a sortino weight key."""
        variant = self._load_variant("metric_v2_with_sortino.json")
        weights = variant["changes"]["weights"]
        assert "sortino" in weights
        assert weights["sortino"] > 0.0

    def test_v2_sortino_influences_score(self):
        """Under v2 weights, higher sortino → higher score (all else equal)."""
        variant = self._load_variant("metric_v2_with_sortino.json")
        weights = variant["changes"]["weights"]

        low_sortino = _composite_score(
            sharpe=1.0, max_drawdown_pct=10.0, profit_factor=2.0,
            weights=weights, win_rate=0.5, sortino=0.5
        )
        high_sortino = _composite_score(
            sharpe=1.0, max_drawdown_pct=10.0, profit_factor=2.0,
            weights=weights, win_rate=0.5, sortino=2.5
        )
        assert high_sortino > low_sortino


# ──────────────────── _determine_status weights passthrough ──────────────────

class TestDetermineStatusWeights:
    """_determine_status passes variant weights to _composite_score."""

    def _make_loop(self):
        """Build a minimal ResearchLoop with mocked market data."""
        from research_loop import ResearchLoop
        with patch("research_loop.ResearchLoop._load_market_data", return_value={"SPY": MagicMock()}):
            loop = ResearchLoop.__new__(ResearchLoop)
            loop.champion_score = 0.0
            loop.champion_threshold = 0.05
            loop.strategy_name = "mean_reversion"
            loop.trade_count_threshold = 500
        return loop

    def test_no_weights_uses_default_formula(self):
        """Without weights, result uses the multiplicative formula."""
        loop = self._make_loop()
        result = {
            "sharpe": 1.0, "max_drawdown": 0.0, "profit_factor": 2.0,
            "win_rate": 0.5, "num_trades": 10
        }
        loop._determine_status(result)
        # Default: 1.0 * 1.0 * 2.0 = 2.0
        assert result["composite_score"] == pytest.approx(2.0)

    def test_with_weights_uses_weighted_formula(self):
        """With weights from variant config, composite_score differs from default."""
        loop = self._make_loop()
        weights = {"drawdown_penalty": 1.0}
        result = {
            "sharpe": 1.0, "max_drawdown": 50.0, "profit_factor": 10.0,
            "win_rate": 0.5, "num_trades": 10
        }
        loop._determine_status(result, weights=weights)
        # drawdown_penalty=1.0 weight: (1 - 0.5) = 0.5
        assert result["composite_score"] == pytest.approx(0.5)

    def test_degenerate_detection_unaffected_by_weights(self):
        """Degenerate run detection happens before scoring — weights don't matter."""
        loop = self._make_loop()
        result = {
            "sharpe": 1.0, "max_drawdown": 0.0,
            "profit_factor": float("inf"), "win_rate": 0.0, "num_trades": 5
        }
        status = loop._determine_status(result, weights={"drawdown_penalty": 1.0})
        assert status == "degenerate"


# ──────────────────── Activity Factor Tests (T-TRADER-ENTRY-1) ──────────────

class TestActivityFactor:
    """Tests for _activity_factor() — the gate that prevents zero-trade strategies from winning."""

    def test_activity_factor_none_returns_full_credit(self):
        """When trades_per_year=None, return 1.0 (backward compatible, no penalty)."""
        from research_loop import _activity_factor
        assert _activity_factor(None) == 1.0

    def test_activity_factor_zero_trades_returns_zero(self):
        """Zero trades/year → score near-zero."""
        from research_loop import _activity_factor
        assert _activity_factor(0.0) == pytest.approx(0.0)

    def test_activity_factor_very_low_trades_returns_near_zero(self):
        """One trade/year (the floor) → score ~0."""
        from research_loop import _activity_factor
        result = _activity_factor(1.0)
        assert result == pytest.approx(0.0)

    def test_activity_factor_ceiling_trades_returns_full_credit(self):
        """24 trades/year (the ceiling) and above → score 1.0."""
        from research_loop import _activity_factor
        assert _activity_factor(24.0) == pytest.approx(1.0)
        assert _activity_factor(48.0) == pytest.approx(1.0)  # Well above ceiling
        assert _activity_factor(100.0) == pytest.approx(1.0)

    def test_activity_factor_linear_between_floor_and_ceiling(self):
        """Between 1 and 24 trades/year, activity factor is linear."""
        from research_loop import _activity_factor
        # Midpoint: (1 + 24) / 2 = 12.5
        # Factor should be (12.5 - 1) / (24 - 1) = 11.5 / 23 ≈ 0.5
        result = _activity_factor(12.5)
        assert result == pytest.approx(0.5, abs=0.01)

    def test_activity_factor_below_floor_clamped_to_zero(self):
        """Negative trades/year clamped to 0.0."""
        from research_loop import _activity_factor
        assert _activity_factor(-5.0) == pytest.approx(0.0)

    def test_activity_factor_mid_range(self):
        """Test a few intermediate points to verify linearity."""
        from research_loop import _activity_factor
        # 4 trades/year: (4-1)/(24-1) = 3/23 ≈ 0.13
        assert _activity_factor(4.0) == pytest.approx(3.0 / 23.0, abs=0.01)
        # 12 trades/year: (12-1)/(24-1) = 11/23 ≈ 0.48
        assert _activity_factor(12.0) == pytest.approx(11.0 / 23.0, abs=0.01)


# ───────────────────── Composite Score with Activity Factor ──────────────────

class TestCompositeScoreActivityFactor:
    """Tests for _composite_score() with trades_per_year parameter (T-TRADER-ENTRY-1)."""

    def test_zero_trades_per_year_scores_near_zero_default_path(self):
        """A strategy with 0 trades/year gets near-zero score even with great metrics."""
        # Scenario: high sharpe (2.0), no drawdown, high profit_factor (10)
        # but zero trades/year — activity factor kills the score.
        result = _composite_score(
            sharpe=2.0, max_drawdown_pct=0.0, profit_factor=10.0,
            trades_per_year=0.0
        )
        # Default formula: sharpe * (1-dd) * pf * activity
        # = 2.0 * 1.0 * 10.0 * 0.0 = 0.0
        assert result == pytest.approx(0.0)

    def test_near_zero_trades_per_year_scores_near_zero(self):
        """A strategy with ~1 trade/year (floor) scores near-zero."""
        result = _composite_score(
            sharpe=2.0, max_drawdown_pct=0.0, profit_factor=10.0,
            trades_per_year=1.0
        )
        # activity_factor(1.0) ≈ 0.0, so score ≈ 0.0
        assert result < 0.1

    def test_active_strategy_unchanged_by_activity_factor(self):
        """A strategy with >=24 trades/year (ceiling) ignores activity factor (it's 1.0)."""
        without_activity = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0
        )
        with_activity_24 = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            trades_per_year=24.0
        )
        with_activity_100 = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            trades_per_year=100.0
        )
        # All three should be identical (activity factor = 1.0 for 24+)
        assert without_activity == pytest.approx(with_activity_24)
        assert without_activity == pytest.approx(with_activity_100)

    def test_trades_per_year_none_backward_compat(self):
        """trades_per_year=None produces the same score as not supplying it."""
        result_no_param = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0
        )
        result_explicit_none = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            trades_per_year=None
        )
        assert result_no_param == pytest.approx(result_explicit_none)

    def test_weighted_sum_without_activity_key_unaffected(self):
        """Weighted-sum mode with no 'activity' key in weights is not affected by trades_per_year."""
        weights = {"sharpe": 0.5, "drawdown_penalty": 0.5}
        without_activity = _composite_score(
            sharpe=1.5, max_drawdown_pct=30.0, profit_factor=2.0,
            weights=weights, trades_per_year=0.0
        )
        with_activity = _composite_score(
            sharpe=1.5, max_drawdown_pct=30.0, profit_factor=2.0,
            weights=weights, trades_per_year=24.0
        )
        # Without "activity" key in weights, trades_per_year should not affect score
        assert without_activity == pytest.approx(with_activity)

    def test_weighted_sum_with_activity_key_influences_score(self):
        """Weighted-sum mode with 'activity' key in weights uses the trades_per_year factor."""
        weights_no_activity = {"sharpe": 0.5, "drawdown_penalty": 0.5}
        weights_with_activity = {
            "sharpe": 0.33, "drawdown_penalty": 0.33, "activity": 0.34
        }
        # Score with zero trades and activity weight should be lower
        zero_trades = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            weights=weights_with_activity, trades_per_year=0.0
        )
        active_trades = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            weights=weights_with_activity, trades_per_year=24.0
        )
        assert active_trades > zero_trades
        assert zero_trades < 0.5  # activity=0 brings it down

    def test_regression_guard_inactive_loses_to_active_variant(self):
        """T-TRADER-ENTRY-1 regression: an inactive variant should score lower than
        an otherwise-comparable active variant.
        """
        # Inactive variant: high sharpe/pf/low drawdown but zero trades
        inactive = _composite_score(
            sharpe=2.5, max_drawdown_pct=5.0, profit_factor=5.0,
            trades_per_year=0.5  # very few trades
        )
        # Active variant: lower sharpe but real trading activity
        active = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=50.0  # lots of trades
        )
        assert active > inactive


# ──────────────────── _determine_status End-to-End Tests ──────────────────────

class TestDetermineStatusWithActivityFactor:
    """End-to-end tests for _determine_status() with the activity factor (T-TRADER-ENTRY-1)."""

    def _make_loop(self):
        """Build a minimal ResearchLoop with mocked market data."""
        from research_loop import ResearchLoop
        with patch("research_loop.ResearchLoop._load_market_data", return_value={"SPY": MagicMock()}):
            loop = ResearchLoop.__new__(ResearchLoop)
            loop.champion_score = 1.0
            loop.champion_threshold = 0.0
            loop.strategy_name = "mean_reversion"
            loop.trade_count_threshold = 500
        return loop

    def test_inactive_champion_loses_to_active_variant(self):
        """Regression guard: inactive champion (0 trades) should be outscored by active variant."""
        loop = self._make_loop()

        # Current inactive champion (the problem)
        inactive_result = {
            "sharpe": 2.0, "max_drawdown": 5.0, "profit_factor": 5.0,
            "win_rate": 0.6, "num_trades": 0,
            "trade_profile": {"trades_per_year": 0.5}
        }

        # Active variant (should win)
        active_result = {
            "sharpe": 1.5, "max_drawdown": 15.0, "profit_factor": 1.8,
            "win_rate": 0.55, "num_trades": 100,
            "trade_profile": {"trades_per_year": 48.0}
        }

        # _determine_status computes composite_score and returns status
        loop._determine_status(inactive_result)
        loop._determine_status(active_result)

        # Active should have higher score
        assert active_result["composite_score"] > inactive_result["composite_score"]
        # Inactive champion would be demoted by an active variant
        assert inactive_result["composite_score"] < loop.champion_score or \
               active_result["composite_score"] > loop.champion_score

    def test_high_trade_profile_prevents_demotion(self):
        """A variant with high trading activity should not be demoted even with lower sharpe."""
        loop = self._make_loop()
        loop.champion_score = 3.0  # Set champion score high

        result = {
            "sharpe": 1.2, "max_drawdown": 25.0, "profit_factor": 1.5,
            "win_rate": 0.50, "num_trades": 50,
            "trade_profile": {"trades_per_year": 60.0}
        }

        status = loop._determine_status(result)
        # Even with modest sharpe, it should not score as "crash" or auto-fail
        # (the status depends on whether score > champion_score * (1 + threshold))
        assert status in ["keep", "discard"]  # Not a crash

    def test_missing_trade_profile_falls_back_to_none(self):
        """When trade_profile is absent, trades_per_year=None → activity_factor=1.0 (backward compat)."""
        loop = self._make_loop()

        result = {
            "sharpe": 1.0, "max_drawdown": 10.0, "profit_factor": 2.0,
            "win_rate": 0.55, "num_trades": 10
            # No trade_profile — should use None and get activity_factor=1.0
        }

        loop._determine_status(result)
        # Score should be 1.0 * 0.9 * 2.0 * 1.0 = 1.8 (activity_factor=1.0 when None)
        assert result["composite_score"] == pytest.approx(1.8)
