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
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from research_loop import (
    _ACTIVITY_HIGH_HALF_TPY,
    _ACTIVITY_LOW_HALF_TPY,
    _ACTIVITY_N_HIGH,
    _ACTIVITY_N_LOW,
    _ACTIVITY_PEAK_TPY,
    _ACTIVITY_SHAPE,
    _PF_WEIGHT_SCALE,
    _PF_ZERO_LOSS_SENTINEL,
    _activity_factor,
    _composite_score,
    _exponential_activity,
    _hill_activity,
)

# ─────────────────────── Default formula (no weights) ────────────────────────

class TestCompositeScoreDefault:
    """Existing multiplicative formula must be unchanged when no weights passed."""

    def test_positive_inputs_multiplicative(self):
        """sharpe * (1 - dd_fraction) * profit_factor is the default formula."""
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

    def test_infinity_profit_factor_is_finite_and_not_the_retired_cap(self):
        """+inf (zero losses) uses a finite sentinel that is not 10.0 (TR-PF-TAPER-1)."""
        result_inf = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=float("inf"))
        result_10 = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=10.0)
        assert result_inf == pytest.approx(_PF_ZERO_LOSS_SENTINEL)
        assert math.isfinite(result_inf)
        assert result_inf != pytest.approx(result_10)
        assert _PF_ZERO_LOSS_SENTINEL != 10.0

    def test_empty_weights_dict_uses_default(self):
        """Passing an empty dict is falsy — should use default formula."""
        result_default = _composite_score(sharpe=1.0, max_drawdown_pct=20.0, profit_factor=3.0)
        result_empty = _composite_score(
            sharpe=1.0, max_drawdown_pct=20.0, profit_factor=3.0, weights={}
        )
        assert result_default == pytest.approx(result_empty)


class TestPfLaplaceZeroLoss:
    """T-TRADER-PF-LAPLACE-1: zero-loss books score PF = num_trades (Laplace)."""

    def test_zero_loss_book_scores_pf_equal_to_num_trades(self):
        score = _composite_score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=float("inf"), num_trades=4
        )
        assert score == pytest.approx(4.0)

    def test_deeper_zero_loss_book_scores_higher(self):
        shallow = _composite_score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=float("inf"), num_trades=4
        )
        deep = _composite_score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=float("inf"), num_trades=100
        )
        assert deep == pytest.approx(100.0)
        assert deep > shallow

    @pytest.mark.parametrize("unknown", [None, 0])
    def test_unknown_num_trades_falls_back_to_sentinel(self, unknown):
        score = _composite_score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=float("inf"), num_trades=unknown
        )
        assert score == pytest.approx(_PF_ZERO_LOSS_SENTINEL)

    def test_finite_pf_ignores_num_trades(self):
        """Books with losing trades keep raw measured PF (TR-PF-TAPER-1 untouched)."""
        with_n = _composite_score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=2.5, num_trades=50
        )
        without_n = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=2.5)
        assert with_n == pytest.approx(2.5)
        assert with_n == pytest.approx(without_n)

    def test_weighted_path_uses_laplace_pf(self):
        score = _composite_score(
            sharpe=1.0,
            max_drawdown_pct=0.0,
            profit_factor=float("inf"),
            weights={"profit_factor": 1.0},
            num_trades=4,
        )
        assert score == pytest.approx(4.0 / _PF_WEIGHT_SCALE)


class TestPfTaperCapRemoval:
    """TR-PF-TAPER-1: measured PF above 10 is used raw; +inf stays finite."""

    def test_uncapped_profit_factors_above_10_score_differently(self):
        """10.8 and 123.1 used to collapse to the same capped score."""
        score_low = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=10.8)
        score_high = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=123.1)
        assert score_low == pytest.approx(10.8)
        assert score_high == pytest.approx(123.1)
        assert score_high > score_low

    def test_uncapped_profit_factors_differ_on_weighted_path(self):
        weights = {"profit_factor": 1.0}
        score_low = _composite_score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=10.8, weights=weights
        )
        score_high = _composite_score(
            sharpe=1.0, max_drawdown_pct=0.0, profit_factor=123.1, weights=weights
        )
        assert score_low == pytest.approx(10.8 / _PF_WEIGHT_SCALE)
        assert score_high == pytest.approx(123.1 / _PF_WEIGHT_SCALE)
        assert score_high > score_low

    def test_zero_loss_sentinel_is_finite_and_not_ten(self):
        score = _composite_score(sharpe=1.0, max_drawdown_pct=0.0, profit_factor=float("inf"))
        assert math.isfinite(score)
        assert score == pytest.approx(_PF_ZERO_LOSS_SENTINEL)
        assert score != pytest.approx(10.0)
        assert _PF_ZERO_LOSS_SENTINEL != 10.0

    def test_sharpe_clamp_untouched(self):
        """TR-SHARPE-FLOOR-1 clamp at 3.0 still fires; TAPER does not touch it."""
        weights = {"sharpe": 1.0}
        at_cap = _composite_score(
            sharpe=3.0, max_drawdown_pct=0.0, profit_factor=1.0, weights=weights
        )
        above_cap = _composite_score(
            sharpe=5.0, max_drawdown_pct=0.0, profit_factor=1.0, weights=weights
        )
        assert at_cap == pytest.approx(1.0)
        assert above_cap == pytest.approx(1.0)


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


# ──────────────────── Activity Factor Tests (TR-ACTIVITY-BELL-1) ─────────────
#
# Old T-TRADER-ENTRY-1 plateau (4→36 then 1.0 forever) is gone. Live ranking
# uses Hill; knobs retuned by T-TRADER-ACTIVITY-STEEPEN-1 (2026-11-10):
# peak=750, halves at 300 (n_low=2) and 2000.
# Sparse or spammy books keep residual credit so exceptional PF can still win.

_CHAMPION_CLASS_TPY = 556.0  # 2778 fills / 5y; sits in the 100-1000 band
_DAILY_TPY = 365.0
_NEAR_ZERO = 1e-4


class TestActivityFactor:
    """Tests for _activity_factor() — bell on trades/year, not a ceiling plateau."""

    def test_activity_factor_none_returns_full_credit(self):
        """When trades_per_year=None, return 1.0 (backward compatible, no penalty)."""
        assert _activity_factor(None) == 1.0

    def test_activity_factor_zero_trades_returns_near_zero(self):
        """Zero trades/year → score near-zero."""
        assert _activity_factor(0.0) < _NEAR_ZERO

    def test_activity_factor_3_4_tpy_below_daily_peak(self):
        """Sparse books get less credit than daily; residual sliver remains (Hill)."""
        sparse = _activity_factor(4.0)
        daily = _activity_factor(_DAILY_TPY)
        assert 0.0 < sparse < daily
        assert sparse < 0.5

    def test_activity_factor_churn_24k_36k_below_daily_peak(self):
        """HIGH_TRADE_COUNT class must not get the old plateau of 1.0."""
        daily = _activity_factor(_DAILY_TPY)
        # Explicit values from 1/(1 + (x - 750)/1250) on the high side
        # (peak 750, high_half 2000, n_high 1): 24000 -> 0.05102, 36000 -> 0.03425.
        assert _activity_factor(24000.0) == pytest.approx(0.0510204081632653, abs=1e-9)
        assert _activity_factor(36000.0) == pytest.approx(0.03424657534246575, abs=1e-9)
        assert _activity_factor(24000.0) < daily
        # Low side n=2: 1/(1 + ((750-100)/450)^2) = 0.324; high side at 1000 tpy
        # 1/(1 + 250/1250) = 5/6.
        assert _activity_factor(100.0) == pytest.approx(0.324, abs=1e-9)
        assert _activity_factor(1000.0) == pytest.approx(5.0 / 6.0, abs=1e-9)

    def test_activity_factor_champion_class_556_not_crushed(self):
        """~556 tpy sits inside 100-1000 and is not near-zero."""
        credit = _activity_factor(_CHAMPION_CLASS_TPY)
        assert credit > 0.3
        assert credit <= 1.0

    def test_activity_factor_negative_clamped_to_zero(self):
        """Negative trades/year clamped to 0.0."""
        assert _activity_factor(-5.0) == pytest.approx(0.0)

    def test_live_shape_hits_peak_and_halves(self):
        """Live hook is 1.0 at peak and 0.5 at each half (Hill and exp share this)."""
        assert _activity_factor(_ACTIVITY_PEAK_TPY) == pytest.approx(1.0)
        assert _activity_factor(_ACTIVITY_LOW_HALF_TPY) == pytest.approx(0.5)
        assert _activity_factor(_ACTIVITY_HIGH_HALF_TPY) == pytest.approx(0.5)


class TestActivityFactorSteepenedKnobs:
    """T-TRADER-ACTIVITY-STEEPEN-1: credit at 12 / 24 / 100 / 365 / 750 tpy.

    Expected values are written out from the closed form, not read from the
    module: low side 1 / (1 + ((750 - x) / 450) ** 2) (n_low 2, peak 750,
    low_half 300 so the half-width is 450). Each literal below was computed
    separately with that formula.
    """

    @pytest.mark.parametrize(
        "tpy, expected",
        [
            (12.0, 0.27103209019947966),
            (24.0, 0.2775584723181684),
            (100.0, 0.324),
            (365.0, 0.5773754365956233),
            (750.0, 1.0),
        ],
    )
    def test_credit_at_ruling_points(self, tpy, expected):
        assert _activity_factor(tpy) == pytest.approx(expected, abs=1e-9)

    def test_knobs_match_approved_band(self):
        """Ruling 2026-11-05: peak 500-750, low_half 200-300, n_low 2-3, high_half scaled."""
        assert 500.0 <= _ACTIVITY_PEAK_TPY <= 750.0
        assert 200.0 <= _ACTIVITY_LOW_HALF_TPY <= 300.0
        assert 2.0 <= _ACTIVITY_N_LOW <= 3.0
        assert 1500.0 <= _ACTIVITY_HIGH_HALF_TPY <= 2000.0  # scaled with a 750 peak

    def test_sparse_book_credit_below_old_knobs(self):
        """Old Hill (peak 365, low_half 100, n 1) gave 0.4288 at 12 tpy; the new
        low side must pay strictly less so a thin book discounts harder."""
        assert _activity_factor(12.0) < 0.4288

    def test_high_side_not_bottleneck_at_old_peak(self):
        """At 1500 tpy (about 4 per trading day) credit stays above half."""
        assert _activity_factor(1500.0) == pytest.approx(1 / (1 + 750.0 / 1250.0), abs=1e-9)
        assert _activity_factor(1500.0) > 0.5


class TestHillActivityShape:
    """Hill body itself: 1.0 / 0.5 / 0.5 at peak / low_half / high_half; n=1."""

    def test_hill_at_peak_is_one(self):
        assert _hill_activity(
            _ACTIVITY_PEAK_TPY,
            _ACTIVITY_PEAK_TPY,
            _ACTIVITY_LOW_HALF_TPY,
            _ACTIVITY_HIGH_HALF_TPY,
            _ACTIVITY_N_LOW,
            _ACTIVITY_N_HIGH,
        ) == pytest.approx(1.0)

    def test_hill_at_halves_is_half(self):
        kwargs = {
            "peak": _ACTIVITY_PEAK_TPY,
            "low_half": _ACTIVITY_LOW_HALF_TPY,
            "high_half": _ACTIVITY_HIGH_HALF_TPY,
            "n_low": _ACTIVITY_N_LOW,
            "n_high": _ACTIVITY_N_HIGH,
        }
        assert _hill_activity(_ACTIVITY_LOW_HALF_TPY, **kwargs) == pytest.approx(0.5)
        assert _hill_activity(_ACTIVITY_HIGH_HALF_TPY, **kwargs) == pytest.approx(0.5)

    def test_pluggable_shape_hook_exists(self):
        """_ACTIVITY_SHAPE is a callable with the shared signature; Hill is a drop-in."""
        assert callable(_ACTIVITY_SHAPE)
        assert callable(_hill_activity)
        assert callable(_exponential_activity)
        hill_at_peak = _hill_activity(
            _ACTIVITY_PEAK_TPY,
            _ACTIVITY_PEAK_TPY,
            _ACTIVITY_LOW_HALF_TPY,
            _ACTIVITY_HIGH_HALF_TPY,
        )
        exp_at_peak = _exponential_activity(
            _ACTIVITY_PEAK_TPY,
            _ACTIVITY_PEAK_TPY,
            _ACTIVITY_LOW_HALF_TPY,
            _ACTIVITY_HIGH_HALF_TPY,
        )
        assert hill_at_peak == pytest.approx(1.0)
        assert exp_at_peak == pytest.approx(1.0)


# ───────────────────── Composite Score with Activity Factor ──────────────────

class TestCompositeScoreActivityFactor:
    """Tests for _composite_score() with trades_per_year (TR-ACTIVITY-BELL-1)."""

    def test_zero_trades_per_year_scores_near_zero_default_path(self):
        """A strategy with 0 trades/year gets near-zero score even with great metrics."""
        result = _composite_score(
            sharpe=2.0, max_drawdown_pct=0.0, profit_factor=10.0,
            trades_per_year=0.0
        )
        assert result < 0.1

    def test_sparse_trades_score_below_same_metrics_at_daily_peak(self):
        """Same Sharpe/PF at 4 tpy scores below the same book at 365 tpy."""
        sparse = _composite_score(
            sharpe=2.0, max_drawdown_pct=0.0, profit_factor=10.0,
            trades_per_year=4.0
        )
        daily = _composite_score(
            sharpe=2.0, max_drawdown_pct=0.0, profit_factor=10.0,
            trades_per_year=_DAILY_TPY
        )
        assert 0.0 < sparse < daily

    def test_old_ceiling_is_not_full_credit(self):
        """The 36 tpy plateau of 1.0 is gone; 36 tpy is below the daily peak."""
        unknown = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0
        )
        at_old_ceiling = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            trades_per_year=36.0
        )
        daily = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            trades_per_year=_DAILY_TPY,
        )
        assert at_old_ceiling < unknown
        assert at_old_ceiling < daily

    def test_champion_class_tpy_keeps_substantial_credit(self):
        """556 tpy is not crushed relative to unknown-tpy (activity=1.0)."""
        unknown = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0
        )
        champ = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            trades_per_year=_CHAMPION_CLASS_TPY,
        )
        assert champ > unknown * 0.3
        assert champ < unknown  # bell is < 1.0 off-peak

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
        """Weighted-sum mode with no 'activity' key ignores where tpy falls."""
        weights = {"sharpe": 0.5, "drawdown_penalty": 0.5}
        a = _composite_score(
            sharpe=1.5, max_drawdown_pct=30.0, profit_factor=2.0,
            weights=weights, trades_per_year=12.0
        )
        b = _composite_score(
            sharpe=1.5, max_drawdown_pct=30.0, profit_factor=2.0,
            weights=weights, trades_per_year=_CHAMPION_CLASS_TPY,
        )
        assert a == pytest.approx(b)

    def test_weighted_sum_with_activity_key_influences_score(self):
        """Weighted-sum mode with 'activity' key in weights uses the trades_per_year factor."""
        weights_with_activity = {
            "sharpe": 0.33, "drawdown_penalty": 0.33, "activity": 0.34
        }
        zero_trades = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            weights=weights_with_activity, trades_per_year=0.0
        )
        active_trades = _composite_score(
            sharpe=1.5, max_drawdown_pct=20.0, profit_factor=2.0,
            weights=weights_with_activity, trades_per_year=_CHAMPION_CLASS_TPY,
        )
        assert active_trades > zero_trades
        assert zero_trades < 0.5

    def test_regression_guard_inactive_loses_to_active_variant(self):
        """Same modest metrics: 0.5 tpy loses to champion-class tpy."""
        inactive = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=0.5
        )
        active = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=_CHAMPION_CLASS_TPY,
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
        """Same modest metrics: 0.5 tpy is outscored by champion-class tpy."""
        loop = self._make_loop()

        inactive_result = {
            "sharpe": 1.5, "max_drawdown": 15.0, "profit_factor": 1.8,
            "win_rate": 0.55, "num_trades": 1,
            "trade_profile": {"trades_per_year": 0.5}
        }
        active_result = {
            "sharpe": 1.5, "max_drawdown": 15.0, "profit_factor": 1.8,
            "win_rate": 0.55, "num_trades": 100,
            "trade_profile": {"trades_per_year": _CHAMPION_CLASS_TPY}
        }

        loop._determine_status(inactive_result)
        loop._determine_status(active_result)

        inactive_score = float(inactive_result["composite_score"])
        active_score = float(active_result["composite_score"])
        assert active_score > inactive_score

    def test_high_trade_profile_prevents_demotion(self):
        """A variant with high trading activity should not be demoted even with lower sharpe."""
        loop = self._make_loop()
        loop.champion_score = 3.0  # Set champion score high

        result = {
            "sharpe": 1.2, "max_drawdown": 25.0, "profit_factor": 1.5,
            "win_rate": 0.50, "num_trades": 50,
            "trade_profile": {"trades_per_year": _CHAMPION_CLASS_TPY}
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


# ──────────────── TR-MIN-TRADES-1 / churn proof (bell, not a hard floor) ─────

class TestCompositeScoreBellBlocksExploitAndChurn:
    """Hill in 100-1000: same metrics prefer daily cadence; exceptional PF
    can still pay for a sparse or spammy tail (Michael 2026-08-26)."""

    def test_modest_sparse_loses_to_modest_daily(self):
        sparse = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=3.5,
        )
        daily = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=_DAILY_TPY,
        )
        assert sparse < daily

    def test_modest_churn_loses_to_modest_daily(self):
        churn = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=24000.0,
        )
        daily = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=_DAILY_TPY,
        )
        assert churn < daily

    def test_exceptional_sparse_can_beat_modest_daily(self):
        """Rare fills with PF 123 may still win; that is the Hill tail."""
        sparse = _composite_score(
            sharpe=3.0, max_drawdown_pct=0.0, profit_factor=123.1,
            trades_per_year=3.5,
        )
        modest_daily = _composite_score(
            sharpe=1.5, max_drawdown_pct=15.0, profit_factor=1.8,
            trades_per_year=_DAILY_TPY,
        )
        assert sparse > modest_daily

    def test_daily_band_includes_paper_and_july_meta(self):
        """~364 tpy paper and ~406 tpy July meta earn a middling credit under
        the steepened bell (peak 750, low_half 300, n_low 2), no longer near 1.0."""
        july = _activity_factor(405.86)
        paper = _activity_factor(364.0)
        assert july == pytest.approx(0.6309741182592868, abs=1e-9)
        assert paper == pytest.approx(0.5761089742130778, abs=1e-9)

    def test_none_trades_per_year_still_full_credit(self):
        result = _composite_score(
            sharpe=1.0, max_drawdown_pct=10.0, profit_factor=2.0,
            trades_per_year=None,
        )
        assert result == pytest.approx(1.8)


class TestDetermineStatusBell:
    """End-to-end: modest tail books discard vs a live champion; daily can keep."""

    def _make_loop(self, champion_score: float = 1.0):
        from research_loop import ResearchLoop
        with patch("research_loop.ResearchLoop._load_market_data", return_value={"SPY": MagicMock()}):
            loop = ResearchLoop.__new__(ResearchLoop)
            loop.champion_score = champion_score
            loop.champion_threshold = 0.0
            loop.strategy_name = "momentum"
            loop.trade_count_threshold = 500
        return loop

    def test_modest_low_tpy_discarded_vs_champion(self):
        """Modest 3.5 tpy discards against champion_score=1.0."""
        loop = self._make_loop(champion_score=1.0)
        result = {
            "sharpe": 1.5, "max_drawdown": 15.0, "profit_factor": 1.8,
            "win_rate": 0.5, "num_trades": 4,
            "trade_profile": {"trades_per_year": 3.5},
        }
        status = loop._determine_status(result)
        assert status == "discard"
        assert float(result["composite_score"]) < 1.0

    def test_champion_class_can_keep_vs_empty(self):
        """Champion-class tpy can compete when no champion exists yet."""
        loop = self._make_loop(champion_score=0.0)
        result = {
            "sharpe": 1.5, "max_drawdown": 10.0, "profit_factor": 2.0,
            "win_rate": 0.5, "num_trades": 2800,
            "trade_profile": {"trades_per_year": _CHAMPION_CLASS_TPY},
        }
        status = loop._determine_status(result)
        assert status == "keep"
        assert float(result["composite_score"]) > 0.0

    def test_modest_churn_discarded_vs_champion(self):
        loop = self._make_loop(champion_score=1.0)
        result = {
            "sharpe": 1.5, "max_drawdown": 15.0, "profit_factor": 1.8,
            "win_rate": 0.5, "num_trades": 120000,
            "trade_profile": {"trades_per_year": 36000.0},
        }
        status = loop._determine_status(result)
        assert status == "discard"
        assert float(result["composite_score"]) < 1.0
