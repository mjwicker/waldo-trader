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
