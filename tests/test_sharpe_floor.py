"""TR-SHARPE-FLOOR-1: withhold explosive near-zero-variance Sharpe."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from live_executor import format_champion_sharpe
from logging_utils import EVENT_CODES
from preflight import gate1_backtest_quality
from prepare import (
    _MIN_RETURNS_VARIANCE,
    _MIN_SHARPE_NONZERO,
    _MIN_SHARPE_OBS,
    calculate_composite_score,
    calculate_metrics,
)
from research_loop import _composite_score


@pytest.fixture(autouse=True)
def _capture_sharpe_floor_events(monkeypatch):
    """Keep tests from appending to logs/events.jsonl."""
    captured: list[tuple[str, dict]] = []

    def fake_emit(code, **kwargs):
        captured.append((code, kwargs))

    monkeypatch.setattr("logging_utils.emit_event", fake_emit)
    return captured


def _equity_from_returns(rets: Any, start: float = 100.0) -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=len(rets) + 1, freq="B")
    equity = start * np.cumprod(np.concatenate(([1.0], 1.0 + rets)))
    return pd.Series(equity, index=idx)


def _noisy_equity(n: int = 80, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.01, size=n)
    return _equity_from_returns(rets)


class TestCalculateMetricsFloor:
    def test_zero_std_returns_none_not_zero(self, _capture_sharpe_floor_events):
        curve = pd.Series([100.0] * 60, index=pd.date_range("2024-01-01", periods=60, freq="B"))
        metrics = calculate_metrics(curve)
        assert metrics["sharpe"] is None
        assert metrics["sharpe"] != 0.0
        assert metrics.get("sharpe_status") == "insufficient_data"
        assert _capture_sharpe_floor_events
        code, kw = _capture_sharpe_floor_events[0]
        assert code == "SHARPE_FLOOR_TRIGGERED"
        assert kw["job"] == "prepare"
        assert "n_obs" in kw["metrics"]
        assert "variance" in kw["metrics"]
        assert "possible_interrupted_session" in kw["metrics"]

    def test_near_zero_variance_below_floor_is_sentinel(self, _capture_sharpe_floor_events):
        rng = np.random.default_rng(2)
        # Daily std 1e-8 annualizes to ~1.6e-7 vol; Sharpe would be thousands.
        rets = rng.normal(0.0001, 1e-8, size=80)
        metrics = calculate_metrics(_equity_from_returns(rets))
        assert metrics["sharpe"] is None
        assert metrics.get("sharpe_status") == "insufficient_data"
        assert metrics["sharpe"] != 0.0
        raw = float(np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(252))
        assert abs(raw) > 20
        assert _capture_sharpe_floor_events[0][0] == "SHARPE_FLOOR_TRIGGERED"

    def test_constant_daily_return_linear_stub_is_sentinel(self):
        r = 0.0004
        rets = np.full(80, r)
        metrics = calculate_metrics(_equity_from_returns(rets))
        assert metrics["sharpe"] is None
        assert metrics.get("sharpe_status") == "insufficient_data"

    def test_sufficient_data_still_computes_sharpe(self):
        metrics = calculate_metrics(_noisy_equity())
        assert metrics.get("sharpe_status") is None
        assert metrics["sharpe"] is not None
        assert metrics["sharpe"] != 0.0
        assert math.isfinite(metrics["sharpe"])
        assert abs(metrics["sharpe"]) < 20.0

    def test_short_series_below_min_obs_is_sentinel(self):
        rng = np.random.default_rng(3)
        rets = rng.normal(0.0005, 0.01, size=_MIN_SHARPE_OBS - 5)
        metrics = calculate_metrics(_equity_from_returns(rets))
        assert metrics["sharpe"] is None
        assert metrics.get("sharpe_status") == "insufficient_data"

    def test_few_nonzero_days_is_sentinel(self):
        rets = np.zeros(_MIN_SHARPE_OBS + 10)
        rets[: _MIN_SHARPE_NONZERO - 1] = 0.02
        metrics = calculate_metrics(_equity_from_returns(rets))
        assert metrics["sharpe"] is None
        assert metrics.get("sharpe_status") == "insufficient_data"

    def test_inf_return_does_not_explode(self):
        # 100 -> 0 -> 100 produces -100% then inf pct_change.
        vals = [100.0, 0.0, 100.0] + [101.0 + i * 0.5 for i in range(40)]
        curve = pd.Series(vals, index=pd.date_range("2024-01-01", periods=len(vals), freq="B"))
        metrics = calculate_metrics(curve)
        sharpe = metrics.get("sharpe")
        assert sharpe is None or (isinstance(sharpe, float) and math.isfinite(sharpe))
        if sharpe is None:
            assert metrics.get("sharpe_status") == "insufficient_data"
        assert sharpe != float("inf")
        assert sharpe != float("-inf")
        if sharpe is not None:
            assert not math.isnan(sharpe)

    def test_nan_equity_does_not_explode(self):
        vals = [100.0] * 40
        vals[10] = float("nan")
        curve = pd.Series(vals, index=pd.date_range("2024-01-01", periods=40, freq="B"))
        metrics = calculate_metrics(curve)
        sharpe = metrics.get("sharpe")
        if sharpe is not None:
            assert math.isfinite(sharpe)
        else:
            assert metrics.get("sharpe_status") == "insufficient_data"

    def test_variance_floor_constant_is_positive(self):
        assert _MIN_RETURNS_VARIANCE > 0.0
        assert math.isfinite(_MIN_RETURNS_VARIANCE)


class TestCompositeAndConsumers:
    def test_prepare_composite_score_none_is_not_crash_or_fake_sharpe(self):
        scored = calculate_composite_score(
            {"sharpe": None, "profit_factor": 1.0, "win_rate": 0.5, "max_drawdown": 0.1}
        )
        zeroed = calculate_composite_score(
            {"sharpe": 0.0, "profit_factor": 1.0, "win_rate": 0.5, "max_drawdown": 0.1}
        )
        assert math.isfinite(scored)
        # Score may match the 0.0-Sharpe path (no Sharpe credit) but must not raise.
        assert scored == zeroed

    def test_gate1_skips_none_and_does_not_coerce_to_zero(self):
        results: list[dict[str, object]] = [
            {"sharpe": None, "timestamp": "1"},
            {"sharpe": None, "timestamp": "2"},
            {"sharpe": 0.8, "timestamp": "3"},
        ]
        passed, reason = gate1_backtest_quality(results)
        assert passed
        assert reason == ""

    def test_gate1_all_none_is_no_valid_not_zero_ranking(self):
        results: list[dict[str, object]] = [
            {"sharpe": None, "timestamp": "1"},
            {"sharpe": None, "timestamp": "2"},
            {"sharpe": None, "timestamp": "3"},
        ]
        passed, reason = gate1_backtest_quality(results)
        assert not passed
        assert "no valid Sharpe" in reason

    def test_gate1_skips_inf_and_nan(self):
        results: list[dict[str, object]] = [
            {"sharpe": float("inf"), "timestamp": "1"},
            {"sharpe": float("nan"), "timestamp": "2"},
            {"sharpe": 0.9, "timestamp": "3"},
        ]
        passed, reason = gate1_backtest_quality(results)
        assert passed
        assert reason == ""

    def test_composite_score_none_does_not_crash(self):
        assert _composite_score(None, 10.0, 1.2) == 0.0

    def test_composite_score_inf_does_not_crash(self):
        assert _composite_score(float("inf"), 10.0, 1.2) == 0.0
        assert _composite_score(float("nan"), 10.0, 1.2) == 0.0

    def test_composite_score_valid_sharpe_still_computes(self):
        score = _composite_score(1.5, 10.0, 1.2)
        assert score > 0.0
        assert math.isfinite(score)

    def test_composite_score_weighted_clamp_untouched(self):
        # The ~218 clamp (min(max(sharpe,0),3)/3) must still fire for real values.
        score = _composite_score(
            3.0, 0.0, 1.0, weights={"sharpe": 1.0}
        )
        assert abs(score - 1.0) < 1e-9

    def test_format_champion_sharpe_sentinel(self):
        assert format_champion_sharpe(None) == "insufficient_data"
        assert format_champion_sharpe(float("nan")) == "insufficient_data"
        assert format_champion_sharpe(float("inf")) == "insufficient_data"
        assert format_champion_sharpe("insufficient_data") == "insufficient_data"
        assert format_champion_sharpe(1.234) == "1.234"
        assert format_champion_sharpe(0.0) == "0.000"

    def test_event_code_catalogued(self):
        assert "SHARPE_FLOOR_TRIGGERED" in EVENT_CODES
