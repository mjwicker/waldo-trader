"""
T-TRADER-REGIME-VECTORIZE-1: vectorized regime metrics equivalence.

MetaStrategy used to call the regime classifier on a fresh 120-bar slice for
every symbol on every bar. Hurst and lag-1 autocorrelation are now computed
once per symbol series by regime_classifier.rolling_window_metrics() and read
by bar. The per-window functions stay as the reference and as the fallback.
These tests pin three levels, on a small fixed synthetic universe so they run
in the default suite (the whole-universe numbers come from a one-off script):

1. Value: vectorized Hurst / autocorrelation match the reference per window.
2. Label: classify_regime_with_confidence returns the same (label, confidence)
   with precomputed inputs as without, for every window.
3. Outcome: a full meta backtest with the precomputed path and with it forced
   off (the old per-call path) gives the same trade list and the same metrics.

Plus the fallback: bars with fewer than regime_window prices, plain-list
series, and windows the vectorized form cannot reproduce (flat prices) all go
through the reference functions.
"""

import numpy as np
import pandas as pd
import pytest

import regime_classifier as rc
from backtest import Backtester
from strategies.base import PrefixView
from strategies.meta import MetaStrategy

WINDOW = 120
VALUE_TOL = 1e-9


def _walk(rng: np.random.Generator, n: int, start: float = 50.0) -> list[float]:
    steps = rng.normal(0.0, 0.02, n)
    steps += 0.01 * np.sin(np.arange(n) / 25.0)
    return [float(x) for x in start * np.exp(np.cumsum(steps))]


def _universe(n_symbols: int = 4, n_bars: int = 330, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    stamps = list(pd.bdate_range("2022-01-03", periods=n_bars))
    return {
        f"SYM{k}": {
            "prices": _walk(rng, n_bars, 20.0 + 10 * k),
            "volumes": [float(v) for v in rng.integers(1_000, 50_000, n_bars)],
            "timestamps": stamps,
        }
        for k in range(n_symbols)
    }


def _trade_key(trades: list[dict]) -> list[tuple]:
    return [(t["symbol"], t["timestamp"], t["action"], t["quantity"]) for t in trades]


def test_values_match_reference_on_every_full_window():
    for data in _universe().values():
        p = data["prices"]
        hurst, autocorr = rc.rolling_window_metrics(p, WINDOW)
        assert hurst.shape == autocorr.shape == (len(p),)
        compared = 0
        for i in range(WINDOW - 1, len(p)):
            win = p[i - WINDOW + 1 : i + 1]
            ref_h = rc._hurst_exponent(win)
            ref_a = rc._return_autocorr(win)
            assert ref_h is not None and ref_a is not None
            assert abs(hurst[i] - ref_h) < VALUE_TOL
            assert abs(autocorr[i] - ref_a) < VALUE_TOL
            compared += 1
        assert compared == len(p) - WINDOW + 1


def test_first_bars_without_a_full_window_are_nan():
    p = _universe(1)["SYM0"]["prices"]
    hurst, autocorr = rc.rolling_window_metrics(p, WINDOW)
    assert np.isnan(hurst[: WINDOW - 1]).all()
    assert np.isnan(autocorr[: WINDOW - 1]).all()
    assert np.isfinite(hurst[WINDOW - 1 :]).all()
    assert np.isfinite(autocorr[WINDOW - 1 :]).all()


def test_series_shorter_than_one_window_is_all_nan():
    hurst, autocorr = rc.rolling_window_metrics(_walk(np.random.default_rng(3), 80), WINDOW)
    assert np.isnan(hurst).all() and np.isnan(autocorr).all()


def test_labels_and_confidence_identical_with_precomputed_inputs():
    matched = total = 0
    for data in _universe().values():
        p = data["prices"]
        hurst, autocorr = rc.rolling_window_metrics(p, WINDOW)
        for i in range(WINDOW - 1, len(p)):
            win = p[i - WINDOW + 1 : i + 1]
            for vote in (None, "trending", "ranging"):
                ref = rc.classify_regime_with_confidence(win, index_vote=vote)
                vec = rc.classify_regime_with_confidence(
                    win, index_vote=vote, hurst=float(hurst[i]), autocorr=float(autocorr[i])
                )
                total += 1
                matched += ref == vec
    assert total > 0
    assert matched == total


def test_flat_window_falls_back_to_reference_values():
    # Constant prices: every chunk has zero std and the window has zero
    # variance. The vectorized pass must report NaN, not a made-up number.
    full_flat = [10.0] * 150
    h2, a2 = rc.rolling_window_metrics(full_flat, WINDOW)
    assert np.isnan(h2[WINDOW - 1 :]).all()
    assert np.isnan(a2[WINDOW - 1 :]).all()


def test_meta_reads_precomputed_values_only_for_full_windows_on_indexed_series():
    p = _universe(1)["SYM0"]["prices"]
    meta = MetaStrategy({})
    ref_h, ref_a = rc.rolling_window_metrics(p, WINDOW)

    short = meta._precomputed_regime_metrics(PrefixView(p, WINDOW - 1))
    assert short == (None, None)  # 119 bars: no full window, reference fallback

    h, a = meta._precomputed_regime_metrics(PrefixView(p, WINDOW))
    assert h == pytest.approx(ref_h[WINDOW - 1], abs=0) and a == pytest.approx(ref_a[WINDOW - 1], abs=0)

    assert meta._precomputed_regime_metrics(list(p)) == (None, None)  # plain list: live path


def test_meta_backtest_trades_and_metrics_identical_to_per_call_path(monkeypatch):
    data = _universe()

    def run(vectorized: bool) -> dict:
        if not vectorized:
            monkeypatch.setattr(
                MetaStrategy, "_precomputed_regime_metrics", lambda self, prices: (None, None)
            )
        try:
            bt = Backtester(strategy=MetaStrategy({}), dry_run=True, initial_capital=100_000.0)
            return bt.run(data)
        finally:
            monkeypatch.undo()

    old = run(False)
    new = run(True)
    assert len(old["trades"]) > 0
    assert _trade_key(new["trades"]) == _trade_key(old["trades"])
    assert new["trades"] == old["trades"]
    assert new["metrics"] == old["metrics"]


def test_meta_backtest_with_vectorized_path_actually_uses_it(monkeypatch):
    calls = {"precomputed": 0}
    real = MetaStrategy._precomputed_regime_metrics

    def spy(self, prices):
        out = real(self, prices)
        if out != (None, None):
            calls["precomputed"] += 1
        return out

    monkeypatch.setattr(MetaStrategy, "_precomputed_regime_metrics", spy)
    Backtester(strategy=MetaStrategy({}), dry_run=True, initial_capital=100_000.0).run(_universe(2, 200))
    # At most 2 symbols x (200 - 119) full-window bars; the backtester skips a few
    # warm-up and final bars, so assert most of them were served from the precompute.
    full_window_bars = 2 * (200 - (WINDOW - 1))
    assert 0.8 * full_window_bars <= calls["precomputed"] <= full_window_bars
