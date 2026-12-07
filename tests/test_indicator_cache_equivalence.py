"""
T-TRADER-BT-INDICATOR-CACHE-1: indicator cache equivalence.

Backtester.run() used to copy prices[:i+1] per symbol per bar and every
strategy recomputed its indicators from that growing slice. The strategies now
compute each rolling indicator once per series and read value[i] on bar i when
they receive PrefixView series. These tests pin the three properties that make
that safe:

1. Causality: value[i] never depends on a bar after i (perturb later bars,
   earlier values must not move).
2. Fallback: generate_signals on an ordinary growing list (the live_executor
   path) gives the same signals as the indexed path at the same bar.
3. Equivalence: a full Backtester run through the indexed path and through the
   original list path produces identical trades and the same metrics. The slow
   test does this for the three current champions on the cached 35-symbol
   universe.

"Old path" here means the same strategy code with `supports_indexed_series`
switched off on the instance: the backtester then hands out freshly sliced
lists and every strategy takes its original per-call computation, which this
change left untouched.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest import Backtester
from strategies.base import PrefixView, SeriesCache, indexed_position
from strategies.mean_reversion import MeanReversionStrategy
from strategies.meta import MetaStrategy
from strategies.momentum import MomentumStrategy

REPO = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------
# Synthetic data
# ----------------------------------------------------------------------

def _walk(rng: np.random.Generator, n: int, start: float = 50.0) -> list[float]:
    """Mean-reverting-ish random walk with trend legs so every strategy trades."""
    steps = rng.normal(0.0, 0.02, n)
    steps += 0.01 * np.sin(np.arange(n) / 25.0)
    return [float(x) for x in start * np.exp(np.cumsum(steps))]


def _universe(n_symbols: int = 6, n_bars: int = 420, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    stamps = list(pd.bdate_range("2022-01-03", periods=n_bars))
    data = {}
    for k in range(n_symbols):
        data[f"SYM{k}"] = {
            "prices": _walk(rng, n_bars, 20.0 + 10 * k),
            "volumes": [float(v) for v in rng.integers(1_000, 50_000, n_bars)],
            "timestamps": stamps,
        }
    return data


def _trade_key(trades: list[dict]) -> list[tuple]:
    return [(t["symbol"], t["timestamp"], t["action"], t["quantity"]) for t in trades]


def _run(strategy, data: dict, indexed: bool) -> dict:
    strategy.supports_indexed_series = indexed
    bt = Backtester(strategy=strategy, dry_run=True, initial_capital=100_000.0)
    return bt.run(data)


# ----------------------------------------------------------------------
# PrefixView
# ----------------------------------------------------------------------

def test_prefix_view_behaves_like_list_prefix_and_hides_later_bars():
    full = [1.0, 2.0, 3.0, 4.0, 5.0]
    view = PrefixView(full, 3)
    assert len(view) == 3
    assert view[-1] == 3.0 and view[0] == 1.0
    assert view[-2:] == [2.0, 3.0]
    assert view[::-1] == [3.0, 2.0, 1.0]
    assert list(view) == [1.0, 2.0, 3.0]
    assert view == [1.0, 2.0, 3.0]
    with pytest.raises(IndexError):
        view[3]
    assert indexed_position(view) == (full, 2)
    assert indexed_position(full) is None
    assert indexed_position(PrefixView(full, 0)) is None


def test_prefix_view_clamps_end_to_series_length():
    # volumes shorter than prices: [:i+1] on the short list is the whole list
    assert len(PrefixView([1.0, 2.0], 10)) == 2


# ----------------------------------------------------------------------
# Causality: perturbing bars after k leaves every value at <= k unchanged
# ----------------------------------------------------------------------

def _perturbed(series: list[float], k: int, seed: int = 99) -> list[float]:
    rng = np.random.default_rng(seed)
    tail = [float(x) for x in rng.uniform(1.0, 500.0, len(series) - k - 1)]
    return series[: k + 1] + tail


@pytest.mark.parametrize("k", [60, 150, 299])
def test_mean_reversion_cached_values_ignore_later_bars(k):
    base = _walk(np.random.default_rng(1), 400)
    alt = _perturbed(base, k)
    a, b = MeanReversionStrategy({}), MeanReversionStrategy({})
    for idx in (k - 20, k - 1, k):
        assert a._rsi_idx(base, idx, 14) == b._rsi_idx(alt, idx, 14)
        assert a._macd_idx(base, idx, 12, 26, 9) == b._macd_idx(alt, idx, 12, 26, 9)
        assert a._bbands_idx(base, idx, 20, 2.0) == b._bbands_idx(alt, idx, 20, 2.0)
        assert a._keltner_idx(base, idx, 20, 10, 2.0) == b._keltner_idx(alt, idx, 20, 10, 2.0)
    # the check is not vacuous: the perturbation does move values after k
    assert a._rsi_idx(base, k + 30, 14) != b._rsi_idx(alt, k + 30, 14)


@pytest.mark.parametrize("k", [60, 150, 299])
def test_momentum_cached_values_ignore_later_bars(k):
    rng = np.random.default_rng(2)
    prices = _walk(rng, 400)
    volumes = [float(v) for v in rng.integers(1_000, 9_000, 400)]
    alt_p = _perturbed(prices, k)
    alt_v = _perturbed(volumes, k, seed=5)
    a, b = MomentumStrategy({}), MomentumStrategy({})
    for idx in (k - 5, k):
        assert a._ema_at(PrefixView(prices, idx + 1), 50) == b._ema_at(PrefixView(alt_p, idx + 1), 50)
        assert a._sma_at(PrefixView(prices, idx + 1), 30) == b._sma_at(PrefixView(alt_p, idx + 1), 30)
        sa = a._cross_sectional_score_at(PrefixView(prices, idx + 1), PrefixView(volumes, idx + 1))
        sb = b._cross_sectional_score_at(PrefixView(alt_p, idx + 1), PrefixView(alt_v, idx + 1))
        assert sa == sb
    assert a._sma_at(PrefixView(prices, k + 31), 30) != b._sma_at(PrefixView(alt_p, k + 31), 30)


@pytest.mark.parametrize("k", [60, 150, 299])
def test_meta_deviation_zscore_ignores_later_bars(k):
    base = _walk(np.random.default_rng(3), 400)
    alt = _perturbed(base, k)
    a, b = MetaStrategy({}), MetaStrategy({})
    for idx in (k - 5, k):
        za = a._deviation_zscore(PrefixView(base, idx + 1))
        zb = b._deviation_zscore(PrefixView(alt, idx + 1))
        assert za is not None and za == zb


# ----------------------------------------------------------------------
# Cached value at bar i equals the per-call value on the window [:i+1]
# ----------------------------------------------------------------------

def _close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(b))


def test_mean_reversion_cached_matches_per_call_on_every_bar():
    # 700 bars: past the 500-bar EWM trim of the per-call MACD/Keltner path
    prices = _walk(np.random.default_rng(4), 700)
    s = MeanReversionStrategy({})
    for idx in range(0, 700, 7):
        window = prices[: idx + 1]
        assert _close(s._rsi_idx(prices, idx, 14), s._compute_rsi(window, 14))
        for got, want in zip(s._bbands_idx(prices, idx, 20, 2.0), s._compute_bbands(window, 20, 2.0)):
            assert _close(got, want)
        for got, want in zip(s._keltner_idx(prices, idx, 20, 10, 2.0), s._compute_keltner(window, 20, 10, 2.0)):
            assert _close(got, want)
        for got, want in zip(s._macd_idx(prices, idx, 12, 26, 9), s._compute_macd(window, 12, 26, 9)):
            assert _close(got, want)


def test_momentum_cached_matches_per_call_on_every_bar():
    rng = np.random.default_rng(5)
    prices = _walk(rng, 700)
    volumes = [float(v) for v in rng.integers(1_000, 9_000, 700)]
    s = MomentumStrategy({})
    scored = 0
    for idx in range(0, 700, 3):
        pv, vv = PrefixView(prices, idx + 1), PrefixView(volumes, idx + 1)
        assert _close(s._ema_at(pv, 50), s._ema(prices[: idx + 1], 50))
        assert _close(s._sma_at(pv, 200), s._sma(prices[: idx + 1], 200))
        assert _close(s._sma_at(vv, 20), s._sma(volumes[: idx + 1], 20))
        got = s._cross_sectional_score_at(pv, vv)
        want = s._cross_sectional_score(prices[: idx + 1], volumes[: idx + 1])
        assert (got is None) == (want is None)
        if want is not None:
            scored += 1
            assert _close(got, want, 1e-12)
    assert scored > 50  # the up-day gate passed often enough to exercise the score


def test_meta_deviation_zscore_matches_per_call():
    prices = _walk(np.random.default_rng(6), 500)
    s = MetaStrategy({})
    seen = 0
    for idx in range(0, 500, 5):
        got = s._deviation_zscore(PrefixView(prices, idx + 1))
        want = s._deviation_zscore(prices[: idx + 1])
        assert (got is None) == (want is None)
        if want is not None:
            seen += 1
            assert _close(got, want)
    assert seen > 50


def test_series_cache_recomputes_when_series_length_changes():
    cache = SeriesCache()
    series = [1.0, 2.0, 3.0]
    assert cache.get(series, "k", lambda: len(series)) == 3
    series.append(4.0)
    assert cache.get(series, "k", lambda: len(series)) == 4


# ----------------------------------------------------------------------
# Live path: ordinary growing list gives the same signals as the indexed view
# ----------------------------------------------------------------------

def _market_slice(data: dict, i: int, view: bool) -> dict:
    out = {}
    for sym, d in data.items():
        if view:
            p, v = PrefixView(d["prices"], i + 1), PrefixView(d["volumes"], i + 1)
        else:
            p, v = d["prices"][: i + 1], d["volumes"][: i + 1]
        out[sym] = {"prices": p, "volumes": v, "entry_price": d["prices"][0], "bar_time": d["timestamps"][i]}
    return out


_STRATEGY_CASES = {
    "mr_default": lambda: MeanReversionStrategy({"rsi_oversold": 45}),
    "mr_keltner": lambda: MeanReversionStrategy({"rsi_oversold": 45, "band_type": "keltner"}),
    "mr_mtf": lambda: MeanReversionStrategy(
        {"rsi_oversold": 55, "multi_timeframe": True, "timeframes": ["daily", "4h"]}
    ),
    "mr_volume": lambda: MeanReversionStrategy({"rsi_oversold": 45, "volume_confirmation": True, "min_volume_ratio": 0.8}),
    "momentum": lambda: MomentumStrategy({"fast_ma": 10, "slow_ma": 40, "volume_sma_period": 10}),
    "momentum_xs": lambda: MomentumStrategy(
        {"fast_ma": 10, "slow_ma": 40, "cross_sectional": True, "xs_top_n": 2}
    ),
    "meta": lambda: MetaStrategy({"momentum": {"fast_ma": 10, "slow_ma": 40}, "mean_reversion": {"rsi_oversold": 45}}),
}


@pytest.mark.parametrize("case", sorted(_STRATEGY_CASES))
def test_generate_signals_growing_window_matches_indexed_view(case):
    data = _universe()
    plain, indexed = _STRATEGY_CASES[case](), _STRATEGY_CASES[case]()
    n_signals = 0
    for i in range(45, 420, 3):
        a = plain.generate_signals(_market_slice(data, i, view=False))
        b = indexed.generate_signals(_market_slice(data, i, view=True))
        assert [(s.symbol, s.action, s.quantity, s.price) for s in a] == \
               [(s.symbol, s.action, s.quantity, s.price) for s in b]
        n_signals += len(a)
    assert n_signals > 0


# ----------------------------------------------------------------------
# Whole-backtest equivalence on synthetic data (fast)
# ----------------------------------------------------------------------

@pytest.mark.parametrize("case", sorted(_STRATEGY_CASES))
def test_backtest_trades_identical_indexed_vs_list_path(case):
    data = _universe()
    old = _run(_STRATEGY_CASES[case](), data, indexed=False)
    new = _run(_STRATEGY_CASES[case](), data, indexed=True)
    assert len(old["trades"]) > 0
    assert _trade_key(new["trades"]) == _trade_key(old["trades"])
    for key, want in old["metrics"].items():
        got = new["metrics"][key]
        assert got == pytest.approx(want, rel=1e-9, abs=1e-9), key
    assert new["equity_curve"] == pytest.approx(old["equity_curve"], rel=1e-9)


def test_backtester_hands_plain_lists_to_strategies_that_did_not_opt_in():
    seen = {}

    class Probe(MeanReversionStrategy):
        supports_indexed_series = False

        def generate_signals(self, market_data):
            for d in market_data.values():
                if "prices" in d:
                    seen["type"] = type(d["prices"])
            return []

    Backtester(strategy=Probe({}), dry_run=True, initial_capital=1000.0).run(_universe(2, 80))
    assert seen["type"] is list


def test_backtester_hands_prefix_views_with_bar_index_to_opted_in_strategies():
    seen = []

    class Probe(MeanReversionStrategy):
        def generate_signals(self, market_data):
            for d in market_data.values():
                if "prices" in d:
                    seen.append((type(d["prices"]), len(d["prices"]), d["bar_index"]))
            return []

    Backtester(strategy=Probe({}), dry_run=True, initial_capital=1000.0).run(_universe(2, 80))
    assert seen and all(t is PrefixView and n == i + 1 for t, n, i in seen)


# ----------------------------------------------------------------------
# Slow: the three current champions on the cached 35-symbol universe
# ----------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.timeout(1800, method="thread")
def test_champions_identical_trades_and_score_on_cached_universe():
    import research_loop as rl
    from prepare import download_data, load_screened_tickers

    growth, stable = load_screened_tickers()
    tickers = list(dict.fromkeys([*growth, *stable]))
    market = download_data(tickers, cache_only=True)
    if len(market) < 30:
        pytest.skip(f"cached universe has {len(market)} symbols (<30); cannot replay champions")

    hist = rl._convert_yfinance_to_backtest_format(market)
    families_checked = 0
    for family in ("mean_reversion", "momentum", "meta"):
        champ_file = REPO / "results" / f"current_champion_{family}.json"
        if not champ_file.exists():
            continue
        params = json.loads(champ_file.read_text())["params"]
        variant = {"strategy": family, "changes": params}
        outcome = {}
        for indexed in (False, True):
            strategy = rl._build_strategy_instance(variant)
            strategy.supports_indexed_series = indexed
            changes = variant["changes"]
            bt = Backtester(
                strategy=strategy,
                dry_run=True,
                initial_capital=rl.SIMULATED_CAPITAL,
                position_size_adjustment=changes.get("position_size_adjustment", "equal"),
                dynamic_allocation=changes.get("dynamic_allocation", "equal"),
                growth_base=float(changes.get("growth_base", 1.0)),
                reserve_pct=float(changes.get("reserve_pct", 0.20)),
                max_hold_days=int(changes.get("max_hold_days", 0)),
            )
            outcome[indexed] = bt.run(hist)
        old, new = outcome[False], outcome[True]
        assert len(old["trades"]) > 0, family
        assert _trade_key(new["trades"]) == _trade_key(old["trades"]), family

        scores = []
        for res in (old, new):
            trades = res["trades"]
            wins = [t["pnl"] for t in trades if t["pnl"] > 0]
            losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
            pf = sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf")
            m = res["metrics"]
            scores.append(rl._composite_score(
                sharpe=m.get("sharpe_ratio", 0.0),
                max_drawdown_pct=m.get("max_drawdown", 0.0),
                profit_factor=pf,
                win_rate=len(wins) / len(trades),
                trades_per_year=(rl.compute_trade_profile(trades) or {}).get("trades_per_year"),
                num_trades=len(trades),
            ))
        assert scores[1] == pytest.approx(scores[0], abs=1e-9), family
        assert math.isfinite(scores[0])
        families_checked += 1
    assert families_checked == 3
