#!/usr/bin/env python3
"""
regime_classifier.py — Per-Instrument Regime Detection

Profiles each candidate instrument's price history and returns a regime label
("trending" or "ranging") so the research loop can route each symbol to the
strategy family that fits its current behaviour.

Four complementary signals are combined:
  1. Hurst exponent  — H > 0.55 → trending; H < 0.45 → ranging
  2. ADX (Average Directional Index) — ADX > 25 → trending
  3. Return autocorrelation (lag-1) — positive → trending; negative → ranging
  4. Index breadth (SPY + QQQ) — both indices trending → bullish macro bias
     that nudges ambiguous stocks toward "trending"; both ranging → "ranging" nudge.

Each metric casts a vote; majority wins.  When fewer than MIN_BARS bars are
available the function falls back to "trending" (momentum is the default
exploration path).

Public API
----------
classify_regime(prices: List[float], *, n_lags: int = 20) -> str
    Returns "trending" or "ranging".

classify_candidates(market_data: Dict[str, DataFrame], index_data: Optional[Dict[str, DataFrame]] = None) -> Dict[str, str]
    Runs classify_regime over every symbol and returns a mapping
    {symbol: "trending" | "ranging"}.
    index_data, if provided, must contain DataFrames keyed by index symbols
    (e.g. "SPY", "QQQ").  When omitted the index vote is skipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

# ── constants ──────────────────────────────────────────────────────────────

MIN_BARS = 60          # minimum price bars required for a meaningful profile
ADX_PERIOD = 14        # standard ADX smoothing window
HURST_MIN_WINDOW = 10  # smallest lag used in R/S analysis
HURST_MAX_WINDOW = 40  # largest lag used in R/S analysis
ADX_TREND_THRESHOLD = 25.0   # above this → trending
HURST_TREND_THRESHOLD = 0.55  # above this → trending
HURST_RANGE_THRESHOLD = 0.45  # below this → ranging (between is ambiguous)
AUTOCORR_LAG = 1               # lag for return autocorrelation

# ── index constants ─────────────────────────────────────────────────────────
INDEX_SYMBOLS = ("SPY", "QQQ")           # broad-market indices used as macro filter
INDEX_MA_FAST = 20                       # fast MA period for index trend detection
INDEX_MA_SLOW = 50                       # slow MA period for index trend detection
INDEX_MIN_BARS = INDEX_MA_SLOW + 5      # minimum bars needed to evaluate index regime

# ── volatility override constants ──────────────────────────────────────────
BASELINE_WINDOW = 20              # trading days for rolling baseline + σ
VOLATILITY_TRIGGER_SIGMA = 2.0    # σ multiples required to fire momentum override
MOMENTUM_EXIT_RETRACEMENT = 0.10  # fraction of move to give back before exiting
STATE_FILE = Path(__file__).parent / "data" / "regime_state.json"


# ── Hurst exponent (R/S analysis) ─────────────────────────────────────────

def _hurst_exponent(prices: List[float]) -> float | None:
    """
    Estimate the Hurst exponent via rescaled range (R/S) analysis.

    Returns a float in [0, 1] or None if there is not enough data.
    H ~0.5  → random walk (no memory)
    H > 0.5 → trending (persistence)
    H < 0.5 → mean-reverting (anti-persistence)
    """
    n = len(prices)
    if n < HURST_MIN_WINDOW * 2:
        return None

    log_prices = np.log(np.array(prices, dtype=float))
    lags: List[int] = []
    rs_values: List[float] = []

    window = HURST_MIN_WINDOW
    while window <= min(HURST_MAX_WINDOW, n // 2):
        sub_rs: List[float] = []
        for start in range(0, n - window + 1, window):
            chunk = log_prices[start : start + window]
            mean = chunk.mean()
            deviation = np.cumsum(chunk - mean)
            r = deviation.max() - deviation.min()
            s = chunk.std(ddof=1)
            if s > 0:
                sub_rs.append(r / s)
        if sub_rs:
            lags.append(window)
            rs_values.append(float(np.mean(sub_rs)))
        window = int(window * 1.5) + 1

    if len(lags) < 2:
        return None

    log_lags = np.log(lags)
    log_rs = np.log(rs_values)
    slope, _ = np.polyfit(log_lags, log_rs, 1)
    return float(slope)


def _hurst_lags(n: int) -> List[int]:
    """The R/S window sizes _hurst_exponent walks for an n-bar window (10, 16, 25, 38 at n=120)."""
    lags: List[int] = []
    window = HURST_MIN_WINDOW
    while window <= min(HURST_MAX_WINDOW, n // 2):
        lags.append(window)
        window = int(window * 1.5) + 1
    return lags


def rolling_window_metrics(
    prices: "NDArray[np.float64] | List[float]", window: int
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Hurst exponent and lag-1 return autocorrelation for every full ``window``-bar
    window of a price series, computed in one pass per symbol.

    Entry i of each output is the value _hurst_exponent / _return_autocorr would
    return for prices[i - window + 1 : i + 1]; the same R/S formula and the same
    least-squares slope, evaluated over sliding windows instead of one window per
    call.  Entries are NaN where no full window exists (the first window - 1
    bars) and wherever the vectorized form cannot reproduce the reference
    (a flat chunk with zero std leaves a lag without R/S values, a zero-variance
    window, a non-finite price).  Callers treat NaN as "call the reference
    function", so the per-window functions stay the single source of truth for
    every edge case.

    Floating-point summation order differs from the reference, so values agree
    to roughly 1e-15, not bit-for-bit.
    """
    p = np.asarray(prices, dtype=float)
    n = p.shape[0]
    hurst = np.full(n, np.nan)
    autocorr = np.full(n, np.nan)
    if window < MIN_BARS or n < window:
        return hurst, autocorr

    n_win = n - window + 1
    starts = np.arange(n_win)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.log(p)

        # --- Hurst ---
        lags = _hurst_lags(window)
        if len(lags) >= 2:
            mean_rs = np.empty((n_win, len(lags)))
            count_ok = np.ones(n_win, dtype=bool)
            for j, w in enumerate(lags):
                chunks = sliding_window_view(log_p, w)  # row i = log_p[i : i + w]
                dev = np.cumsum(chunks - chunks.mean(axis=1, keepdims=True), axis=1)
                r = dev.max(axis=1) - dev.min(axis=1)
                s = chunks.std(axis=1, ddof=1)
                rs = np.where(s > 0, r / s, np.nan)
                # window t uses the non-overlapping chunks starting at t, t+w, ...
                idx = starts[:, None] + w * np.arange(window // w)[None, :]
                vals = rs[idx]
                valid = np.isfinite(vals)
                cnt = valid.sum(axis=1)
                count_ok &= cnt > 0
                mean_rs[:, j] = np.where(valid, vals, 0.0).sum(axis=1) / np.maximum(cnt, 1)
            x = np.log(np.array(lags, dtype=float))
            xc = x - x.mean()
            y = np.log(mean_rs)
            slope = ((y - y.mean(axis=1, keepdims=True)) * xc).sum(axis=1) / (xc * xc).sum()
            slope = np.where(count_ok & np.isfinite(slope), slope, np.nan)
            hurst[window - 1 :] = slope

        # --- lag-1 autocorrelation of log returns ---
        lr = np.diff(log_p)
        a = sliding_window_view(lr[1:], window - 2)   # x_t = r[t+1 .. t+window-2]
        b = sliding_window_view(lr[:-1], window - 2)  # y_t = r[t   .. t+window-3]
        ac = _row_pearson(a, b)
        autocorr[window - 1 :] = np.where(np.isfinite(ac), ac, np.nan)

    return hurst, autocorr


def _row_pearson(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pearson correlation of each row of a with the same row of b."""
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    return num / den


# ── ADX ───────────────────────────────────────────────────────────────────

def _adx(highs: List[float], lows: List[float], closes: List[float], period: int = ADX_PERIOD) -> float | None:
    """
    Compute the ADX from high/low/close arrays.

    Returns the most recent ADX value or None if data is insufficient.
    """
    n = len(closes)
    if n < period * 2 + 1:
        return None

    h = np.array(highs, dtype=float)
    lo = np.array(lows, dtype=float)
    c = np.array(closes, dtype=float)

    # True range
    prev_c = c[:-1]
    curr_h = h[1:]
    curr_l = lo[1:]

    tr = np.maximum(curr_h - curr_l,
         np.maximum(np.abs(curr_h - prev_c),
                    np.abs(curr_l - prev_c)))

    # Directional movement
    up_move = curr_h - h[:-1]
    down_move = lo[:-1] - curr_l

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # Wilder smoothing (RMA)
    def _rma(arr: np.ndarray, p: int) -> np.ndarray:
        out = np.empty(len(arr))
        out[0] = arr[:p].mean()
        k = 1.0 / p
        for i in range(1, len(arr)):
            out[i] = out[i - 1] * (1 - k) + arr[i] * k
        return out

    atr_s = _rma(tr, period)
    plus_s = _rma(plus_dm, period)
    minus_s = _rma(minus_dm, period)

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * np.where(atr_s > 0, plus_s / atr_s, 0.0)
        minus_di = 100.0 * np.where(atr_s > 0, minus_s / atr_s, 0.0)
        di_sum = plus_di + minus_di
        dx = np.where(di_sum > 0, 100.0 * np.abs(plus_di - minus_di) / di_sum, 0.0)

    adx_arr = _rma(dx, period)
    return float(adx_arr[-1])


# ── Autocorrelation ────────────────────────────────────────────────────────

def _return_autocorr(prices: List[float], lag: int = AUTOCORR_LAG) -> float | None:
    """
    Compute lag-n autocorrelation of log returns.

    Positive → returns tend to continue in the same direction (trending).
    Negative → returns tend to reverse (mean-reverting).
    """
    if len(prices) < lag + 20:
        return None
    log_returns = np.diff(np.log(np.array(prices, dtype=float)))
    if len(log_returns) < lag + 2:
        return None
    series = pd.Series(log_returns)
    return float(series.autocorr(lag=lag))


# ── Per-symbol momentum override state ────────────────────────────────────

class RegimeStateStore:
    """
    Persists per-symbol volatility-override state across cron invocations.

    Written to data/regime_state.json after every classify_candidates() call.
    Each entry tracks whether a momentum trigger is active, the baseline price
    at trigger time, the direction ("up"/"down"), and the peak price reached
    since trigger.
    """

    def __init__(self, path: Path = STATE_FILE):
        self.path = path
        self._data: Dict[str, Dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                with open(self.path) as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {}

    def save(self) -> None:
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with open(self.path, "w") as f:
            json.dump(self._data, f, indent=2)

    def get(self, symbol: str) -> Dict:
        return self._data.get(symbol, {})

    def set(self, symbol: str, entry: Dict) -> None:
        self._data[symbol] = entry

    def clear(self, symbol: str) -> None:
        self._data.pop(symbol, None)

    def update_index_signal(self, symbol: str, index_vote: Optional[str]) -> None:
        """Record the macro index signal used in the most recent classification."""
        entry = dict(self._data.get(symbol, {}))
        entry["last_index_signal"] = index_vote if index_vote is not None else "abstain"
        self._data[symbol] = entry


# ── Volatility override helpers ────────────────────────────────────────────

def _compute_baseline_and_sigma(prices: List[float]) -> Tuple[float, float]:
    """
    Median price and daily-return σ over the last BASELINE_WINDOW bars.

    Returns (baseline_price, sigma_as_fraction_of_price).
    Excludes the current bar so today's spike doesn't contaminate the reference.
    """
    window = prices[-BASELINE_WINDOW:]
    baseline = float(np.median(window))
    log_returns = np.diff(np.log(np.array(window, dtype=float)))
    sigma = float(np.std(log_returns, ddof=1)) if len(log_returns) >= 2 else 0.0
    return baseline, sigma


def apply_volatility_override(
    symbol: str,
    prices: List[float],
    state_store: RegimeStateStore,
) -> Optional[str]:
    """
    Check for a volatility-triggered momentum override.

    Returns "trending" when an active override is in force, or None to let
    classify_regime() decide normally.

    Trigger:  |today's return| >= VOLATILITY_TRIGGER_SIGMA × rolling σ
    Exit:     price gives back MOMENTUM_EXIT_RETRACEMENT of the total move
              above the baseline at trigger time.

              For an upward event:
                move = peak_since_trigger - baseline_at_trigger
                exit when price < baseline_at_trigger + move × (1 - 0.10)

              For a downward event:
                move = baseline_at_trigger - trough_since_trigger
                exit when price > baseline_at_trigger - move × (1 - 0.10)

    After exiting, a new trigger on the same bar is still evaluated — a big
    reversal candle can exit one regime and enter the opposite in one step.
    """
    if len(prices) < BASELINE_WINDOW + 2:
        return None

    # Baseline computed from all-but-last bar so the triggering move itself
    # is not included in the reference σ.
    baseline, sigma = _compute_baseline_and_sigma(prices[:-1])
    if sigma == 0:
        return None

    current_price = prices[-1]
    daily_return = (prices[-1] - prices[-2]) / prices[-2]

    entry = state_store.get(symbol)

    # ── Active override: update peak, then check exit ─────────────────────
    if entry.get("triggered"):
        direction = entry["direction"]
        baseline_at_trigger = entry["baseline_at_trigger"]
        peak = entry["peak_since_trigger"]

        peak = max(peak, current_price) if direction == "up" else min(peak, current_price)
        entry["peak_since_trigger"] = peak

        if direction == "up":
            move = peak - baseline_at_trigger
            exit_price = (
                baseline_at_trigger + move * (1 - MOMENTUM_EXIT_RETRACEMENT)
                if move > 0 else baseline_at_trigger
            )
            should_exit = current_price < exit_price
        else:
            move = baseline_at_trigger - peak
            exit_price = (
                baseline_at_trigger - move * (1 - MOMENTUM_EXIT_RETRACEMENT)
                if move > 0 else baseline_at_trigger
            )
            should_exit = current_price > exit_price

        if not should_exit:
            state_store.set(symbol, entry)
            return "trending"

        state_store.clear(symbol)
        # Fall through: check whether today's bar independently fires a new trigger.

    # ── No active override: check for a fresh trigger ─────────────────────
    if abs(daily_return) >= VOLATILITY_TRIGGER_SIGMA * sigma:
        state_store.set(symbol, {
            "triggered": True,
            "direction": "up" if daily_return > 0 else "down",
            "baseline_at_trigger": baseline,
            "peak_since_trigger": current_price,
        })
        return "trending"

    return None


# ── Index-aware macro signal ───────────────────────────────────────────────

def _index_regime_vote(index_data: Dict[str, pd.DataFrame]) -> Optional[str]:
    """
    Derive a macro regime vote from broad-market index DataFrames.

    Strategy: for each index in INDEX_SYMBOLS, check whether its fast SMA
    (INDEX_MA_FAST) is above its slow SMA (INDEX_MA_SLOW) on the most recent
    bar.  This is a pure trend-following signal — fast > slow means the index
    is in an uptrend.

    Voting:
      - Both indices trending up   → "trending"
      - Both indices NOT trending  → "ranging"
      - Mixed (one each)           → None (abstain; no macro consensus)
      - Missing / insufficient data for an index → that index is excluded

    Returns "trending", "ranging", or None.
    """
    votes_trending = 0
    votes_ranging = 0

    for sym in INDEX_SYMBOLS:
        df = index_data.get(sym)
        if df is None or df.empty:
            continue

        close_col = "Close" if "Close" in df.columns else (
            "Adj Close" if "Adj Close" in df.columns else df.columns[0]
        )
        prices: List[float] = df[close_col].dropna().tolist()
        if len(prices) < INDEX_MIN_BARS:
            continue

        fast_ma = float(np.mean(prices[-INDEX_MA_FAST:]))
        slow_ma = float(np.mean(prices[-INDEX_MA_SLOW:]))

        if fast_ma > slow_ma:
            votes_trending += 1
        else:
            votes_ranging += 1

    if votes_trending > 0 and votes_ranging == 0:
        return "trending"
    if votes_ranging > 0 and votes_trending == 0:
        return "ranging"
    return None  # mixed or no data — abstain


# ── Public API ─────────────────────────────────────────────────────────────

def classify_regime(
    prices: List[float],
    highs: List[float] | None = None,
    lows: List[float] | None = None,
    index_vote: Optional[str] = None,
) -> str:
    """
    Classify a single instrument's recent price history as "trending" or "ranging".

    Parameters
    ----------
    prices     : list of float   Close prices, oldest first.
    highs      : list of float   High prices (optional; enables ADX vote).
    lows       : list of float   Low prices  (optional; enables ADX vote).
    index_vote : "trending", "ranging", or None.
                 Pre-computed macro vote from _index_regime_vote().  When
                 provided it is added to the ballot as a fourth signal; None
                 means the index ballot slot is skipped (abstain).

    Returns
    -------
    "trending" or "ranging"
    """
    if len(prices) < MIN_BARS:
        return "trending"  # default — keeps momentum as the exploratory path

    trending_votes = 0
    ranging_votes = 0
    total_votes = 0

    # --- Vote 1: Hurst exponent ---
    h = _hurst_exponent(prices)
    if h is not None:
        total_votes += 1
        if h > HURST_TREND_THRESHOLD:
            trending_votes += 1
        elif h < HURST_RANGE_THRESHOLD:
            ranging_votes += 1
        else:
            # ambiguous band — cast a weak vote based on direction from 0.5
            if h >= 0.5:
                trending_votes += 1
            else:
                ranging_votes += 1

    # --- Vote 2: ADX ---
    if highs is not None and lows is not None:
        adx_val = _adx(highs, lows, prices)
        if adx_val is not None:
            total_votes += 1
            if adx_val > ADX_TREND_THRESHOLD:
                trending_votes += 1
            else:
                ranging_votes += 1

    # --- Vote 3: Return autocorrelation ---
    ac = _return_autocorr(prices)
    if ac is not None:
        total_votes += 1
        if ac > 0:
            trending_votes += 1
        else:
            ranging_votes += 1

    # --- Vote 4: Macro index breadth (SPY/QQQ) ---
    if index_vote is not None:
        total_votes += 1
        if index_vote == "trending":
            trending_votes += 1
        else:
            ranging_votes += 1

    if total_votes == 0:
        return "trending"  # fallback

    return "trending" if trending_votes >= ranging_votes else "ranging"


def classify_regime_with_confidence(
    prices: List[float],
    highs: List[float] | None = None,
    lows: List[float] | None = None,
    index_vote: Optional[str] = None,
    *,
    hurst: Optional[float] = None,
    autocorr: Optional[float] = None,
) -> Tuple[str, float]:
    """
    Classify regime and return a confidence score in [0.5, 1.0].

    Confidence is the fraction of votes won by the majority label
    (winner_votes / total_votes).  A unanimous 4-of-4 ballot returns 1.0;
    a 2-of-4 tie defaults to the "trending" label with confidence 0.5.
    When fewer than MIN_BARS are available the function returns
    ("trending", 0.5) — default with minimum confidence.

    Parameters
    ----------
    prices, highs, lows, index_vote — same as classify_regime().
    hurst, autocorr — optional precomputed values for exactly this ``prices``
        window (from rolling_window_metrics()).  None means compute with the
        per-window reference functions, which is what every caller except the
        meta backtest does.

    Returns
    -------
    (label, confidence) where label is "trending" or "ranging" and
    confidence is in [0.5, 1.0].
    """
    if len(prices) < MIN_BARS:
        return "trending", 0.5  # default — minimum confidence

    trending_votes = 0
    ranging_votes = 0
    total_votes = 0

    # --- Vote 1: Hurst exponent ---
    h = hurst if hurst is not None else _hurst_exponent(prices)
    if h is not None:
        total_votes += 1
        if h > HURST_TREND_THRESHOLD:
            trending_votes += 1
        elif h < HURST_RANGE_THRESHOLD:
            ranging_votes += 1
        else:
            if h >= 0.5:
                trending_votes += 1
            else:
                ranging_votes += 1

    # --- Vote 2: ADX ---
    if highs is not None and lows is not None:
        adx_val = _adx(highs, lows, prices)
        if adx_val is not None:
            total_votes += 1
            if adx_val > ADX_TREND_THRESHOLD:
                trending_votes += 1
            else:
                ranging_votes += 1

    # --- Vote 3: Return autocorrelation ---
    ac = autocorr if autocorr is not None else _return_autocorr(prices)
    if ac is not None:
        total_votes += 1
        if ac > 0:
            trending_votes += 1
        else:
            ranging_votes += 1

    # --- Vote 4: Macro index breadth (SPY/QQQ) ---
    if index_vote is not None:
        total_votes += 1
        if index_vote == "trending":
            trending_votes += 1
        else:
            ranging_votes += 1

    if total_votes == 0:
        return "trending", 0.5  # fallback — minimum confidence

    if trending_votes >= ranging_votes:
        return "trending", trending_votes / total_votes
    return "ranging", ranging_votes / total_votes


def classify_candidates(
    market_data: Dict[str, pd.DataFrame],
    state_store: Optional[RegimeStateStore] = None,
    index_data: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, str]:
    """
    Run regime classification across every symbol in market_data.

    Parameters
    ----------
    market_data  : dict  {symbol: DataFrame}  as returned by prepare.download_data()
    state_store  : RegimeStateStore, optional.  Loads from / saves to
                   data/regime_state.json by default.  Pass an explicit store
                   (e.g. with a custom path or in-memory dict) in tests.
    index_data   : dict  {symbol: DataFrame}, optional.  DataFrames for broad-
                   market index instruments (e.g. SPY, QQQ).  When provided, a
                   fourth macro vote is added to each symbol's ballot via
                   _index_regime_vote().  Symbols that also appear in index_data
                   are classified normally using their own price history — the
                   index data is only used for the macro vote, not overriding
                   the per-symbol signals.

    Returns
    -------
    dict  {symbol: "trending" | "ranging"}

    Classification order
    --------------------
    1. Volatility override — if today's return is ≥ 2 σ, or an active momentum
       event has not yet given back 10 % of its move, the symbol is "trending"
       regardless of price-history metrics.
    2. Price-history classifier (Hurst + ADX + autocorrelation + index breadth)
       — used when no override is active.
    """
    if state_store is None:
        state_store = RegimeStateStore()

    # Compute the single macro vote once and reuse for all symbols.
    macro_vote: Optional[str] = None
    if index_data:
        macro_vote = _index_regime_vote(index_data)

    regimes: Dict[str, str] = {}

    for symbol, df in market_data.items():
        if df is None or df.empty:
            regimes[symbol] = "trending"
            continue

        close_col = "Close" if "Close" in df.columns else (
            "Adj Close" if "Adj Close" in df.columns else df.columns[0]
        )
        prices = df[close_col].dropna().tolist()

        highs = df["High"].dropna().tolist() if "High" in df.columns else None
        lows = df["Low"].dropna().tolist() if "Low" in df.columns else None

        # Align lengths if high/low series exist
        if highs is not None and lows is not None:
            min_len = min(len(prices), len(highs), len(lows))
            prices = prices[-min_len:]
            highs = highs[-min_len:]
            lows = lows[-min_len:]

        override = apply_volatility_override(symbol, prices, state_store)
        if override is not None:
            regimes[symbol] = override
        else:
            regimes[symbol] = classify_regime(prices, highs, lows, index_vote=macro_vote)
        state_store.update_index_signal(symbol, macro_vote)

    state_store.save()
    return regimes


def strategy_family_for_regime(regime: str) -> str:
    """Map a regime label to a strategy family name."""
    return "momentum" if regime == "trending" else "mean_reversion"
