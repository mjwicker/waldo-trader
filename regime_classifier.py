#!/usr/bin/env python3
"""
regime_classifier.py — Per-Instrument Regime Detection

Profiles each candidate instrument's price history and returns a regime label
("trending" or "ranging") so the research loop can route each symbol to the
strategy family that fits its current behaviour.

Three complementary signals are combined:
  1. Hurst exponent  — H > 0.55 → trending; H < 0.45 → ranging
  2. ADX (Average Directional Index) — ADX > 25 → trending
  3. Return autocorrelation (lag-1) — positive → trending; negative → ranging

Each metric casts a vote; majority wins.  When fewer than MIN_BARS bars are
available the function falls back to "trending" (momentum is the default
exploration path).

Public API
----------
classify_regime(prices: List[float], *, n_lags: int = 20) -> str
    Returns "trending" or "ranging".

classify_candidates(market_data: Dict[str, DataFrame]) -> Dict[str, str]
    Runs classify_regime over every symbol and returns a mapping
    {symbol: "trending" | "ranging"}.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd

# ── constants ──────────────────────────────────────────────────────────────

MIN_BARS = 60          # minimum price bars required for a meaningful profile
ADX_PERIOD = 14        # standard ADX smoothing window
HURST_MIN_WINDOW = 10  # smallest lag used in R/S analysis
HURST_MAX_WINDOW = 40  # largest lag used in R/S analysis
ADX_TREND_THRESHOLD = 25.0   # above this → trending
HURST_TREND_THRESHOLD = 0.55  # above this → trending
HURST_RANGE_THRESHOLD = 0.45  # below this → ranging (between is ambiguous)
AUTOCORR_LAG = 1               # lag for return autocorrelation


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
    curr_c = c[1:]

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


# ── Public API ─────────────────────────────────────────────────────────────

def classify_regime(
    prices: List[float],
    highs: List[float] | None = None,
    lows: List[float] | None = None,
) -> str:
    """
    Classify a single instrument's recent price history as "trending" or "ranging".

    Parameters
    ----------
    prices : list of float   Close prices, oldest first.
    highs  : list of float   High prices (optional; enables ADX vote).
    lows   : list of float   Low prices  (optional; enables ADX vote).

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

    if total_votes == 0:
        return "trending"  # fallback

    return "trending" if trending_votes >= ranging_votes else "ranging"


def classify_candidates(
    market_data: Dict[str, pd.DataFrame],
) -> Dict[str, str]:
    """
    Run regime classification across every symbol in market_data.

    Parameters
    ----------
    market_data : dict  {symbol: DataFrame}  as returned by prepare.download_data()

    Returns
    -------
    dict  {symbol: "trending" | "ranging"}
    """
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

        regimes[symbol] = classify_regime(prices, highs, lows)

    return regimes


def strategy_family_for_regime(regime: str) -> str:
    """Map a regime label to a strategy family name."""
    return "momentum" if regime == "trending" else "mean_reversion"
