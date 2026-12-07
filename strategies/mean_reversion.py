import logging
from datetime import datetime

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .base import (
    BaseStrategy,
    SeriesCache,
    TradeSignal,
    ewm_mean_array,
    indexed_position,
    rolling_mean_fresh,
    rolling_std_fresh,
)

logger = logging.getLogger("waldotrader.mean_reversion")

# Scale-in step depths for scale_in_mode="percentile" (T-TRADER-SCALEIN-LADDER-1).
# These are fixed design constants, not tuned parameters: the percentiles are
# the quartiles of the symbol's own drawdown history, and the window is one
# trading month (about 20 daily bars, the same span as the default Bollinger
# length), long enough to ignore single-bar noise and short enough that the
# "recent high" is still relevant to a mean-reversion entry. The A/B harness
# owns any sweep over these values; do not tune them here.
SCALE_IN_PERCENTILES: tuple[float, ...] = (25.0, 50.0, 75.0)
SCALE_IN_DRAWDOWN_WINDOW = 20
# Fewer positive drawdowns than this and the percentiles are noise; the
# strategy falls back to the fixed scale_in_pct depth for that bar.
SCALE_IN_MIN_DRAWDOWN_SAMPLES = 10
SCALE_IN_MODES = ("fixed", "percentile")

# Trough-anchored stop (T-TRADER-STOP-ANCHOR-1). stop_mode="entry" (default) is
# the original stop: stop_loss_percent below the average entry price.
# stop_mode="trough" anchors the stop to a recovered bottom instead.
STOP_MODES = ("entry", "trough")
TROUGH_ANCHORS = ("recent", "lowest")
# A trough is the lowest close within this many bars either side (from the
# approved task: +-10 trading days).
TROUGH_HALF_WINDOW = 10
# Troughs older than this many bars (18 months of trading days) are ignored.
TROUGH_LOOKBACK = 378
# PLACEHOLDER defaults for R (recovery rise, percent), H (bars the recovery
# must hold) and x (stop buffer below the anchor, percent). They exist only so
# the flag runs out of the box; the A/B harness owns the grid and sets the real
# values. Do not tune them here. max_loss (25%) is a task-specified default.
DEFAULT_TROUGH_RECOVERY_PCT = 20.0
DEFAULT_TROUGH_RECOVERY_BARS = 5
DEFAULT_TROUGH_STOP_BUFFER_PCT = 3.0
DEFAULT_MAX_LOSS_PCT = 25.0


def recovered_trough_anchor(
    closes,
    mode: str = "recent",
    recovery_pct: float = DEFAULT_TROUGH_RECOVERY_PCT,
    recovery_bars: int = DEFAULT_TROUGH_RECOVERY_BARS,
    half_window: int = TROUGH_HALF_WINDOW,
    lookback: int = TROUGH_LOOKBACK,
) -> float | None:
    """Close of the anchoring recovered trough, or None when there is none.

    ``closes`` ends at the bar being decided (bar t, inclusive); nothing after
    it is read, so the anchor on bar t cannot depend on later prices. Closing
    prices only: the backtester feed carries no intraday highs or lows.

    A trough is a bar k whose close is the lowest close within ``half_window``
    bars either side (ties count). It needs a full window on both sides, so it
    is only confirmed ``half_window`` bars after it happened, and only the
    last ``lookback`` bars are eligible (k > t - lookback).

    A trough is recovered once, after it, ``recovery_bars`` consecutive closes
    all sit at or above ``close[k] * (1 + recovery_pct / 100)``. It stays
    recovered from then on (the first bar where both recovery and
    confirmation hold is e_k).

    Break rule: a close below the trough after e_k voids it for good. The
    check reads closes up to bar t-1, so the bar being decided is still
    judged against the anchor that stood before it (otherwise a close under
    the anchor would void the anchor before the anchored stop, which sits
    below the anchor, could ever fire).

    ``mode`` picks among surviving troughs: "recent" is the latest trough,
    "lowest" the one with the smallest close.
    """
    if mode not in TROUGH_ANCHORS:
        raise ValueError(f"mode must be one of {TROUGH_ANCHORS}, got {mode!r}")
    recovery_bars = int(recovery_bars)
    if recovery_bars < 1:
        raise ValueError(f"recovery_bars must be >= 1, got {recovery_bars}")
    # Troughs need half_window bars of context on the left, so keep that much
    # beyond the lookback and nothing older.
    c = np.asarray(closes[-(lookback + half_window):], dtype=float)
    n = c.size
    span = 2 * half_window + 1
    if n < span:
        return None
    # Window i covers bars i .. i + 2 * half_window, centred on bar i + half_window.
    window_min = sliding_window_view(c, span).min(axis=1)
    centres = np.arange(half_window, half_window + window_min.size)
    is_trough = c[centres] <= window_min
    # Eligible: age k > t - lookback, i.e. k >= n - lookback in this slice.
    is_trough &= centres >= n - lookback
    ones = np.ones(recovery_bars, dtype=np.int32)
    survivors: list[tuple[int, float]] = []
    for k in centres[is_trough]:
        level = c[k] * (1.0 + recovery_pct / 100.0)
        at_level = (c[k + 1:] >= level).astype(np.int32)
        if at_level.size < recovery_bars:
            continue
        run_complete = np.convolve(at_level, ones, mode="valid") == recovery_bars
        hits = np.flatnonzero(run_complete)
        if hits.size == 0:
            continue
        recovered_at = k + 1 + int(hits[0]) + recovery_bars - 1
        e_k = max(recovered_at, k + half_window)
        if e_k > n - 1:
            continue
        # Closes in (e_k, t-1]; the current bar t is judged against the anchor.
        if np.any(c[e_k + 1:n - 1] < c[k]):
            continue
        survivors.append((int(k), float(c[k])))
    if not survivors:
        return None
    if mode == "recent":
        return survivors[-1][1]
    return min(close for _k, close in survivors)


def percentile_drawdown_depths(
    history,
    window: int = SCALE_IN_DRAWDOWN_WINDOW,
    percentiles: tuple[float, ...] = SCALE_IN_PERCENTILES,
    min_samples: int = SCALE_IN_MIN_DRAWDOWN_SAMPLES,
) -> tuple[float, ...] | None:
    """Scale-in depths (in percent) from a symbol's own drawdown history.

    A drawdown is one close's fall from the highest close in the trailing
    ``window`` bars ending at that close (inclusive), as a percent of that
    high. Bars sitting at their window high have no drawdown and are left out,
    so the percentiles describe the size of actual dips, not the share of bars
    that were not dipping. The first ``window - 1`` bars have no full window
    and are skipped.

    ``history`` must hold only bars strictly before the bar being decided
    (the caller passes ``prices[:-1]``), so nothing here can see the present
    or the future. Returns one depth per entry of ``percentiles`` (ascending),
    or None when fewer than ``min_samples`` drawdowns exist.
    """
    closes = np.asarray(list(history), dtype=float)
    if closes.size < window:
        return None
    rolling_high = pd.Series(closes).rolling(window).max().to_numpy()
    valid = ~np.isnan(rolling_high) & (rolling_high > 0)
    drawdowns = (rolling_high[valid] - closes[valid]) / rolling_high[valid] * 100.0
    drawdowns = drawdowns[drawdowns > 0]
    if drawdowns.size < min_samples:
        return None
    return tuple(float(np.percentile(drawdowns, q)) for q in percentiles)


class MeanReversionStrategy(BaseStrategy):
    """
    Stable segment strategy.
    Ping-pong / mean reversion with tight stop-loss.
    Uses real RSI, MACD, and Bollinger Bands from pandas-ta.

    Multi-timeframe alignment (optional):
        When multi_timeframe=True, RSI and BB signals must agree across all
        listed timeframes before a buy signal is emitted.  The 4h timeframe is
        synthesised by resampling daily bars (every 4 bars ≈ 4 trading hours,
        approximated from daily close series).  If 4h data cannot be derived
        (fewer than bb_length * 4h-bars available), the strategy degrades
        gracefully to daily-only and logs a warning.
    """

    # Backtester.run() may hand this strategy PrefixView series (bar index plus
    # a reference to the full series); indicators are then computed once per
    # symbol per parameter set and read at the current bar. Plain lists (live
    # path, tests) fall back to the original per-call computation.
    supports_indexed_series = True

    def __init__(self, config: dict):
        super().__init__("MeanReversion", config)
        self._cache = SeriesCache()
        self.rsi_period = config.get("rsi_period", 14)
        self.rsi_oversold = config.get("rsi_oversold", 30)
        self.rsi_overbought = config.get("rsi_overbought", 70)
        self.bb_length = config.get("bb_length", 20)
        self.bb_std = config.get("bb_std", 2.0)
        self.macd_fast = config.get("macd_fast", 12)
        self.macd_slow = config.get("macd_slow", 26)
        self.macd_signal = config.get("macd_signal", 9)
        self.stop_loss_percent = config.get("stop_loss_percent", 5.0)
        self.take_profit_percent = config.get("take_profit_percent", 8.0)
        self.volume_confirmation = config.get("volume_confirmation", False)
        self.min_volume_ratio = config.get("min_volume_ratio", 1.5)
        self.volume_window = config.get("volume_window", 20)
        # Multi-timeframe config
        self.multi_timeframe: bool = config.get("multi_timeframe", False)
        self.timeframes: list[str] = config.get("timeframes", ["daily"])
        # Band type (T-TRADER-KELTNER-1): "bollinger" (default, unchanged behavior)
        # or "keltner" — a config-driven alternate band, not a separate strategy
        # family (see _compute_keltner below). Keep Keltner-specific keys out of
        # Bollinger variant JSONs and vice versa — _mutate_variant() mutates every
        # numeric in `changes`, so a variant carrying both wastes search dimensions.
        self.band_type: str = config.get("band_type", "bollinger")
        self.keltner_ema_period = config.get("keltner_ema_period", 20)
        self.keltner_atr_period = config.get("keltner_atr_period", 10)
        self.keltner_mult = config.get("keltner_mult", 2.0)
        # Trailing stop (TR-EVOLVE-PARAMS-1): ported from MomentumStrategy so
        # the mean_reversion research loop can evolve exit behaviour beyond
        # the fixed stop_loss/take_profit pair.
        self.trailing_stop_pct = config.get("trailing_stop_pct", 5.0)
        self.trim_fraction = config.get("trim_fraction", 0.4)
        self.min_position_value = config.get("min_position_value", 5.0)
        self._position_peaks: dict[str, float] = {}
        # Scaling in/out (TR-MEANREV-SCALE-1): lets mean_reversion express
        # conviction through position sizing instead of a single binary
        # buy/sell, so it can compete with momentum on composite score.
        self.scale_in_pct = config.get("scale_in_pct", 5.0)
        self.scale_in_fraction = config.get("scale_in_fraction", 0.3)
        self.max_scales = config.get("max_scales", 3)
        self.scale_out_pct = config.get("scale_out_pct", 5.0)
        self.scale_out_fraction = config.get("scale_out_fraction", 0.5)
        # Scale-in ladder (T-TRADER-SCALEIN-LADDER-1). "fixed" (default) keeps
        # the original behavior: every step sits scale_in_pct below cost basis.
        # "percentile" puts step k at the k-th of the symbol's own 25th/50th/75th
        # percentile drawdown depths (see percentile_drawdown_depths).
        self.scale_in_mode = config.get("scale_in_mode", "fixed")
        if self.scale_in_mode not in SCALE_IN_MODES:
            raise ValueError(
                f"scale_in_mode must be one of {SCALE_IN_MODES}, got {self.scale_in_mode!r}"
            )
        # Total-exposure cap per symbol in base slots, applied in both modes.
        # A position starts at 1 slot and each scale-in adds scale_in_fraction,
        # so the fixed-mode default (1 + 3 x 0.3 = 1.9) stays under 2.0.
        self.max_position_slots = float(config.get("max_position_slots", 2.0))
        # Trough-anchored stop (T-TRADER-STOP-ANCHOR-1). "entry" (default)
        # keeps the original stop_loss_percent-below-entry rule untouched.
        # "trough" stops at (recovered trough close) x (1 - trough_stop_buffer_pct),
        # falls back to the entry stop when no trough anchors, and is never
        # lower than entry x (1 - max_loss_pct). See recovered_trough_anchor.
        # The R/H/x values are placeholders the A/B harness owns.
        self.stop_mode = config.get("stop_mode", "entry")
        if self.stop_mode not in STOP_MODES:
            raise ValueError(f"stop_mode must be one of {STOP_MODES}, got {self.stop_mode!r}")
        self.trough_anchor = config.get("trough_anchor", "recent")
        if self.trough_anchor not in TROUGH_ANCHORS:
            raise ValueError(
                f"trough_anchor must be one of {TROUGH_ANCHORS}, got {self.trough_anchor!r}"
            )
        self.trough_recovery_pct = float(
            config.get("trough_recovery_pct", DEFAULT_TROUGH_RECOVERY_PCT)
        )
        self.trough_recovery_bars = int(
            config.get("trough_recovery_bars", DEFAULT_TROUGH_RECOVERY_BARS)
        )
        if self.trough_recovery_bars < 1:
            raise ValueError(
                f"trough_recovery_bars must be >= 1, got {self.trough_recovery_bars}"
            )
        self.trough_stop_buffer_pct = float(
            config.get("trough_stop_buffer_pct", DEFAULT_TROUGH_STOP_BUFFER_PCT)
        )
        self.max_loss_pct = float(config.get("max_loss_pct", DEFAULT_MAX_LOSS_PCT))
        # Per-symbol scaling state. _cost_basis mirrors the Backtester's own
        # volume-weighted average entry price (Position.entry_price, synced
        # back via market_data[symbol]["entry_price"]) rather than
        # recomputing the average independently — the Backtester already
        # does this averaging exactly on every fill (backtest.py
        # _process_signal), so tracking a second, approximate copy here
        # would only risk drift. _scale_count and _peak_since_entry have no
        # Backtester equivalent and are strategy-owned.
        self._cost_basis: dict[str, float] = {}
        self._scale_count: dict[str, int] = {}
        self._peak_since_entry: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Resampling helpers
    # ------------------------------------------------------------------

    def _resample_to_4h(self, prices: list[float]) -> list[float]:
        """Approximate 4h bars from a daily close series.

        Each "4h bar" is the close of every 4th daily bar (i.e. bars 3, 7, 11…
        in 0-based indexing).  This is a simple approximation: real intraday 4h
        bars would use intraday data, but for backtesting on daily CSVs this
        provides a coarser signal that still filters out daily noise.

        Always returns the resampled list, even if shorter than bb_length —
        the caller (_multi_timeframe_buy_condition) does the sufficiency check
        itself and needs the real count for its diagnostic log message. Do not
        collapse a short result to None here: that would throw away the actual
        bar count and force the caller to log a hardcoded 0 instead of the
        true (if insufficient) length.
        """
        if not prices:
            return []
        # Take every 4th close starting from index 3 (first full 4h candle)
        return prices[3::4]

    def _resample(self, prices: list[float], timeframe: str) -> list[float]:
        """Return resampled price series for the requested timeframe.

        Supported:
            "daily" — return prices unchanged.
            "4h"    — delegate to _resample_to_4h().

        Unknown timeframes fall back to daily and log a warning (graceful
        degradation — we never raise from signal generation). Always returns
        a list (possibly shorter than bb_length, possibly empty) — never
        None; the caller checks sufficiency itself.
        """
        if timeframe == "daily":
            return list(prices)
        if timeframe == "4h":
            return self._resample_to_4h(prices)
        logger.warning(
            "MeanReversionStrategy: unknown timeframe '%s', falling back to daily",
            timeframe,
        )
        return list(prices)

    # ------------------------------------------------------------------
    # Indicator helpers
    # ------------------------------------------------------------------

    def _compute_rsi(self, prices: list[float], period: int = 14) -> float:
        """Compute RSI manually using pure Python/pandas."""
        if len(prices) < period + 1:
            return 50.0  # Neutral
        # A period-window rolling mean's last value only ever depends on the
        # trailing period+1 prices — trimming before building the Series
        # makes this call O(period) instead of O(len(prices)). Backtester.run()
        # passes an ever-growing full-history slice every bar, so without this
        # the per-bar cost grows with bar index (O(n^2) total over a backtest).
        # Same math either way: rolling(window=period).mean().iloc[-1] cannot
        # see anything before the trailing window regardless of input length.
        series = pd.Series(prices[-(period + 1):])
        deltas = series.diff()
        gains = deltas.clip(lower=0)
        losses = (-deltas).clip(lower=0)
        avg_gain = gains.rolling(window=period).mean().iloc[-1]
        avg_loss = losses.rolling(window=period).mean().iloc[-1]
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def _compute_macd(self, prices: list[float], fast: int = 12, slow: int = 26, signal: int = 9):
        """Compute MACD (macd_line, signal_line, histogram).

        Unlike the fixed-window RSI/BBands above, EWM (exponentially weighted
        mean) is recursive over ALL prior history, so trimming the input here
        is an approximation, not an exact match — but the weight of anything
        older than a few multiples of `slow` decays geometrically to
        numerically negligible (residual weight after 500 steps at span=26 is
        ~1e-16, far below float64 precision for real price magnitudes). Without
        a cap this is the same "growing full-history slice every bar" problem
        as RSI/BBands, and dominates the per-bar cost once it does (it doesn't
        stop at a small fixed window like they do), producing the same O(n^2)
        blowup over a full backtest for any real (non-tiny) price history.
        """
        if len(prices) < slow + signal:
            return None, None, 0.0
        lookback = max(slow + signal, 500)
        series = pd.Series(prices[-lookback:])
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        macd_hist = macd_line.iloc[-1] - signal_line.iloc[-1]
        return float(macd_line.iloc[-1]), float(signal_line.iloc[-1]), float(macd_hist)

    def _compute_bbands(self, prices: list[float], length: int = 20, std: float = 2.0):
        """Compute Bollinger Bands (lower, middle, upper)."""
        if len(prices) < length:
            return None, None, None
        # Same reasoning as _compute_rsi above: only the trailing `length`
        # prices can affect a length-window rolling mean/std's last value.
        series = pd.Series(prices[-length:])
        sma = series.rolling(window=length).mean()
        rolling_std = series.rolling(window=length).std()
        bb_lower = sma - (std * rolling_std)
        bb_mid = sma
        bb_upper = sma + (std * rolling_std)
        return float(bb_lower.iloc[-1]), float(bb_mid.iloc[-1]), float(bb_upper.iloc[-1])

    def _compute_keltner(
        self, prices: list[float], ema_period: int = 20, atr_period: int = 10, mult: float = 2.0
    ):
        """Compute Keltner Channel (lower, middle, upper).

        Middle = EMA(close, ema_period). Bands = middle +/- mult * ATR(atr_period).
        ATR here is the same close-to-close proxy used by momentum.py's _atr and
        backtest.py's Backtester._compute_atr — true High/Low-based True Range
        would need OHLC fields the backtest pipeline doesn't currently carry
        through (_convert_yfinance_to_backtest_format keeps Close/Volume only).
        Not worth plumbing that for v1 when this proxy already matches what the
        rest of the codebase uses; see the mean-reversion Keltner design note.
        """
        needed = max(ema_period, atr_period + 1)
        if len(prices) < needed:
            return None, None, None
        # EMA is recursive (same reasoning as _compute_macd above) — cap the
        # lookback rather than trim exactly. ATR is a fixed rolling window —
        # trim exactly, same as _compute_bbands.
        ema_lookback = max(ema_period, 500)
        ema_series = pd.Series(prices[-ema_lookback:])
        middle = float(ema_series.ewm(span=ema_period, adjust=False).mean().iloc[-1])

        atr_series = pd.Series(prices[-(atr_period + 1):])
        tr = atr_series.diff().abs()
        atr = float(tr.rolling(window=atr_period).mean().iloc[-1])

        return middle - mult * atr, middle, middle + mult * atr

    def _compute_bands(self, prices: list[float]):
        """Dispatch to the configured band type (bollinger or keltner).

        Both return the same (lower, middle, upper) shape, so callers don't
        need to know which band is active — this is the single seam that
        makes band_type a config knob instead of a second strategy family.
        """
        if self.band_type == "keltner":
            return self._compute_keltner(
                prices, self.keltner_ema_period, self.keltner_atr_period, self.keltner_mult
            )
        return self._compute_bbands(prices, self.bb_length, self.bb_std)

    # ------------------------------------------------------------------
    # Indexed (cached) indicator readers
    #
    # Each reader returns exactly what the matching _compute_* method returns
    # for the window prices[:idx+1], but from an array built once per series.
    # Every array is causal (value[i] uses bars 0..i only), so no read can see
    # a later bar. Differences from the per-call path are float round-off only:
    # the EWM-based MACD/Keltner middle start at bar 0 instead of the 500-bar
    # trim (residual weight ~1e-17), and window means/stds are computed fresh
    # per window rather than by pandas' running update.
    # ------------------------------------------------------------------

    def _rsi_idx(self, full: list[float], idx: int, period: int) -> float:
        if idx + 1 < period + 1:
            return 50.0  # Neutral (same guard as _compute_rsi)

        def build():
            arr = self._cache.array(full)
            deltas = np.diff(arr, prepend=np.nan)
            gains = np.maximum(deltas, 0.0)
            losses = np.maximum(-deltas, 0.0)
            avg_gain = rolling_mean_fresh(gains, period)
            avg_loss = rolling_mean_fresh(losses, period)
            with np.errstate(divide="ignore", invalid="ignore"):
                rs = avg_gain / avg_loss
                return np.where(avg_loss == 0, 100.0, 100.0 - (100.0 / (1.0 + rs)))

        return float(self._cache.get(full, ("rsi", period), build)[idx])

    def _macd_idx(self, full: list[float], idx: int, fast: int, slow: int, signal: int):
        if idx + 1 < slow + signal:
            return None, None, 0.0

        def build():
            arr = self._cache.array(full)
            macd_line = ewm_mean_array(arr, fast) - ewm_mean_array(arr, slow)
            signal_line = ewm_mean_array(macd_line, signal)
            return macd_line, signal_line, macd_line - signal_line

        macd_line, signal_line, hist = self._cache.get(full, ("macd", fast, slow, signal), build)
        return float(macd_line[idx]), float(signal_line[idx]), float(hist[idx])

    def _bbands_idx(self, full: list[float], idx: int, length: int, std: float):
        if idx + 1 < length:
            return None, None, None

        def build():
            arr = self._cache.array(full)
            sma = rolling_mean_fresh(arr, length)
            rolling_std = rolling_std_fresh(arr, length, ddof=1)
            return sma - (std * rolling_std), sma, sma + (std * rolling_std)

        lower, mid, upper = self._cache.get(full, ("bb", length, std), build)
        return float(lower[idx]), float(mid[idx]), float(upper[idx])

    def _keltner_idx(self, full: list[float], idx: int, ema_period: int, atr_period: int, mult: float):
        if idx + 1 < max(ema_period, atr_period + 1):
            return None, None, None

        def build():
            arr = self._cache.array(full)
            middle = ewm_mean_array(arr, ema_period)
            tr = np.abs(np.diff(arr, prepend=np.nan))
            atr = rolling_mean_fresh(tr, atr_period)
            return middle - mult * atr, middle, middle + mult * atr

        lower, mid, upper = self._cache.get(
            full, ("keltner", ema_period, atr_period, mult), build
        )
        return float(lower[idx]), float(mid[idx]), float(upper[idx])

    def _bands_idx(self, full: list[float], idx: int):
        if self.band_type == "keltner":
            return self._keltner_idx(
                full, idx, self.keltner_ema_period, self.keltner_atr_period, self.keltner_mult
            )
        return self._bbands_idx(full, idx, self.bb_length, self.bb_std)

    def _oversold_idx(self, full: list[float], idx: int) -> bool:
        """Indexed twin of _oversold_signal for the series prefix full[:idx+1]."""
        rsi = self._rsi_idx(full, idx, self.rsi_period)
        bb_lower, _bb_mid, _bb_upper = self._bands_idx(full, idx)
        if bb_lower is None:
            return False
        near_lower_band = full[idx] <= bb_lower * 1.02
        return rsi < self.rsi_oversold and near_lower_band

    def _oversold_signal(self, prices: list[float]) -> bool:
        """Return True when RSI is oversold AND price is near the lower band
        (Bollinger or Keltner, per self.band_type).

        This is the core mean-reversion buy condition factored out so it can be
        evaluated identically for each timeframe in multi-timeframe mode.
        """
        rsi = self._compute_rsi(prices, self.rsi_period)
        bb_lower, _bb_mid, _bb_upper = self._compute_bands(prices)
        if bb_lower is None:
            return False
        current_price = prices[-1]
        near_lower_band = current_price <= bb_lower * 1.02
        return rsi < self.rsi_oversold and near_lower_band

    def _multi_timeframe_buy_condition(self, prices: list[float]) -> bool:
        """Check buy condition across all configured timeframes.

        All timeframes must independently agree (RSI oversold + near lower BB)
        for the method to return True.  If a timeframe's data cannot be derived
        (too few bars after resampling), that timeframe is skipped with a warning
        and the remaining timeframes still participate in the vote.

        Returns True only when at least one timeframe produced usable data AND
        all usable timeframes agree on the oversold signal.
        """
        active_timeframes = self.timeframes if self.timeframes else ["daily"]
        votes: list[bool] = []

        ctx = indexed_position(prices)
        if ctx is not None:
            return self._multi_timeframe_buy_condition_idx(ctx[0], ctx[1], active_timeframes)

        for tf in active_timeframes:
            tf_prices = self._resample(prices, tf)
            if len(tf_prices) < self.bb_length:
                logger.debug(
                    "MeanReversionStrategy: insufficient data for timeframe '%s' "
                    "(have %d bars, need %d) — skipping this timeframe",
                    tf,
                    len(tf_prices),
                    self.bb_length,
                )
                continue
            votes.append(self._oversold_signal(tf_prices))

        # Require at least one usable timeframe; all must agree
        return bool(votes) and all(votes)

    def _multi_timeframe_buy_condition_idx(
        self, full: list[float], idx: int, active_timeframes: list[str]
    ) -> bool:
        """Indexed twin of the voting loop above, for the prefix full[:idx+1].

        The 4h series of a prefix is the prefix of the full 4h series
        (full[3::4]) with (idx + 1) // 4 bars, so its indicators are read from
        arrays built once over the full 4h series.
        """
        votes: list[bool] = []
        for tf in active_timeframes:
            if tf == "4h":
                tf_full = self._cache.get(full, "series_4h", lambda: full[3::4])
                tf_len = (idx + 1) // 4
            else:
                if tf != "daily":
                    logger.warning(
                        "MeanReversionStrategy: unknown timeframe '%s', falling back to daily",
                        tf,
                    )
                tf_full = full
                tf_len = idx + 1
            if tf_len < self.bb_length:
                logger.debug(
                    "MeanReversionStrategy: insufficient data for timeframe '%s' "
                    "(have %d bars, need %d) — skipping this timeframe",
                    tf,
                    tf_len,
                    self.bb_length,
                )
                continue
            votes.append(self._oversold_idx(tf_full, tf_len - 1))
        return bool(votes) and all(votes)

    def generate_signals(self, market_data: dict) -> list[TradeSignal]:
        signals = []
        for symbol, data in market_data.items():
            prices = data.get("prices")
            if prices is None or len(prices) < 50:
                continue

            current_price = prices[-1]
            bar_time = data.get("bar_time", datetime.now())
            position = self.get_position(symbol)
            # (full_series, bar_index) when Backtester handed us a PrefixView;
            # None on the live/growing-window path, which computes from `prices`.
            ctx = indexed_position(prices)

            # Compute daily-level MACD (used for trend confirmation on all paths)
            if ctx is not None:
                macd_line, macd_signal, macd_hist = self._macd_idx(
                    ctx[0], ctx[1], self.macd_fast, self.macd_slow, self.macd_signal
                )
            else:
                macd_line, macd_signal, macd_hist = self._compute_macd(
                    prices, self.macd_fast, self.macd_slow, self.macd_signal
                )

            if macd_hist == 0.0:
                continue

            # ------------------------------------------------------------------
            # Determine buy condition
            # ------------------------------------------------------------------
            if self.multi_timeframe:
                # All configured timeframes must agree on RSI+BB oversold signal
                oversold_ok = self._multi_timeframe_buy_condition(prices)
            else:
                # Single-timeframe path (original behaviour)
                if ctx is not None:
                    rsi = self._rsi_idx(ctx[0], ctx[1], self.rsi_period)
                    bb_lower, _bb_mid, _bb_upper = self._bands_idx(ctx[0], ctx[1])
                else:
                    rsi = self._compute_rsi(prices, self.rsi_period)
                    bb_lower, _bb_mid, _bb_upper = self._compute_bands(prices)
                if bb_lower is None:
                    continue
                near_lower_band = current_price <= bb_lower * 1.02
                oversold_ok = rsi < self.rsi_oversold and near_lower_band
                # rsi/bb_lower above already ARE the daily-level indicators —
                # reuse them for the log line below instead of recomputing
                # identically from scratch (was 2x the indicator calls, same
                # inputs, every single bar).
                rsi_log = rsi
                bb_lower_log = bb_lower

            if self.multi_timeframe:
                # Daily-level indicators for logging only — genuinely distinct
                # from the multi-timeframe decision above, which uses resampled
                # series (not raw daily `prices`), so this pair isn't redundant.
                if ctx is not None:
                    bb_lower_log, _m, _u = self._bands_idx(ctx[0], ctx[1])
                    rsi_log = self._rsi_idx(ctx[0], ctx[1], self.rsi_period)
                else:
                    bb_lower_log, _m, _u = self._compute_bands(prices)
                    rsi_log = self._compute_rsi(prices, self.rsi_period)
            bb_lower_str = f"{bb_lower_log:.2f}" if bb_lower_log is not None else "n/a"
            band_label = "Keltner lower" if self.band_type == "keltner" else "BB lower"

            # Volume confirmation filter (optional, controlled by volume_confirmation flag)
            volume_ok = True
            if self.volume_confirmation:
                volumes = data.get("volumes")
                if volumes and len(volumes) >= self.volume_window + 1:
                    # Only the trailing window matters; slicing first keeps this
                    # O(volume_window) per bar instead of O(history).
                    vol_series = pd.Series(volumes[-(self.volume_window + 1):-1])
                    avg_volume = vol_series.mean()
                    current_volume = volumes[-1]
                    volume_ok = (avg_volume > 0) and (current_volume >= self.min_volume_ratio * avg_volume)
                else:
                    # Insufficient volume history — skip buy signal when confirmation is required
                    volume_ok = False

            # Buy when oversold + near lower BB (trend_bullish now optional to avoid zero signals)
            if oversold_ok and volume_ok and position == 0:
                tf_note = (
                    f", MTF={'+'.join(self.timeframes)}" if self.multi_timeframe else ""
                )
                # First entry (TR-MEANREV-SCALE-1): reset any stale scaling
                # state left over from a prior fully-closed cycle on this
                # symbol before opening the new position.
                self._scale_count[symbol] = 0
                self._cost_basis.pop(symbol, None)
                self._peak_since_entry[symbol] = current_price
                signals.append(TradeSignal(
                    symbol=symbol,
                    action="buy",
                    quantity=0.0,
                    price=current_price,
                    reason=(
                        f"Oversold (RSI={rsi_log:.1f}, {band_label}={bb_lower_str}, "
                        f"MACD hist={macd_hist:.4f}{tf_note})"
                    ),
                    timestamp=bar_time,
                ))
            elif position > 0:
                entry_price = data.get("entry_price", current_price)
                # Track peak for trailing stop
                peak = self._position_peaks.get(symbol, entry_price)
                if current_price > peak:
                    self._position_peaks[symbol] = current_price

                # Scaling bookkeeping (TR-MEANREV-SCALE-1). cost_basis is kept
                # in sync with the Backtester's own volume-weighted average
                # entry price (see __init__ note) rather than recomputed here.
                self._cost_basis[symbol] = entry_price
                cost_basis = entry_price
                scale_count = self._scale_count.get(symbol, 0)
                peak_since_entry = self._peak_since_entry.get(symbol, entry_price)
                if current_price > peak_since_entry:
                    self._peak_since_entry[symbol] = current_price
                    peak_since_entry = current_price

                # New full-exit trigger for the scaling feature: RSI overbought
                # or price above the upper band. Evaluated alongside (not
                # instead of) the existing take-profit/stop-loss checks below
                # so first-entry-only positions (scale_count == 0) keep their
                # exact prior behavior when this condition never fires first.
                if ctx is not None:
                    rsi_now = self._rsi_idx(ctx[0], ctx[1], self.rsi_period)
                    _bb_lower_now, _bb_mid_now, bb_upper_now = self._bands_idx(ctx[0], ctx[1])
                else:
                    rsi_now = self._compute_rsi(prices, self.rsi_period)
                    _bb_lower_now, _bb_mid_now, bb_upper_now = self._compute_bands(prices)
                scaling_full_exit = rsi_now > self.rsi_overbought or (
                    bb_upper_now is not None and current_price > bb_upper_now
                )

                if current_price >= entry_price * (1 + self.take_profit_percent/100):
                    signals.append(TradeSignal(
                        symbol=symbol,
                        action="sell",
                        quantity=position,
                        price=current_price,
                        reason="Take profit reached",
                        timestamp=bar_time,
                    ))
                    self._reset_scaling_state(symbol)
                elif current_price <= (stop := self._stop_price(prices, entry_price))[0]:
                    signals.append(TradeSignal(
                        symbol=symbol,
                        action="sell",
                        quantity=position,
                        price=current_price,
                        reason=(
                            "Stop loss triggered"
                            if stop[1] is None
                            else f"Stop loss triggered ({stop[1]})"
                        ),
                        timestamp=bar_time,
                    ))
                    self._reset_scaling_state(symbol)
                elif scaling_full_exit:
                    signals.append(TradeSignal(
                        symbol=symbol,
                        action="sell",
                        quantity=position,
                        price=current_price,
                        reason=(
                            f"Scaling full exit (RSI={rsi_now:.1f} overbought"
                            if rsi_now > self.rsi_overbought
                            else "Scaling full exit (price above upper band)"
                        ),
                        timestamp=bar_time,
                    ))
                    self._reset_scaling_state(symbol)
                elif current_price > cost_basis * (1 + self.scale_out_pct / 100):
                    # Scale-out: partial profit-take, position stays open.
                    sell_qty = position * self.scale_out_fraction
                    if sell_qty > 0:
                        signals.append(TradeSignal(
                            symbol=symbol,
                            action="sell",
                            quantity=sell_qty,
                            price=current_price,
                            reason=(
                                f"Scale-out ({self.scale_out_fraction:.0%} of position, "
                                f"price {current_price:.2f} > cost basis {cost_basis:.2f} "
                                f"+{self.scale_out_pct:.1f}%)"
                            ),
                            timestamp=bar_time,
                        ))
                else:
                    # Scale-in is decided first because it must not be shadowed
                    # by the trailing trim. trail_trigger below is
                    # peak - pct*(peak - entry), which is >= entry for any
                    # pct < 100, so a price under cost basis is always under
                    # the trigger. Before this ordering, any dip below cost
                    # basis fired a trim and the scale-in branch (gated on
                    # "no trailing stop fired") was unreachable with the
                    # default trailing_stop_pct. The scale-in condition sits
                    # strictly below cost basis and above the stop-loss exit
                    # handled earlier in this chain.
                    #
                    # Ladder (T-TRADER-SCALEIN-LADDER-1): the depth is
                    # scale_in_pct in "fixed" mode (the original rule) and the
                    # next percentile depth in "percentile" mode. The slot cap
                    # counts like an exhausted max_scales: once the next step
                    # would exceed max_position_slots, no scale-in is due.
                    scale_in_depth = self.scale_in_pct
                    scale_in_due = False
                    if scale_count < self.max_scales and self._within_slot_cap(scale_count):
                        if self.scale_in_mode == "percentile" and current_price < cost_basis:
                            # prices[:-1] excludes the current bar: depths use
                            # only bars before the decision bar (no lookahead).
                            depths = percentile_drawdown_depths(prices[:-1])
                            if depths is not None:
                                scale_in_depth = depths[min(scale_count, len(depths) - 1)]
                        scale_in_due = current_price < cost_basis * (1 - scale_in_depth / 100)

                    # Trailing stop: trim when price retraces from peak. Uses
                    # a plain `if`, not `elif self.trailing_stop_pct > 0`, so
                    # a bar where trailing_stop_pct > 0 but the trim doesn't
                    # actually trigger still falls through to scale-in below
                    # instead of silently consuming the turn with no signal
                    # (that was the pre-scaling behavior too — trailing_stop_pct
                    # defaults on, so an `elif` here would have permanently
                    # shadowed scale-in).
                    #
                    # The trail protects gains, so it only arms once the
                    # position has traded above its entry price (peak >
                    # entry_price). A position that has never been in profit
                    # has nothing to protect, and trimming it on any dip
                    # below entry would keep it from ever reaching the
                    # scale-in depth.
                    trailing_stop_fired = False
                    if self.trailing_stop_pct > 0 and not scale_in_due:
                        peak = self._position_peaks.get(symbol, entry_price)
                        if current_price > peak:
                            self._position_peaks[symbol] = current_price
                            peak = current_price
                        trail_trigger = peak - (self.trailing_stop_pct / 100) * (
                            peak - entry_price
                        )
                        if peak > entry_price and current_price < trail_trigger:
                            trailing_stop_fired = True
                            trim_qty = int(position * self.trim_fraction)
                            if trim_qty <= 0:
                                trim_qty = position
                            remaining = position - trim_qty
                            if remaining > 0 and remaining * current_price < self.min_position_value:
                                trim_qty = position  # dust floor: convert to full close
                            signals.append(TradeSignal(
                                symbol=symbol,
                                action="sell",
                                quantity=trim_qty,
                                price=current_price,
                                reason="Trailing stop trim",
                                timestamp=bar_time,
                            ))
                            if trim_qty >= position:
                                self._position_peaks.pop(symbol, None)

                    # Scale-in: add to the position on a deeper dip, up to
                    # max_scales. Only considered when nothing else fired
                    # this bar (take-profit/stop-loss/scaling-full-exit/
                    # scale-out are all in the if/elif chain above; the
                    # trailing stop is skipped on bars where scale-in is due).
                    #
                    # quantity is a fraction in (0, 1], not a share count.
                    # Backtester.run() resizes any buy with 0 < quantity <= 1
                    # as that fraction of the per-signal dollar allocation, so
                    # scale_in_fraction=0.3 buys 30% of the base allocation.
                    if scale_in_due and not trailing_stop_fired:
                        signals.append(TradeSignal(
                            symbol=symbol,
                            action="buy",
                            quantity=self.scale_in_fraction,
                            price=current_price,
                            reason=(
                                f"Scale-in #{scale_count + 1}/{self.max_scales} "
                                f"(price {current_price:.2f} < cost basis {cost_basis:.2f} "
                                f"-{scale_in_depth:.1f}%)"
                            ),
                            timestamp=bar_time,
                        ))
                        self._scale_count[symbol] = scale_count + 1

        return signals

    def _stop_price(self, prices, entry_price: float) -> tuple[float, str | None]:
        """Stop level for the bar being decided, plus a note when not entry-based.

        "entry" mode returns the original rule unchanged: stop_loss_percent
        below the average entry price, with no note. "trough" mode returns the
        anchored stop when a recovered trough anchors (see
        recovered_trough_anchor), else the entry-based stop, and never a level
        below the max_loss_pct floor.
        """
        entry_stop = entry_price * (1 - self.stop_loss_percent/100)
        if self.stop_mode != "trough":
            return entry_stop, None
        floor = entry_price * (1 - self.max_loss_pct / 100)
        anchor = recovered_trough_anchor(
            prices,
            mode=self.trough_anchor,
            recovery_pct=self.trough_recovery_pct,
            recovery_bars=self.trough_recovery_bars,
        )
        if anchor is None:
            return max(entry_stop, floor), "no trough anchor, entry-based"
        anchored = anchor * (1 - self.trough_stop_buffer_pct / 100)
        stop = max(anchored, floor)
        note = f"trough anchor {anchor:.2f}, stop {stop:.2f}"
        if floor > anchored:
            note += ", floored at max_loss"
        logger.debug("trough stop: %s (entry %.2f)", note, entry_price)
        return stop, note

    def _within_slot_cap(self, scale_count: int) -> bool:
        """True when one more scale-in keeps the position at or under the cap.

        Committed exposure is 1 base slot plus scale_in_fraction per scale-in
        already taken. Counting buys (not live shares) keeps the cap
        deterministic and independent of partial exits.
        """
        return 1.0 + (scale_count + 1) * self.scale_in_fraction <= self.max_position_slots + 1e-9

    def _reset_scaling_state(self, symbol: str) -> None:
        """Clear all scaling bookkeeping for a symbol after a full exit."""
        self._cost_basis.pop(symbol, None)
        self._scale_count.pop(symbol, None)
        self._peak_since_entry.pop(symbol, None)
        self._position_peaks.pop(symbol, None)
