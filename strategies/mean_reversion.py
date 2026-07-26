from .base import BaseStrategy, TradeSignal
from datetime import datetime
from typing import List, Dict
import logging
import pandas as pd

logger = logging.getLogger("waldotrader.mean_reversion")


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

    def __init__(self, config: Dict):
        super().__init__("MeanReversion", config)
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
        self.timeframes: List[str] = config.get("timeframes", ["daily"])
        # Band type (T-TRADER-KELTNER-1): "bollinger" (default, unchanged behavior)
        # or "keltner" — a config-driven alternate band, not a separate strategy
        # family (see _compute_keltner below). Keep Keltner-specific keys out of
        # Bollinger variant JSONs and vice versa — _mutate_variant() mutates every
        # numeric in `changes`, so a variant carrying both wastes search dimensions.
        self.band_type: str = config.get("band_type", "bollinger")
        self.keltner_ema_period = config.get("keltner_ema_period", 20)
        self.keltner_atr_period = config.get("keltner_atr_period", 10)
        self.keltner_mult = config.get("keltner_mult", 2.0)

    # ------------------------------------------------------------------
    # Resampling helpers
    # ------------------------------------------------------------------

    def _resample_to_4h(self, prices: List[float]) -> List[float]:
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

    def _resample(self, prices: List[float], timeframe: str) -> List[float]:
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

    def _compute_rsi(self, prices: List[float], period: int = 14) -> float:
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

    def _compute_macd(self, prices: List[float], fast: int = 12, slow: int = 26, signal: int = 9):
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

    def _compute_bbands(self, prices: List[float], length: int = 20, std: float = 2.0):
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
        self, prices: List[float], ema_period: int = 20, atr_period: int = 10, mult: float = 2.0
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

    def _compute_bands(self, prices: List[float]):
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

    def _oversold_signal(self, prices: List[float]) -> bool:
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

    def _multi_timeframe_buy_condition(self, prices: List[float]) -> bool:
        """Check buy condition across all configured timeframes.

        All timeframes must independently agree (RSI oversold + near lower BB)
        for the method to return True.  If a timeframe's data cannot be derived
        (too few bars after resampling), that timeframe is skipped with a warning
        and the remaining timeframes still participate in the vote.

        Returns True only when at least one timeframe produced usable data AND
        all usable timeframes agree on the oversold signal.
        """
        active_timeframes = self.timeframes if self.timeframes else ["daily"]
        votes: List[bool] = []

        for tf in active_timeframes:
            tf_prices = self._resample(prices, tf)
            if len(tf_prices) < self.bb_length:
                logger.warning(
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

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        signals = []
        for symbol, data in market_data.items():
            prices = data.get("prices")
            if prices is None or len(prices) < 50:
                continue

            current_price = prices[-1]
            bar_time = data.get("bar_time", datetime.now())
            position = self.get_position(symbol)

            # Compute daily-level MACD (used for trend confirmation on all paths)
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
                bb_lower_log, _m, _u = self._compute_bands(prices)
                rsi_log = self._compute_rsi(prices, self.rsi_period)
            bb_lower_str = f"{bb_lower_log:.2f}" if bb_lower_log is not None else "n/a"
            band_label = "Keltner lower" if self.band_type == "keltner" else "BB lower"

            # Volume confirmation filter (optional, controlled by volume_confirmation flag)
            volume_ok = True
            if self.volume_confirmation:
                volumes = data.get("volumes")
                if volumes and len(volumes) >= self.volume_window + 1:
                    vol_series = pd.Series(volumes)
                    avg_volume = vol_series.iloc[-(self.volume_window + 1):-1].mean()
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
                if current_price >= entry_price * (1 + self.take_profit_percent/100):
                    signals.append(TradeSignal(
                        symbol=symbol,
                        action="sell",
                        quantity=position,
                        price=current_price,
                        reason="Take profit reached",
                        timestamp=bar_time,
                    ))
                elif current_price <= entry_price * (1 - self.stop_loss_percent/100):
                    signals.append(TradeSignal(
                        symbol=symbol,
                        action="sell",
                        quantity=position,
                        price=current_price,
                        reason="Stop loss triggered",
                        timestamp=bar_time,
                    ))

        return signals
