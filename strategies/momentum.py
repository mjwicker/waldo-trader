from .base import (
    BaseStrategy,
    SeriesCache,
    TradeSignal,
    ewm_mean_array,
    indexed_position,
    rolling_mean_fresh,
)
from datetime import datetime
from typing import List, Dict
import logging
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from trading_calendar import trading_days_since

logger = logging.getLogger(__name__)


class MomentumStrategy(BaseStrategy):
    """
    Growth segment strategy.
    Uses MA crossover + momentum filter with real EMA/SMA from pandas-ta.
    Volume confirmation and ATR for volatility-adjusted sizing.
    Includes cooldown period after exits to prevent whipsaw re-entries.

    Exit hierarchy (evaluated in order; first trigger wins):
      1. Hard stop-loss  — current_price < entry × (1 - stop_loss_percent / 100).
                            Always a full close, regardless of trim_fraction. Checked
                            BEFORE trailing stop (reordered 2026-07-17) — see note 2.
      2. Trailing stop   — current_price < peak - trailing_stop_pct/100 * (peak - entry)
                            (gain-retracement geometry — RFC resolved 2026-07-17).
                            **Partial trim** (trim_fraction of held position); remaining
                            shares re-arm with a fresh peak (= current_price) rather than
                            fully closing. Does not start the re-entry cooldown — the
                            position is still open, this isn't an exit.
                            Must be checked AFTER hard stop: under gain-retracement,
                            the trailing trigger is mathematically always >= entry_price
                            (a weighted average between peak and entry that never crosses
                            entry for trail_pct in (0, 100]), while hard_stop is always
                            < entry_price. Checking trailing stop first would make hard
                            stop permanently unreachable.
      3. MA crossover    — fast MA crosses below slow MA. Always a full close.
    """

    # Backtester.run() may hand this strategy PrefixView series (bar index plus
    # a reference to the full series); MAs and cross-sectional scores are then
    # computed once per symbol per parameter set and read at the current bar.
    # Plain lists (live path, tests) fall back to the original per-call math.
    supports_indexed_series = True

    def __init__(self, config: Dict):
        super().__init__("Momentum", config)
        self._cache = SeriesCache()
        self.fast_ma = config.get("fast_ma", 50)
        self.slow_ma = config.get("slow_ma", 200)
        self.momentum_period = config.get("momentum_period", 20)
        self.min_momentum_period = config.get("min_momentum_period", self.momentum_period)  # NEW: fall back to momentum_period
        self.min_momentum = config.get("min_momentum", 1.05)
        self.volume_sma_period = config.get("volume_sma_period", 20)
        self.atr_period = config.get("atr_period", 14)
        self.exit_cooldown_days = config.get("exit_cooldown_days", 5)
        self.trailing_stop_pct = config.get("trailing_stop_pct", 5.0)
        self.stop_loss_percent = config.get("stop_loss_percent", 8.0)
        # Fraction of the held position trimmed on each trailing-stop trigger
        # (RFC resolved 2026-07-17 — partial trim, not full close). Remaining
        # shares stay open and re-arm with a fresh peak.
        self.trim_fraction = config.get("trim_fraction", 0.4)
        # Dollar floor on the remainder AFTER a trim. Below this, a partial
        # trim is converted to a full close instead. Without this, repeated
        # trims of trim_fraction geometrically decay a position toward zero
        # without ever reaching it — get_position() stays > 0 for the life of
        # the backtest, permanently blocking re-entry (the `elif` entry branch
        # below only fires when position == 0) and generating trades on
        # economically meaningless dust (observed: down to 1e-9-share fills
        # in production backtests — found 2026-07-24, T-TRIM-FLOOR-1).
        self.min_position_value = config.get("min_position_value", 5.0)
        self.last_exit_time: Dict[str, datetime] = {}
        self.peak_prices: Dict[str, float] = {}
        self.entry_prices: Dict[str, float] = {}
        # Cross-sectional momentum (T-TRADER-XSMOM-1, long-only v1): instead of
        # asking "is this one stock trending" (the naked per-symbol check below,
        # which an external mass-backtest study found scores near-zero on its
        # own), rank the whole basket against each other and only allow NEW
        # entries into the top self.xs_top_n by score. Gates entries only —
        # never exits (see the entry branch in generate_signals) — so a held
        # position that later drops out of the top-N can still exit normally.
        # Default False preserves today's naked single-asset behavior exactly.
        self.cross_sectional: bool = config.get("cross_sectional", False)
        self.xs_lookback: int = config.get("xs_lookback", 20)
        self.xs_top_n: int = config.get("xs_top_n", 5)

    def _ema(self, values: List[float], length: int) -> float:
        """Compute EMA manually.

        EWM is recursive over ALL prior history (same as mean_reversion.py's
        _compute_macd), so trimming here is an approximation, not an exact
        match — but weight beyond a few multiples of `length` decays to
        numerically negligible. Without a cap, this recomputes from scratch
        over the caller's full growing history every bar (Backtester.run()
        passes an ever-larger slice each bar), which is the same O(n^2)
        blowup over a full backtest fixed in strategies/mean_reversion.py.
        """
        if len(values) < length:
            return values[-1] if values else 0.0
        lookback = max(length, 500)
        series = pd.Series(values[-lookback:])
        ema = series.ewm(span=length, adjust=False).mean().iloc[-1]
        return float(ema)

    def _sma(self, values: List[float], length: int) -> float:
        """Compute SMA manually.

        A length-window rolling mean's last value only depends on the
        trailing `length` values — trimming first is exact, not an
        approximation (same reasoning as mean_reversion.py's _compute_bbands).
        """
        if len(values) < length:
            return sum(values) / len(values)
        return float(pd.Series(values[-length:]).rolling(window=length).mean().iloc[-1])

    # ------------------------------------------------------------------
    # Indexed (cached) readers. Each returns what the matching per-call method
    # returns for the window values[:idx+1], from an array built once per
    # series. All arrays are causal: value[i] depends on bars 0..i only.
    # ------------------------------------------------------------------

    def _ema_at(self, values, length: int) -> float:
        """_ema for a PrefixView (cached) or a plain list (per-call)."""
        ctx = indexed_position(values)
        if ctx is None:
            return self._ema(values, length)
        full, idx = ctx
        if idx + 1 < length:
            return full[idx]
        ema = self._cache.get(
            full, ("ema", length), lambda: ewm_mean_array(self._cache.array(full), length)
        )
        return float(ema[idx])

    def _sma_at(self, values, length: int) -> float:
        """_sma for a PrefixView (cached) or a plain list (per-call)."""
        ctx = indexed_position(values)
        if ctx is None:
            return self._sma(values, length)
        full, idx = ctx
        if idx + 1 < length:
            head = full[: idx + 1]
            return sum(head) / len(head)
        sma = self._cache.get(
            full, ("sma", length), lambda: rolling_mean_fresh(self._cache.array(full), length)
        )
        return float(sma[idx])

    def _xs_price_part(self, full: List[float]):
        """Per-bar (valid, base) arrays for the price side of the XS score.

        valid[i]: at least 21 bars and >= _XS_MIN_UPDAYS up-closes among the
        last 5 daily changes. base[i]: ret_20d * W20 + ret_5d * W5, built in
        the same operation order as _cross_sectional_score so results match
        bit for bit.
        """
        arr = self._cache.array(full)
        n = arr.shape[0]
        valid = np.zeros(n, dtype=bool)
        base = np.full(n, np.nan)
        if n >= 21:
            with np.errstate(divide="ignore", invalid="ignore"):
                ret_20d = (arr[20:] / arr[:-20]) - 1.0
                ret_5d = (arr[20:] / arr[15:-5]) - 1.0
            up = np.zeros(n, dtype=np.int64)
            up[1:] = arr[1:] > arr[:-1]
            csum = np.cumsum(up)
            # up-days among changes i-4..i
            up5 = csum[20:] - csum[15:-5]
            valid[20:] = up5 >= self._XS_MIN_UPDAYS
            base[20:] = (ret_20d * self._XS_W_20D) + (ret_5d * self._XS_W_5D)
        return valid, base

    def _xs_volume_part(self, full: List[float]) -> np.ndarray:
        """Per-bar vol_ratio array (0.0 where history is short or the 20-bar
        average is not positive), summing the 20 prior volumes left to right
        like the per-call path's builtin sum()."""
        vols = self._cache.array(full)
        n = vols.shape[0]
        ratio = np.zeros(n)
        if n >= 21:
            windows = sliding_window_view(vols, 20)[: n - 20]
            total = np.zeros(n - 20)
            for col in range(20):
                total = total + windows[:, col]
            avg = total / 20
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio[20:] = np.where(avg > 0, vols[20:] / avg, 0.0)
        return ratio

    def _cross_sectional_score_at(self, prices, volumes) -> float | None:
        """Cached twin of _cross_sectional_score; falls back to it for plain lists."""
        pctx = indexed_position(prices)
        vctx = indexed_position(volumes) if volumes else None
        if pctx is None or (volumes and vctx is None):
            return self._cross_sectional_score(prices, volumes)
        full, idx = pctx
        if idx + 1 < 21:
            return None
        valid, base = self._cache.get(full, "xs_price", lambda: self._xs_price_part(full))
        if not valid[idx]:
            return None
        vol_ratio = 0.0
        if vctx is not None and vctx[1] + 1 >= 21:
            vfull, vidx = vctx
            ratio = self._cache.get(vfull, "xs_vol", lambda: self._xs_volume_part(vfull))
            vol_ratio = float(ratio[vidx])
        return float(base[idx]) + (vol_ratio * self._XS_W_VOL)

    def _atr(self, prices: List[float], length: int) -> float:
        """Compute ATR (simplified: uses daily range % of close as proxy).

        Same fixed-window reasoning as _sma — only the trailing length+1
        prices can affect a length-window rolling mean of 1-bar diffs.
        """
        if len(prices) < length + 1:
            return prices[-1] * 0.02 if prices else 1.0
        series = pd.Series(prices[-(length + 1):])
        tr = series.diff().abs()  # Simplified True Range using 1-day price change
        atr = tr.rolling(window=length).mean().iloc[-1]
        return float(atr)

    def _emit_full_close(
        self,
        symbol: str,
        position: float,
        current_price: float,
        bar_time: datetime,
        reason: str,
    ) -> TradeSignal:
        """Full position close — hard stop or MA crossover.

        Clears peak/entry tracking and starts the re-entry cooldown, since the
        position is genuinely flat after this.
        """
        self.last_exit_time[symbol] = bar_time
        self.peak_prices.pop(symbol, None)
        self.entry_prices.pop(symbol, None)
        return TradeSignal(
            symbol=symbol,
            action="sell",
            quantity=position,
            price=current_price,
            reason=reason,
            timestamp=bar_time,
        )

    def _emit_trailing_stop_trim(
        self,
        symbol: str,
        position: float,
        current_price: float,
        bar_time: datetime,
        reason: str,
    ) -> TradeSignal:
        """Partial trim on a trailing-stop trigger.

        Sells trim_fraction of the held position. entry_prices is left
        untouched (the hard stop still protects the remaining shares against
        the original cost basis) and peak_prices is reset to current_price —
        a fresh peak for the remaining shares, so the next trim needs its own
        pullback rather than firing again immediately against the stale peak.
        No cooldown: the position stays open, this isn't a re-entry decision.
        """
        self.peak_prices[symbol] = current_price
        return TradeSignal(
            symbol=symbol,
            action="sell",
            quantity=position * self.trim_fraction,
            price=current_price,
            reason=reason,
            timestamp=bar_time,
        )

    # Cross-sectional scoring weights/gate — same formula and constants as
    # trend_finder.py's _compute_score (reused as a formula, not by import:
    # trend_finder works off a DataFrame from the live screener path; this
    # works off the List[float] prices/volumes shape Backtester.run() passes
    # per bar). Keeping both in sync manually if the formula ever changes.
    _XS_W_20D = 0.4
    _XS_W_5D = 0.4
    _XS_W_VOL = 0.2
    _XS_MIN_UPDAYS = 3  # of the last 5 daily closes, per trend_finder's consistency gate

    def _cross_sectional_score(self, prices: List[float], volumes: List[float] | None) -> float | None:
        """Score one symbol for cross-sectional ranking, or None if disqualified
        (insufficient history or fails the trend-consistency gate — a choppy
        name with a single outsized spike shouldn't out-rank a real trend)."""
        if len(prices) < 21:
            return None
        ret_20d = (prices[-1] / prices[-21]) - 1.0
        ret_5d = (prices[-1] / prices[-6]) - 1.0 if len(prices) >= 6 else 0.0

        last6 = prices[-6:]
        daily_up = sum(1 for i in range(1, len(last6)) if last6[i] > last6[i - 1])
        if daily_up < self._XS_MIN_UPDAYS:
            return None

        vol_ratio = 0.0
        if volumes and len(volumes) >= 21:
            avg_20d_vol = sum(volumes[-21:-1]) / 20
            if avg_20d_vol > 0:
                vol_ratio = volumes[-1] / avg_20d_vol

        return (ret_20d * self._XS_W_20D) + (ret_5d * self._XS_W_5D) + (vol_ratio * self._XS_W_VOL)

    def _compute_allowed_symbols(self, market_data: Dict) -> set:
        """Rank every symbol in this bar's market_data and return the top
        xs_top_n symbol names — the only ones eligible for a NEW entry this
        bar. Survivorship-bias caveat: the universe passed in already comes
        from the screener's own current "winners" list (see
        ResearchLoop._load_market_data), so ranking within it will
        structurally flatter results relative to ranking a truly
        unconstrained universe. Not solved here — noted so results get
        reported with that caveat rather than at face value."""
        scored = []
        for symbol, data in market_data.items():
            prices = data.get("prices")
            if not prices:
                continue
            score = self._cross_sectional_score_at(prices, data.get("volumes"))
            if score is not None:
                scored.append((symbol, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return {symbol for symbol, _ in scored[: self.xs_top_n]}

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        signals = []
        # Cross-sectional gate computed once per bar (not per symbol) — every
        # symbol's data is already available in market_data, matching how
        # MetaStrategy's _split_market_data pre-pass works. No Backtester
        # changes needed: it already builds this same full-symbol dict and
        # calls generate_signals() once per bar (see backtest.py:run()).
        allowed_for_entry = (
            self._compute_allowed_symbols(market_data) if self.cross_sectional else None
        )
        for symbol, data in market_data.items():
            try:
                prices = data.get("prices")
                volumes = data.get("volumes", [1.0] * len(prices)) if prices else None

                if prices is None or len(prices) < self.slow_ma:
                    continue

                current_price = prices[-1]
                current_volume = volumes[-1] if volumes else 1.0
                bar_time = data.get("bar_time", datetime.now())

                fast = self._ema_at(prices, self.fast_ma)
                slow = self._sma_at(prices, self.slow_ma)
                vol_sma = self._sma_at(volumes, self.volume_sma_period) if volumes else 1.0

                volume_confirmed = current_volume > vol_sma

                recent_low = min(prices[-self.min_momentum_period:])
                position = self.get_position(symbol)

                # Check if in cooldown period after recent exit (use trading-day-aware delta)
                cooldown_elapsed = True
                if symbol in self.last_exit_time:
                    trading_days_since_exit = trading_days_since(
                        self.last_exit_time[symbol], bar_time
                    )
                    cooldown_elapsed = trading_days_since_exit >= self.exit_cooldown_days

                if position > 0:
                    # ── Update running peak ──────────────────────────────────
                    entry_price = self.entry_prices.get(symbol, current_price)
                    self.peak_prices[symbol] = max(
                        self.peak_prices.get(symbol, entry_price), current_price
                    )
                    peak = self.peak_prices[symbol]

                    # ── Exit 1: Hard stop-loss (floor below entry) ───────────
                    # Checked BEFORE trailing stop (reordered 2026-07-17). Under
                    # gain-retracement, trailing_trigger = peak - trail%*(peak-entry)
                    # is mathematically always >= entry_price for any trail_pct in
                    # (0, 100] — a weighted average that never drops below entry
                    # (at trail_pct=100%, trigger == entry exactly; it only gets
                    # closer to entry as trail_pct grows, never past it). hard_stop
                    # is always strictly below entry_price. So hard_stop < entry_price
                    # <= trailing_trigger ALWAYS — if trailing stop were still checked
                    # first with its "continue", hard stop could never fire; it would
                    # be silently unreachable dead logic. Hard stop is the absolute
                    # capital-loss floor and must win regardless of the softer,
                    # partial trailing-stop trigger — decision (d) says it's always a
                    # full close, which only means something if it can actually fire.
                    hard_stop = entry_price * (1 - self.stop_loss_percent / 100)
                    if current_price < hard_stop:
                        loss_pct = (entry_price - current_price) / entry_price * 100
                        signals.append(self._emit_full_close(
                            symbol, position, current_price, bar_time,
                            f"Stop-loss hit ({loss_pct:.1f}% below entry {entry_price:.2f})",
                        ))
                        continue

                    # ── Exit 2: Trailing stop (pullback from peak, gain-retracement) ─
                    # trigger = peak - trail_pct% of the gain (peak - entry), not a
                    # flat % of the peak price — RFC resolved 2026-07-17.
                    trailing_trigger = peak - (self.trailing_stop_pct / 100) * (peak - entry_price)
                    if current_price < trailing_trigger:
                        drop_pct = (peak - current_price) / peak * 100
                        remaining_value = position * (1 - self.trim_fraction) * current_price
                        if remaining_value < self.min_position_value:
                            # Dust floor: the post-trim remainder would be
                            # economically meaningless. Full-close instead of
                            # leaving a residue that can never reach exactly
                            # zero and permanently blocks re-entry.
                            signals.append(self._emit_full_close(
                                symbol, position, current_price, bar_time,
                                f"Trailing stop hit (peak={peak:.2f}, drop={drop_pct:.1f}%) "
                                f"— dust floor: remainder ${remaining_value:.2f} < "
                                f"${self.min_position_value:.2f}, full close",
                            ))
                        else:
                            signals.append(self._emit_trailing_stop_trim(
                                symbol, position, current_price, bar_time,
                                f"Trailing stop hit (peak={peak:.2f}, drop={drop_pct:.1f}%, "
                                f"trim={self.trim_fraction:.0%})",
                            ))
                        continue

                    # ── Exit 3: MA crossover bearish ─────────────────────────
                    if fast < slow:
                        signals.append(self._emit_full_close(
                            symbol, position, current_price, bar_time,
                            "MA crossover bearish - exit",
                        ))

                elif (
                    fast > slow
                    and current_price > recent_low * self.min_momentum
                    and cooldown_elapsed
                    # Cross-sectional gate (entries only — see generate_signals
                    # header comment). allowed_for_entry is None when
                    # cross_sectional=False, so this is a no-op by default.
                    and (allowed_for_entry is None or symbol in allowed_for_entry)
                ):
                    # ── Entry ────────────────────────────────────────────────
                    reason = f"MA crossover + momentum (fast={fast:.2f} > slow={slow:.2f})"
                    if self.cross_sectional:
                        reason += " [cross-sectional top-N]"
                    if not volume_confirmed:
                        reason += " [volume not confirmed]"
                    self.entry_prices[symbol] = current_price
                    self.peak_prices[symbol] = current_price
                    signals.append(TradeSignal(
                        symbol=symbol,
                        action="buy",
                        quantity=0.0,
                        price=current_price,
                        reason=reason,
                        timestamp=bar_time,
                    ))

            except Exception:
                logger.error(
                    "generate_signals: error processing symbol %s", symbol, exc_info=True
                )
                raise

        return signals
