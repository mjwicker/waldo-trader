from .base import BaseStrategy, TradeSignal
from datetime import datetime
from typing import List, Dict
import logging
import pandas as pd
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

    def __init__(self, config: Dict):
        super().__init__("Momentum", config)
        self.fast_ma = config.get("fast_ma", 50)
        self.slow_ma = config.get("slow_ma", 200)
        self.momentum_period = config.get("momentum_period", 20)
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

    def _ema(self, values: List[float], length: int) -> float:
        """Compute EMA manually."""
        if len(values) < length:
            return values[-1] if values else 0.0
        series = pd.Series(values)
        ema = series.ewm(span=length, adjust=False).mean().iloc[-1]
        return float(ema)

    def _sma(self, values: List[float], length: int) -> float:
        """Compute SMA manually."""
        if len(values) < length:
            return sum(values) / len(values)
        return float(pd.Series(values).rolling(window=length).mean().iloc[-1])

    def _atr(self, prices: List[float], length: int) -> float:
        """Compute ATR (simplified: uses daily range % of close as proxy)."""
        if len(prices) < length + 1:
            return prices[-1] * 0.02 if prices else 1.0
        series = pd.Series(prices)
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

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        signals = []
        for symbol, data in market_data.items():
            try:
                prices = data.get("prices")
                volumes = data.get("volumes", [1.0] * len(prices)) if prices else None

                if prices is None or len(prices) < self.slow_ma:
                    continue

                current_price = prices[-1]
                current_volume = volumes[-1] if volumes else 1.0
                bar_time = data.get("bar_time", datetime.now())

                fast = self._ema(prices, self.fast_ma)
                slow = self._sma(prices, self.slow_ma)
                vol_sma = self._sma(volumes, self.volume_sma_period) if volumes else 1.0

                volume_confirmed = current_volume > vol_sma

                recent_low = min(prices[-self.momentum_period:])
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
                ):
                    # ── Entry ────────────────────────────────────────────────
                    reason = f"MA crossover + momentum (fast={fast:.2f} > slow={slow:.2f})"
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
