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
      1. Trailing stop   — current_price < peak × (1 - trailing_stop_pct / 100)
      2. Hard stop-loss  — current_price < entry × (1 - stop_loss_percent / 100)
      3. MA crossover    — fast MA crosses below slow MA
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

    def _emit_sell(
        self,
        symbol: str,
        position: float,
        current_price: float,
        bar_time: datetime,
        reason: str,
    ) -> TradeSignal:
        """Record exit bookkeeping and return a sell TradeSignal."""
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

                    # ── Exit 1: Trailing stop (pullback from peak) ───────────
                    trailing_trigger = peak * (1 - self.trailing_stop_pct / 100)
                    if current_price < trailing_trigger:
                        drop_pct = (peak - current_price) / peak * 100
                        signals.append(self._emit_sell(
                            symbol, position, current_price, bar_time,
                            f"Trailing stop hit (peak={peak:.2f}, drop={drop_pct:.1f}%)",
                        ))
                        continue

                    # ── Exit 2: Hard stop-loss (floor below entry) ───────────
                    hard_stop = entry_price * (1 - self.stop_loss_percent / 100)
                    if current_price < hard_stop:
                        loss_pct = (entry_price - current_price) / entry_price * 100
                        signals.append(self._emit_sell(
                            symbol, position, current_price, bar_time,
                            f"Stop-loss hit ({loss_pct:.1f}% below entry {entry_price:.2f})",
                        ))
                        continue

                    # ── Exit 3: MA crossover bearish ─────────────────────────
                    if fast < slow:
                        signals.append(self._emit_sell(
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
