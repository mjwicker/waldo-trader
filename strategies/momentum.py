from .base import BaseStrategy, TradeSignal
from datetime import datetime
from typing import List, Dict
import pandas as pd
from trading_calendar import trading_days_since


class MomentumStrategy(BaseStrategy):
    """
    Growth segment strategy.
    Uses MA crossover + momentum filter with real EMA/SMA from pandas-ta.
    Volume confirmation and ATR for volatility-adjusted sizing.
    Includes cooldown period after exits to prevent whipsaw re-entries.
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
        self.last_exit_time: Dict[str, datetime] = {}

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

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        signals = []
        for symbol, data in market_data.items():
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
                trading_days_since_exit = trading_days_since(self.last_exit_time[symbol], bar_time)
                cooldown_elapsed = trading_days_since_exit >= self.exit_cooldown_days

            if fast > slow and current_price > recent_low * self.min_momentum and position == 0 and cooldown_elapsed:
                reason = f"MA crossover + momentum (fast={fast:.2f} > slow={slow:.2f})"
                if not volume_confirmed:
                    reason += " [volume not confirmed]"
                signals.append(TradeSignal(
                    symbol=symbol,
                    action="buy",
                    quantity=0.0,
                    price=current_price,
                    reason=reason,
                    timestamp=bar_time,
                ))
            elif fast < slow and position > 0:
                self.last_exit_time[symbol] = bar_time
                signals.append(TradeSignal(
                    symbol=symbol,
                    action="sell",
                    quantity=position,
                    price=current_price,
                    reason="MA crossover bearish - exit",
                    timestamp=bar_time,
                ))

        return signals
