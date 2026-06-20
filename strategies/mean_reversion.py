from .base import BaseStrategy, TradeSignal
from datetime import datetime
from typing import List, Dict
import pandas as pd


class MeanReversionStrategy(BaseStrategy):
    """
    Stable segment strategy.
    Ping-pong / mean reversion with tight stop-loss.
    Uses real RSI, MACD, and Bollinger Bands from pandas-ta.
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

    def _compute_rsi(self, prices: List[float], period: int = 14) -> float:
        """Compute RSI manually using pure Python/pandas."""
        if len(prices) < period + 1:
            return 50.0  # Neutral
        series = pd.Series(prices)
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
        """Compute MACD (macd_line, signal_line, histogram)."""
        if len(prices) < slow + signal:
            return None, None, 0.0
        series = pd.Series(prices)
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
        series = pd.Series(prices)
        sma = series.rolling(window=length).mean()
        rolling_std = series.rolling(window=length).std()
        bb_lower = sma - (std * rolling_std)
        bb_mid = sma
        bb_upper = sma + (std * rolling_std)
        return float(bb_lower.iloc[-1]), float(bb_mid.iloc[-1]), float(bb_upper.iloc[-1])

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        signals = []
        for symbol, data in market_data.items():
            prices = data.get("prices")
            if prices is None or len(prices) < 50:
                continue

            current_price = prices[-1]
            bar_time = data.get("bar_time", datetime.now())
            position = self.get_position(symbol)
            
            # Compute indicators manually
            rsi = self._compute_rsi(prices, self.rsi_period)
            macd_line, macd_signal, macd_hist = self._compute_macd(
                prices, self.macd_fast, self.macd_slow, self.macd_signal
            )
            bb_lower, bb_mid, bb_upper = self._compute_bbands(
                prices, self.bb_length, self.bb_std
            )
            
            if rsi is None or macd_hist == 0.0 or bb_lower is None:
                continue
            
            # Trend confirmation: MACD histogram > 0 (bullish slope)
            trend_bullish = macd_hist > 0
            
            # BB position: price near or below lower band suggests oversold
            near_lower_band = current_price <= bb_lower * 1.02
            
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
            if rsi < self.rsi_oversold and near_lower_band and volume_ok and position == 0:
                signals.append(TradeSignal(
                    symbol=symbol,
                    action="buy",
                    quantity=0.0,
                    price=current_price,
                    reason=f"Oversold (RSI={rsi:.1f}, BB lower={bb_lower:.2f}, MACD hist={macd_hist:.4f})",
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
