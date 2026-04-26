from .base import BaseStrategy, TradeSignal
from datetime import datetime
from typing import List, Dict

class MeanReversionStrategy(BaseStrategy):
    """
    Stable segment strategy.
    Ping-pong / mean reversion with tight stop-loss.
    """
    
    def __init__(self, config: Dict):
        super().__init__("MeanReversion", config)
        self.rsi_period = config.get("rsi_period", 14)
        self.rsi_oversold = config.get("rsi_oversold", 30)
        self.rsi_overbought = config.get("rsi_overbought", 70)
        self.stop_loss_percent = config.get("stop_loss_percent", 5.0)
        self.take_profit_percent = config.get("take_profit_percent", 8.0)

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        signals = []
        for symbol, data in market_data.items():
            if len(data.get("prices", [])) < 50:
                continue
                
            prices = data["prices"]
            current_price = prices[-1]
            position = self.get_position(symbol)
            
            # Very simple RSI proxy for now (will improve with pandas-ta later)
            if len(prices) > 14:
                recent_change = (prices[-1] - prices[-14]) / prices[-14]
                rsi_proxy = 50 + (recent_change * 100)  # rough approximation
                
                if rsi_proxy < self.rsi_oversold and position == 0:
                    signals.append(TradeSignal(
                        symbol=symbol,
                        action="buy",
                        quantity=0.0,
                        price=current_price,
                        reason=f"Oversold (RSI proxy ~{rsi_proxy:.1f}) - ping back to mean",
                        timestamp=datetime.now()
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
                            timestamp=datetime.now()
                        ))
                    elif current_price <= entry_price * (1 - self.stop_loss_percent/100):
                        signals.append(TradeSignal(
                            symbol=symbol,
                            action="sell",
                            quantity=position,
                            price=current_price,
                            reason="Stop loss triggered",
                            timestamp=datetime.now()
                        ))
        
        return signals
