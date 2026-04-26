from .base import BaseStrategy, TradeSignal
from datetime import datetime
from typing import List, Dict

class MomentumStrategy(BaseStrategy):
    """
    Growth segment strategy.
    Uses moving average crossover + momentum filter (ladder buying on strength).
    """
    
    def __init__(self, config: Dict):
        super().__init__("Momentum", config)
        self.fast_ma = config.get("fast_ma", 50)
        self.slow_ma = config.get("slow_ma", 200)
        self.momentum_period = config.get("momentum_period", 20)
        self.min_momentum = config.get("min_momentum", 1.05)  # 5% above recent low

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        signals = []
        for symbol, data in market_data.items():
            if len(data.get("prices", [])) < self.slow_ma:
                continue
                
            prices = data["prices"]
            current_price = prices[-1]
            
            # Simple MA crossover + momentum
            fast_ma = sum(prices[-self.fast_ma:]) / self.fast_ma
            slow_ma = sum(prices[-self.slow_ma:]) / self.slow_ma
            recent_low = min(prices[-self.momentum_period:])
            
            if fast_ma > slow_ma and current_price > recent_low * self.min_momentum:
                signals.append(TradeSignal(
                    symbol=symbol,
                    action="buy",
                    quantity=0.0,  # PortfolioManager will size this
                    price=current_price,
                    reason=f"MA crossover + momentum (fast={fast_ma:.2f} > slow={slow_ma:.2f})",
                    timestamp=datetime.now()
                ))
            elif fast_ma < slow_ma and self.get_position(symbol) > 0:
                signals.append(TradeSignal(
                    symbol=symbol,
                    action="sell",
                    quantity=self.get_position(symbol),
                    price=current_price,
                    reason="MA crossover bearish - exit",
                    timestamp=datetime.now()
                ))
        
        return signals
