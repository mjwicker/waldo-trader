from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict

@dataclass
class TradeSignal:
    symbol: str
    action: str  # "buy", "sell", "hold"
    quantity: float
    price: float
    reason: str
    timestamp: datetime

class BaseStrategy(ABC):
    """Base class for all trading strategies."""
    
    def __init__(self, name: str, config: Dict):
        self.name = name
        self.config = config
        self.trade_history: List[TradeSignal] = []
        self.current_positions: Dict[str, float] = {}  # symbol -> quantity

    @abstractmethod
    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        """Given market data, return list of trade signals."""
        pass

    def record_trade(self, signal: TradeSignal):
        self.trade_history.append(signal)
        if signal.action == "buy":
            self.current_positions[signal.symbol] = self.current_positions.get(signal.symbol, 0) + signal.quantity
        elif signal.action == "sell":
            self.current_positions[signal.symbol] = max(0, self.current_positions.get(signal.symbol, 0) - signal.quantity)

    def get_position(self, symbol: str) -> float:
        return self.current_positions.get(symbol, 0.0)
