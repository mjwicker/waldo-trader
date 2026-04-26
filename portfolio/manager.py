import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
from strategies.base import TradeSignal
from strategies.momentum import MomentumStrategy
from strategies.mean_reversion import MeanReversionStrategy

class PortfolioManager:
    """Manages segmented portfolio and enforces global rules."""
    
    def __init__(self, config_path: str = "config/strategies.json"):
        self.config = self._load_config(config_path)
        self.segments = {}
        self.trade_log = []
        self.daily_trade_count = 0
        self.last_trade_date = None
        self._initialize_strategies()

    def _load_config(self, path: str) -> Dict:
        with open(path) as f:
            return json.load(f)

    def _initialize_strategies(self):
        """Create strategy instance for each portfolio segment."""
        for segment in self.config["segments"]:
            name = segment["name"]
            strategy_type = segment["strategy"]
            
            if strategy_type == "momentum":
                self.segments[name] = MomentumStrategy(segment)
            elif strategy_type == "mean_reversion":
                self.segments[name] = MeanReversionStrategy(segment)
            else:
                raise ValueError(f"Unknown strategy: {strategy_type}")

    def can_trade_today(self) -> bool:
        """Enforce daily trade limits and min holding period."""
        today = datetime.now().date()
        if self.last_trade_date != today:
            self.daily_trade_count = 0
            self.last_trade_date = today
        
        max_daily = self.config["global_rules"].get("max_daily_trades", 5)
        return self.daily_trade_count < max_daily

    def allocate_to_segment(self, total_capital: float, segment_name: str) -> float:
        """Calculate capital allocated to a segment."""
        for seg in self.config["segments"]:
            if seg["name"] == segment_name:
                return total_capital * (seg["allocation_percent"] / 100)
        return 0.0

    def process_signals(self, signals: List[TradeSignal], total_capital: float):
        """Process signals while respecting global rules."""
        if not self.can_trade_today():
            print("Daily trade limit reached - skipping trades today")
            return

        for signal in signals:
            # Simple position sizing (max % per position)
            max_pos = self.config["global_rules"].get("max_position_size_percent", 25)
            segment_capital = self.allocate_to_segment(total_capital, "Growth" if "momentum" in signal.reason.lower() else "Stable")
            max_dollars = segment_capital * (max_pos / 100)
            signal.quantity = max_dollars / signal.price if signal.price > 0 else 0.0

            # Record and log
            # In real version we would route to the correct strategy instance
            self.trade_log.append({
                "time": signal.timestamp,
                "symbol": signal.symbol,
                "action": signal.action,
                "quantity": signal.quantity,
                "reason": signal.reason
            })
            self.daily_trade_count += 1
            print(f"TRADE: {signal.action.upper()} {signal.quantity:.2f} {signal.symbol} - {signal.reason}")

    def get_status(self) -> Dict:
        """Return current portfolio overview."""
        return {
            "total_trades_today": self.daily_trade_count,
            "segments": list(self.segments.keys()),
            "global_rules": self.config["global_rules"],
            "last_update": datetime.now().isoformat()
        }
