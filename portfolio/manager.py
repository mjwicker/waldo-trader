import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
from strategies.base import TradeSignal
from strategies.momentum import MomentumStrategy
from strategies.mean_reversion import MeanReversionStrategy
from trading.agent_interface import AgentTradeInterface
from trading.trade_log import HoldDurationType

class PortfolioManager:
    """Manages segmented portfolio and enforces global rules."""
    
    def __init__(self, config_path: str = "config/strategies.json", trade_log_path: str = "data/trades.csv"):
        self.config = self._load_config(config_path)
        self.segments = {}
        self.trade_interface = AgentTradeInterface(trade_log_path)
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
        """Process signals while respecting global rules and hold duration constraints."""
        if not self.can_trade_today():
            print("Daily trade limit reached - skipping trades today")
            return

        for signal in signals:
            if signal.action != "buy":
                continue

            # Check for conflicting positions before adding
            conflict_check = self.trade_interface.should_add_position(signal.symbol)
            if conflict_check["reason_to_skip"]:
                print(f"Skipping {signal.symbol}: {conflict_check['reason_to_skip']}")
                continue

            # Position sizing
            max_pos = self.config["global_rules"].get("max_position_size_percent", 25)
            segment_capital = self.allocate_to_segment(total_capital, "Growth" if "momentum" in signal.reason.lower() else "Stable")
            max_dollars = segment_capital * (max_pos / 100)
            signal.quantity = max_dollars / signal.price if signal.price > 0 else 0.0

            # Determine hold duration type from signal reasoning
            hold_type, maturity_date, maturity_reason = self._infer_hold_duration(signal)
            confidence = self._infer_confidence(signal)
            market_regime = self._detect_regime()

            # Log via agent interface
            trade_id = self.trade_interface.log_new_trade(
                symbol=signal.symbol,
                quantity=signal.quantity,
                entry_price=signal.price,
                agent_reasoning=signal.reason,
                confidence=confidence,
                market_regime=market_regime,
                hold_duration_type=hold_type,
                expected_maturity=maturity_date,
                maturity_reason=maturity_reason,
            )

            self.daily_trade_count += 1
            print(f"TRADE: BUY {signal.quantity:.2f} {signal.symbol}")
            print(f"  Hold type: {hold_type.value} (expires {maturity_reason})")
            print(f"  Trade ID: {trade_id}")

    def _infer_hold_duration(self, signal: TradeSignal) -> tuple:
        """Infer hold duration type, maturity date, and reason from signal."""
        reason_lower = signal.reason.lower()

        if "momentum" in reason_lower and "bounce" in reason_lower:
            return (HoldDurationType.FLASH,
                    (datetime.now() + timedelta(hours=24)).isoformat(),
                    "24-hour momentum bounce")
        elif "earnings" in reason_lower or "news event" in reason_lower:
            return (HoldDurationType.NEWS_EVENT,
                    (datetime.now() + timedelta(days=2)).isoformat(),
                    "earnings/news event")
        elif "momentum" in reason_lower:
            return (HoldDurationType.SWING_TRADE,
                    (datetime.now() + timedelta(days=7)).isoformat(),
                    "7-day swing trade")
        elif "mean reversion" in reason_lower or "rsi" in reason_lower:
            return (HoldDurationType.SWING_TRADE,
                    (datetime.now() + timedelta(days=5)).isoformat(),
                    "5-day mean reversion")
        else:
            return (HoldDurationType.STRATEGIC_HOLD,
                    (datetime.now() + timedelta(days=90)).isoformat(),
                    "quarterly review")

    def _infer_confidence(self, signal: TradeSignal) -> float:
        """Estimate confidence from signal reasoning strength."""
        reason_lower = signal.reason.lower()
        # Higher confidence if multiple confirming signals mentioned
        confidence = 0.5
        if "volume" in reason_lower:
            confidence += 0.1
        if "momentum" in reason_lower and "fast" in reason_lower:
            confidence += 0.15
        if "rsi" in reason_lower:
            confidence += 0.15
        return min(confidence, 0.95)

    def _detect_regime(self) -> str:
        """Detect current market regime (simplified)."""
        # In real implementation, would analyze recent volatility/returns
        return "trend"

    def get_status(self) -> Dict:
        """Return current portfolio overview."""
        summary = self.trade_interface.get_portfolio_summary()
        return {
            "total_trades_today": self.daily_trade_count,
            "open_positions": summary.get("open_positions", 0),
            "total_pnl": summary.get("total_pnl", "$0.00"),
            "segments": list(self.segments.keys()),
            "global_rules": self.config["global_rules"],
            "last_update": datetime.now().isoformat()
        }
