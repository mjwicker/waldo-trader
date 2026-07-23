import json
import math
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from strategies.base import TradeSignal
from strategies.momentum import MomentumStrategy
from strategies.mean_reversion import MeanReversionStrategy
from trading.agent_interface import AgentTradeInterface
from trading.trade_log import HoldDurationType


class PortfolioManager:
    """Manages segmented portfolio and enforces cash-account trading rules."""

    def __init__(self, config_path: str = "config/strategies.json", trade_log_path: str = "data/trades.csv"):
        self.config = self._load_config(config_path)
        self.segments = {}
        self.trade_interface = AgentTradeInterface(trade_log_path)
        self._initialize_strategies()

    def _load_config(self, path: str) -> Dict:
        with open(path) as f:
            return json.load(f)

    def _initialize_strategies(self):
        for segment in self.config["segments"]:
            name = segment["name"]
            strategy_type = segment["strategy"]
            if strategy_type == "momentum":
                self.segments[name] = MomentumStrategy(segment)
            elif strategy_type == "mean_reversion":
                self.segments[name] = MeanReversionStrategy(segment)
            else:
                raise ValueError(f"Unknown strategy: {strategy_type}")

    def deployable_cash(
        self,
        settled_cash: float,
        portfolio_value: float | None = None,
    ) -> float:
        """Cash available for new buys while honoring min_cash_pct reserve.

        When ``min_cash_pct`` is set (cash-floor book):
            deployable = settled_cash - min_cash_pct * equity
        Equity defaults to settled_cash when portfolio_value is unknown (flat book).

        When ``min_cash_pct`` is absent: legacy deployable = daily_deploy_rate * cash.
        """
        rules = self.config["global_rules"]
        settled = float(settled_cash or 0.0)
        if settled <= 0:
            return 0.0

        if "min_cash_pct" in rules and rules["min_cash_pct"] is not None:
            equity = float(portfolio_value) if portfolio_value and portfolio_value > 0 else settled
            reserve = equity * float(rules["min_cash_pct"])
            return max(0.0, settled - reserve)

        deploy_rate = float(rules.get("daily_deploy_rate", 0.30))
        return max(0.0, settled * deploy_rate)

    def can_trade(
        self,
        settled_cash: float,
        portfolio_value: float | None = None,
    ) -> bool:
        """Return True if deployable cash covers min_trade_dollars."""
        min_trade = float(self.config["global_rules"].get("min_trade_dollars", 1.0))
        return self.deployable_cash(settled_cash, portfolio_value) >= min_trade

    def compute_position_size(
        self,
        settled_cash: float,
        n_signals: int,
        price: float,
        fractionable: bool,
        portfolio_value: float | None = None,
    ) -> float:
        """
        Return share quantity for one buy signal.

        Cash-floor mode (``min_cash_pct`` present):
          pool = session_deploy_fraction * deployable_cash
          per_trade = pool / n_signals
          capped by max_buy_fraction_of_deployable * pool

        Legacy mode (no min_cash_pct):
          x*y/z — daily_deploy_rate * cash / n_signals, cap max_position_size_percent.

        Whole-share symbols: floor to integer; 0 means skip.
        """
        if n_signals <= 0 or settled_cash <= 0 or price <= 0:
            return 0.0

        rules = self.config["global_rules"]

        if "min_cash_pct" in rules and rules["min_cash_pct"] is not None:
            deployable = self.deployable_cash(settled_cash, portfolio_value)
            session_frac = float(rules.get("session_deploy_fraction", 1.0))
            pool = max(0.0, deployable * session_frac)
            if pool <= 0:
                return 0.0
            max_frac = float(rules.get("max_buy_fraction_of_deployable", 1.0))
            max_frac = min(max(max_frac, 0.0), 1.0)
            per_trade_dollars = pool / n_signals
            per_trade_dollars = min(per_trade_dollars, pool * max_frac if max_frac > 0 else per_trade_dollars)
        else:
            deploy_rate = float(rules.get("daily_deploy_rate", 0.30))
            max_pos_pct = float(rules.get("max_position_size_percent", 25))
            per_trade_dollars = (deploy_rate * settled_cash) / n_signals
            per_trade_dollars = min(
                per_trade_dollars, settled_cash * (max_pos_pct / 100.0)
            )

        min_trade = float(rules.get("min_trade_dollars", 1.0))
        if per_trade_dollars < min_trade:
            return 0.0

        return self.shares_for_dollars(per_trade_dollars, price, fractionable)

    def shares_for_dollars(
        self,
        dollars: float,
        price: float,
        fractionable: bool,
    ) -> float:
        """Convert a dollar budget into a share quantity (0 if below min trade)."""
        if dollars <= 0 or price <= 0:
            return 0.0
        min_trade = float(self.config["global_rules"].get("min_trade_dollars", 1.0))
        if dollars < min_trade:
            return 0.0
        if fractionable:
            return dollars / price
        return float(math.floor(dollars / price))

    def process_signals(
        self,
        signals: List[TradeSignal],
        settled_cash: float,
        alpaca_client=None,
    ):
        """
        Process buy signals with x*y/z position sizing against settled cash.

        alpaca_client is optional; when provided it checks fractionability per
        symbol. When absent (e.g. backtests), all symbols are treated as
        fractionable.
        """
        rules = self.config["global_rules"]
        deploy_rate = rules.get("daily_deploy_rate", 0.30)
        min_trade = rules.get("min_trade_dollars", 1.0)

        if not self.can_trade(settled_cash):
            print(f"Insufficient settled cash (${settled_cash:.2f}) to deploy — skipping.")
            return

        # --- pre-filter: conflict check before counting z ---
        valid_signals: List[TradeSignal] = []
        for signal in signals:
            if signal.action != "buy":
                continue
            conflict = self.trade_interface.should_add_position(signal.symbol)
            if conflict["reason_to_skip"]:
                print(f"Skipping {signal.symbol}: {conflict['reason_to_skip']}")
                continue
            valid_signals.append(signal)

        z = len(valid_signals)
        if z == 0:
            print("No valid buy signals this cycle.")
            return

        deploy_today = deploy_rate * settled_cash
        print(
            f"Sizing: {deploy_rate*100:.0f}% of ${settled_cash:.2f} settled cash "
            f"= ${deploy_today:.2f} across {z} signal(s) "
            f"= ${deploy_today/z:.2f}/trade (before caps)"
        )

        for signal in valid_signals:
            fractionable = (
                alpaca_client.is_fractionable(signal.symbol)
                if alpaca_client is not None
                else True
            )

            quantity = self.compute_position_size(settled_cash, z, signal.price, fractionable)

            if quantity <= 0:
                cost = (deploy_rate * settled_cash) / z
                print(
                    f"Skipping {signal.symbol}: ${cost:.2f} insufficient for 1 whole share "
                    f"at ${signal.price:.2f} (not fractionable)"
                )
                continue

            trade_dollars = quantity * signal.price
            if trade_dollars < min_trade:
                print(f"Skipping {signal.symbol}: trade value ${trade_dollars:.4f} below minimum ${min_trade:.2f}")
                continue

            signal.quantity = quantity

            hold_type, maturity_date, maturity_reason = self._infer_hold_duration(signal)
            confidence = self._infer_confidence(signal)
            market_regime = self._detect_regime()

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

            shares_str = f"{quantity:.6f}" if fractionable else f"{int(quantity)}"
            print(f"TRADE: BUY {shares_str} {signal.symbol} @ ${signal.price:.2f} = ${trade_dollars:.2f}")
            print(f"  Hold: {hold_type.value} (expires {maturity_reason})")
            print(f"  Trade ID: {trade_id}")

    def _infer_hold_duration(self, signal: TradeSignal) -> tuple:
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
        reason_lower = signal.reason.lower()
        confidence = 0.5
        if "volume" in reason_lower:
            confidence += 0.1
        if "momentum" in reason_lower and "fast" in reason_lower:
            confidence += 0.15
        if "rsi" in reason_lower:
            confidence += 0.15
        return min(confidence, 0.95)

    def _detect_regime(self) -> str:
        return "trend"

    def allocate_to_segment(self, total_capital: float, segment_name: str) -> float:
        for seg in self.config["segments"]:
            if seg["name"] == segment_name:
                return total_capital * (seg["allocation_percent"] / 100)
        return 0.0

    def get_status(self) -> Dict:
        summary = self.trade_interface.get_portfolio_summary()
        return {
            "open_positions": summary.get("open_positions", 0),
            "total_pnl": summary.get("total_pnl", "$0.00"),
            "segments": list(self.segments.keys()),
            "global_rules": self.config["global_rules"],
            "last_update": datetime.now().isoformat()
        }
