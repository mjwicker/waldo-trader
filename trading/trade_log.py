"""Trade logging with hold duration tracking and agent-accessible querying."""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any
import csv
import json
from uuid import uuid4


class HoldDurationType(str, Enum):
    """Classification of intended hold duration."""
    FLASH = "Flash"  # Minutes to hours
    NEWS_EVENT = "News Event"  # 1-3 days
    SWING_TRADE = "Swing Trade"  # 3-14 days
    POSITION_BUILD = "Position Build"  # 2-8 weeks
    STRATEGIC_HOLD = "Strategic Hold"  # 3+ months
    INDEFINITE = "Indefinite"  # Until liquidated


@dataclass
class TradeEntry:
    """Complete trade record with hold duration and agent metadata."""

    # Core trade info
    trade_id: str = field(default_factory=lambda: str(uuid4())[:8])
    date: str = field(default_factory=lambda: datetime.now().isoformat())
    symbol: str = ""
    quantity: float = 0.0
    entry_price: float = 0.0
    exit_price: Optional[float] = None

    # Agent reasoning
    agent_reasoning: str = ""
    confidence: float = 0.0  # 0.0-1.0
    market_regime: str = ""  # "trend", "mean_revert", "sideways"

    # Hold duration (NEW)
    hold_duration_type: HoldDurationType = HoldDurationType.SWING_TRADE
    expected_maturity: str = ""  # ISO date or event description
    maturity_reason: str = ""  # "time-based", "price-target", "event-date", etc.
    days_remaining: Optional[int] = None  # Calculated at query time

    # Trade outcome
    exit_date: Optional[str] = None
    actual_outcome: Optional[float] = None  # P&L in dollars
    outcome_percent: Optional[float] = None  # P&L as percentage

    # Post-analysis
    adjustment_notes: str = ""
    rolled_to_next_position: bool = False  # Was this position extended/renewed?

    def __post_init__(self):
        """Auto-calculate days_remaining if expected_maturity is set."""
        if self.expected_maturity and not self.exit_date:
            try:
                maturity_dt = datetime.fromisoformat(self.expected_maturity)
                self.days_remaining = (maturity_dt.date() - datetime.now().date()).days
            except (ValueError, TypeError):
                self.days_remaining = None

    def is_expired(self) -> bool:
        """Check if hold duration has expired."""
        if not self.expected_maturity or self.exit_date:
            return False
        try:
            maturity_dt = datetime.fromisoformat(self.expected_maturity)
            return datetime.now() >= maturity_dt
        except (ValueError, TypeError):
            return False

    def close_trade(self, exit_price: float, exit_date: Optional[str] = None):
        """Record trade exit and calculate P&L."""
        self.exit_price = exit_price
        self.exit_date = exit_date or datetime.now().isoformat()

        if self.entry_price > 0:
            pnl_dollars = (exit_price - self.entry_price) * self.quantity
            pnl_percent = ((exit_price - self.entry_price) / self.entry_price) * 100
            self.actual_outcome = pnl_dollars
            self.outcome_percent = pnl_percent

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for CSV export."""
        d = asdict(self)
        d["hold_duration_type"] = self.hold_duration_type.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TradeEntry":
        """Reconstruct from dictionary (CSV import)."""
        d = d.copy()
        if "hold_duration_type" in d and isinstance(d["hold_duration_type"], str):
            d["hold_duration_type"] = HoldDurationType(d["hold_duration_type"])
        return cls(**d)


@dataclass
class TradeQueryResult:
    """Result of a trade query for agent use."""
    trades: List[TradeEntry]
    count: int = field(init=False)
    total_pnl: float = field(init=False)
    win_count: int = field(init=False)
    loss_count: int = field(init=False)
    win_rate_percent: float = field(init=False)

    def __post_init__(self):
        self.count = len(self.trades)

        # Calculate stats
        pnls = [t.actual_outcome for t in self.trades if t.actual_outcome is not None]
        self.total_pnl = sum(pnls)
        self.win_count = sum(1 for p in pnls if p > 0)
        self.loss_count = sum(1 for p in pnls if p < 0)
        self.win_rate_percent = (self.win_count / len(pnls) * 100) if pnls else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Format for agent readability."""
        return {
            "count": self.count,
            "total_pnl": f"${self.total_pnl:.2f}",
            "win_rate": f"{self.win_rate_percent:.1f}%",
            "trades": [t.to_dict() for t in self.trades]
        }


class TradeLog:
    """Persistent trade log with CSV storage and agent querying."""

    def __init__(self, log_path: str = "data/trades.csv"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.trades: List[TradeEntry] = []
        self._load()

    def _load(self):
        """Load existing trades from CSV."""
        if not self.log_path.exists():
            return

        with open(self.log_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Type conversions
                row["quantity"] = float(row["quantity"])
                row["entry_price"] = float(row["entry_price"])
                row["exit_price"] = float(row["exit_price"]) if row.get("exit_price") else None
                row["confidence"] = float(row.get("confidence", 0.0))
                row["actual_outcome"] = float(row["actual_outcome"]) if row.get("actual_outcome") else None
                row["outcome_percent"] = float(row["outcome_percent"]) if row.get("outcome_percent") else None
                row["days_remaining"] = int(row["days_remaining"]) if row.get("days_remaining") else None
                row["rolled_to_next_position"] = row.get("rolled_to_next_position", "").lower() == "true"

                self.trades.append(TradeEntry.from_dict(row))

    def add(self, trade: TradeEntry):
        """Add a new trade entry."""
        self.trades.append(trade)
        self._save()

    def update(self, trade_id: str, **updates):
        """Update fields on an existing trade."""
        for trade in self.trades:
            if trade.trade_id == trade_id:
                for key, val in updates.items():
                    if hasattr(trade, key):
                        setattr(trade, key, val)
                self._save()
                return
        raise ValueError(f"Trade {trade_id} not found")

    def _save(self):
        """Write all trades to CSV."""
        if not self.trades:
            return

        fieldnames = [
            "trade_id", "date", "symbol", "quantity", "entry_price", "exit_price",
            "agent_reasoning", "confidence", "market_regime",
            "hold_duration_type", "expected_maturity", "maturity_reason", "days_remaining",
            "exit_date", "actual_outcome", "outcome_percent",
            "adjustment_notes", "rolled_to_next_position"
        ]

        with open(self.log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for trade in self.trades:
                writer.writerow(trade.to_dict())

    # ===== AGENT QUERY METHODS =====

    def get_active_positions(self, symbol: Optional[str] = None) -> TradeQueryResult:
        """Get all open trades (no exit_date)."""
        active = [t for t in self.trades if not t.exit_date]
        if symbol:
            active = [t for t in active if t.symbol == symbol]
        return TradeQueryResult(active)

    def get_expiring_soon(self, days: int = 2) -> TradeQueryResult:
        """Get trades expiring within N days."""
        now = datetime.now()
        expiring = []

        for trade in self.trades:
            if trade.exit_date:
                continue
            if trade.expected_maturity:
                try:
                    maturity_dt = datetime.fromisoformat(trade.expected_maturity)
                    days_left = (maturity_dt - now).days
                    if 0 <= days_left <= days:
                        expiring.append(trade)
                except (ValueError, TypeError):
                    pass

        return TradeQueryResult(expiring)

    def get_by_duration_type(self, duration_type: HoldDurationType) -> TradeQueryResult:
        """Get all trades of a specific hold duration type."""
        matching = [t for t in self.trades if t.hold_duration_type == duration_type]
        return TradeQueryResult(matching)

    def get_by_regime(self, regime: str) -> TradeQueryResult:
        """Get trades executed in a specific market regime."""
        matching = [t for t in self.trades if t.market_regime == regime]
        return TradeQueryResult(matching)

    def compare_performance_by_duration(self) -> Dict[str, Dict[str, Any]]:
        """Compare win rates and P&L by hold duration type."""
        results = {}

        for duration in HoldDurationType:
            trades = self.get_by_duration_type(duration).trades
            if not trades:
                continue

            closed_trades = [t for t in trades if t.actual_outcome is not None]
            if not closed_trades:
                continue

            pnls = [t.actual_outcome for t in closed_trades]
            win_count = sum(1 for p in pnls if p > 0)

            results[duration.value] = {
                "count": len(closed_trades),
                "total_pnl": sum(pnls),
                "avg_pnl": sum(pnls) / len(pnls),
                "win_rate": f"{win_count / len(closed_trades) * 100:.1f}%",
                "best_trade": max(pnls),
                "worst_trade": min(pnls),
            }

        return results

    def get_confidence_adjusted_set(self, min_confidence: float = 0.6) -> TradeQueryResult:
        """Get trades meeting minimum confidence threshold."""
        filtered = [t for t in self.trades if t.confidence >= min_confidence]
        return TradeQueryResult(filtered)

    def export_json(self, path: str = "data/trades.json"):
        """Export all trades to JSON for analysis."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                [t.to_dict() for t in self.trades],
                f,
                indent=2,
                default=str
            )

    def __repr__(self) -> str:
        active = self.get_active_positions()
        return f"TradeLog({len(self.trades)} total, {active.count} open, ${active.total_pnl:.2f} net P&L)"
