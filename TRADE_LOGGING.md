# Trade Logging Schema & Agent Interface

This document explains the enhanced trade logging system that tracks hold duration, agent reasoning, and performance across different trade types.

## Overview

The trade logging system has three components:

1. **TradeLog** — persistent CSV storage with querying
2. **TradeEntry** — complete trade record with all metadata
3. **AgentTradeInterface** — simplified API for research and coding agents

## Hold Duration Types

Each trade is classified by its intended hold duration:

| Type | Duration | Example | Maturity Trigger |
|------|----------|---------|------------------|
| **Flash** | Minutes to hours | News reaction, momentum bounce | Time-based: 24 hours or price target |
| **News Event** | 1-3 days | Earnings, economic report pending | Event date (e.g., "earnings 2026-05-15") |
| **Swing Trade** | 3-14 days | Technical pattern, RSI mean reversion | Time-based or price target |
| **Position Build** | 2-8 weeks | Accumulating core holding | Time-based review window |
| **Strategic Hold** | 3+ months | Long-term thesis, portfolio diversification | Quarterly review or thesis change |
| **Indefinite** | Until liquidated | Core portfolio position | Manual decision or rebalance rule |

## CSV Export Format

Example trade log:

```csv
trade_id,date,symbol,quantity,entry_price,exit_price,agent_reasoning,confidence,market_regime,hold_duration_type,expected_maturity,maturity_reason,days_remaining,exit_date,actual_outcome,outcome_percent,adjustment_notes,rolled_to_next_position
a1b2c3d4,2026-05-01T14:30:00,GME,50,22.50,,Perplexity surfaced short squeeze risk,0.72,Trend,News Event,2026-05-03,earnings announcement,2,,,,False
e5f6g7h8,2026-04-29T10:15:00,NVDA,10,145.00,149.50,Swing trade RSI < 30,0.68,Trend,Swing Trade,2026-05-06,time-based,7,2026-05-06,45.00,3.1%,Hit price target early,False
```

## Usage Examples

### Research Agent: Check if Safe to Add Position

```python
from trading.agent_interface import AgentTradeInterface

interface = AgentTradeInterface()

# Can we add another GME position?
check = interface.should_add_position("GME")
if check["reason_to_skip"]:
    print(f"Skip GME: {check['reason_to_skip']}")
    for pos in check["conflicting_positions"]:
        print(f"  - {pos['hold_type']} expires in {pos['expires_in']} days")
else:
    print("GME: safe to add")
```

### Research Agent: What Worked Best?

```python
# Did flash trades beat swing trades?
perf = interface.get_performance_by_strategy()

flash_trades = perf.get("Flash", {})
swing_trades = perf.get("Swing Trade", {})

print(f"Flash win rate: {flash_trades.get('win_rate')}")
print(f"Swing win rate: {swing_trades.get('win_rate')}")

# Adjust future prompts based on results
if float(flash_trades.get('win_rate', '0%').rstrip('%')) > 60:
    print("Recommend: increase flash trade allocation")
```

### Coding Agent: Log New Trade

```python
from trading.agent_interface import AgentTradeInterface
from trading.trade_log import HoldDurationType
from datetime import datetime, timedelta

interface = AgentTradeInterface()

# Log a news-driven 2-day swing
trade_id = interface.log_new_trade(
    symbol="GME",
    quantity=50,
    entry_price=22.50,
    agent_reasoning="Perplexity surfaced short squeeze risk; earnings in 2 days",
    confidence=0.72,
    market_regime="trend",
    hold_duration_type=HoldDurationType.NEWS_EVENT,
    expected_maturity=(datetime.now() + timedelta(days=2)).isoformat(),
    maturity_reason="earnings announcement"
)

print(f"Trade logged with ID: {trade_id}")
```

### Coding Agent: Close Trade

```python
interface.close_trade(
    trade_id="a1b2c3d4",
    exit_price=25.00,
    notes="Earnings beat; taking profit as planned"
)
```

### Coding Agent: Roll/Extend Position

```python
# Extend the trade if outlook remains bullish
new_id = interface.roll_position(
    old_trade_id="a1b2c3d4",
    new_symbol="GME",
    new_entry_price=25.00,
    new_maturity=(datetime.now() + timedelta(days=14)).isoformat(),
    reason="Strong momentum continuing; extending 2 more weeks"
)

print(f"Position rolled to trade {new_id}")
```

### Research Director: Full Analysis

```python
# Export for detailed analysis and machine learning
interface.export_analysis("data/trades_analysis.json")

# Load and review
import json
with open("data/trades_analysis.json") as f:
    trades = json.load(f)

# Which hold types are performing best?
by_type = {}
for t in trades:
    if t["exit_date"]:  # Only closed trades
        dtype = t["hold_duration_type"]
        if dtype not in by_type:
            by_type[dtype] = []
        by_type[dtype].append(t["actual_outcome"])

for dtype, outcomes in by_type.items():
    avg = sum(outcomes) / len(outcomes) if outcomes else 0
    print(f"{dtype}: ${avg:.2f} avg P&L")
```

## Integration with WaldoTrader

### Updated Portfolio Manager

```python
from trading.agent_interface import AgentTradeInterface
from trading.trade_log import HoldDurationType
from datetime import datetime, timedelta

class PortfolioManager:
    def __init__(self, config_path: str = "config/strategies.json"):
        self.config = self._load_config(config_path)
        self.trade_interface = AgentTradeInterface()
        # ... rest of init

    def process_signals(self, signals: List[TradeSignal], total_capital: float):
        """Process signals while respecting global rules and hold duration."""
        if not self.can_trade_today():
            return

        for signal in signals:
            # Check for conflicts
            check = self.trade_interface.should_add_position(signal.symbol)
            if check["reason_to_skip"]:
                print(f"Skipping {signal.symbol}: {check['reason_to_skip']}")
                continue

            # Determine hold duration type
            if "momentum" in signal.reason.lower():
                hold_type = HoldDurationType.SWING_TRADE
                maturity = (datetime.now() + timedelta(days=7)).isoformat()
                maturity_reason = "time-based review"
            elif "earnings" in signal.reason.lower():
                hold_type = HoldDurationType.NEWS_EVENT
                maturity = (datetime.now() + timedelta(days=2)).isoformat()
                maturity_reason = "earnings event"
            else:
                hold_type = HoldDurationType.STRATEGIC_HOLD
                maturity = (datetime.now() + timedelta(days=90)).isoformat()
                maturity_reason = "quarterly review"

            # Log the trade
            trade_id = self.trade_interface.log_new_trade(
                symbol=signal.symbol,
                quantity=signal.quantity,
                entry_price=signal.price,
                agent_reasoning=signal.reason,
                confidence=getattr(signal, 'confidence', 0.5),
                market_regime=self._detect_regime(),
                hold_duration_type=hold_type,
                expected_maturity=maturity,
                maturity_reason=maturity_reason,
            )

            print(f"TRADE: {signal.action.upper()} {signal.quantity:.2f} {signal.symbol}")
            print(f"  Hold type: {hold_type.value} (expires {maturity_reason})")
            print(f"  Trade ID: {trade_id}")
            self.daily_trade_count += 1
```

## Schema Reference

### TradeEntry Fields

```python
@dataclass
class TradeEntry:
    # Core
    trade_id: str                      # UUID, auto-generated
    date: str                          # ISO timestamp
    symbol: str                        # e.g., "GME", "NVDA"
    quantity: float                    # shares
    entry_price: float                 # USD
    exit_price: Optional[float]        # USD (None if open)

    # Agent Context
    agent_reasoning: str               # Why was this trade suggested?
    confidence: float                  # 0.0-1.0 agent confidence
    market_regime: str                 # "trend", "mean_revert", "sideways"

    # Hold Duration
    hold_duration_type: HoldDurationType  # Flash, News Event, Swing, etc.
    expected_maturity: str             # ISO date or event description
    maturity_reason: str               # "time-based", "price-target", "event"
    days_remaining: Optional[int]      # Auto-calculated

    # Exit & Outcome
    exit_date: Optional[str]           # ISO timestamp
    actual_outcome: Optional[float]    # P&L in dollars
    outcome_percent: Optional[float]   # P&L as percentage

    # Analysis
    adjustment_notes: str              # Post-trade reflection
    rolled_to_next_position: bool      # Was this extended?
```

## Key Insights for Agents

By tracking hold duration, the system enables:

1. **Conflict Detection**: Don't add GME if one already expiring in 2 days
2. **Strategy Comparison**: Flash trades vs. swing trades—which works better?
3. **Confidence Evolution**: Did high-confidence news trades outperform?
4. **Position Management**: Auto-roll expiring trades if thesis holds
5. **Learning**: Each trade type reveals optimal hold duration per market regime

This turns the trade log from a simple record into a **learning dataset** for the multi-agent system.
