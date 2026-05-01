"""High-level interface for agents to read/write trade logs."""

from datetime import datetime, timedelta
from .trade_log import TradeLog, TradeEntry, HoldDurationType


class AgentTradeInterface:
    """Simplified API for research and coding agents."""

    def __init__(self, log_path: str = "data/trades.csv"):
        self.log = TradeLog(log_path)

    # ===== FOR RESEARCH AGENTS =====

    def get_portfolio_summary(self) -> dict:
        """Quick snapshot of current holdings."""
        active = self.log.get_active_positions()
        expiring = self.log.get_expiring_soon(days=7)

        return {
            "open_positions": active.count,
            "total_pnl": f"${active.total_pnl:.2f}",
            "open_symbols": list(set(t.symbol for t in active.trades)),
            "positions_expiring_this_week": expiring.count,
            "expiring_symbols": list(set(t.symbol for t in expiring.trades)),
        }

    def should_add_position(self, symbol: str) -> dict:
        """Check if safe to add another position in this symbol."""
        current = self.log.get_active_positions(symbol).trades

        return {
            "current_positions": len(current),
            "reason_to_skip": None if not current else f"Already holding {len(current)} position(s)",
            "conflicting_positions": [
                {
                    "trade_id": t.trade_id,
                    "hold_type": t.hold_duration_type.value,
                    "expires_in": t.days_remaining or "unknown",
                    "reasoning": t.agent_reasoning[:50] + "...",
                }
                for t in current
            ],
        }

    def get_performance_by_strategy(self) -> dict:
        """Did flash trades work better than swing trades?"""
        return self.log.compare_performance_by_duration()

    def get_recent_trades(self, days: int = 7) -> dict:
        """What happened in the last N days?"""
        cutoff = datetime.now() - timedelta(days=days)
        recent = [
            t for t in self.log.trades
            if datetime.fromisoformat(t.date) >= cutoff
        ]

        closed = [t for t in recent if t.exit_date]
        open_trades = [t for t in recent if not t.exit_date]

        return {
            "total_entered": len(recent),
            "closed": len(closed),
            "still_open": len(open_trades),
            "recent_winners": sorted(
                [t for t in closed if (t.actual_outcome or 0) > 0],
                key=lambda x: x.actual_outcome or 0,
                reverse=True
            )[:3],
            "recent_losers": sorted(
                [t for t in closed if (t.actual_outcome or 0) < 0],
                key=lambda x: x.actual_outcome or 0
            )[:3],
        }

    # ===== FOR CODING AGENTS =====

    def log_new_trade(
        self,
        symbol: str,
        quantity: float,
        entry_price: float,
        agent_reasoning: str,
        confidence: float,
        market_regime: str,
        hold_duration_type: HoldDurationType,
        expected_maturity: str,
        maturity_reason: str,
    ) -> str:
        """Record a new trade with full context."""
        trade = TradeEntry(
            symbol=symbol,
            quantity=quantity,
            entry_price=entry_price,
            agent_reasoning=agent_reasoning,
            confidence=confidence,
            market_regime=market_regime,
            hold_duration_type=hold_duration_type,
            expected_maturity=expected_maturity,
            maturity_reason=maturity_reason,
        )
        self.log.add(trade)
        return trade.trade_id

    def close_trade(self, trade_id: str, exit_price: float, notes: str = ""):
        """Mark a trade as closed."""
        for trade in self.log.trades:
            if trade.trade_id == trade_id:
                trade.close_trade(exit_price)
                if notes:
                    trade.adjustment_notes = notes
                self.log.update(trade_id,
                               exit_price=exit_price,
                               exit_date=datetime.now().isoformat(),
                               adjustment_notes=notes)
                return
        raise ValueError(f"Trade {trade_id} not found")

    def roll_position(self, old_trade_id: str, new_symbol: str, new_entry_price: float,
                     new_maturity: str, reason: str = ""):
        """Extend/renew a position into a new trade."""
        for trade in self.log.trades:
            if trade.trade_id == old_trade_id:
                # Mark old trade as rolled
                self.log.update(old_trade_id, rolled_to_next_position=True)

                # Create new trade
                new_trade = TradeEntry(
                    symbol=new_symbol,
                    quantity=trade.quantity,
                    entry_price=new_entry_price,
                    agent_reasoning=f"Roll from {old_trade_id}: {trade.agent_reasoning[:40]}... {reason}",
                    confidence=trade.confidence * 0.9,  # Slight confidence decay
                    market_regime=trade.market_regime,
                    hold_duration_type=HoldDurationType.SWING_TRADE,
                    expected_maturity=new_maturity,
                    maturity_reason="rolled position",
                )
                self.log.add(new_trade)
                return new_trade.trade_id
        raise ValueError(f"Trade {old_trade_id} not found")

    # ===== FOR RESEARCH DIRECTOR =====

    def export_analysis(self, path: str = "data/trades_analysis.json"):
        """Export full trade log for analysis and learning."""
        self.log.export_json(path)
        return path


if __name__ == "__main__":
    # Example: Research Agent checking if it's safe to add GME
    interface = AgentTradeInterface()

    # Quick portfolio check
    print("=== Portfolio Summary ===")
    summary = interface.get_portfolio_summary()
    for key, val in summary.items():
        print(f"{key}: {val}")

    # Can we add another position?
    print("\n=== GME Safety Check ===")
    gme_check = interface.should_add_position("GME")
    print(f"Current GME positions: {gme_check['current_positions']}")
    if gme_check['conflicting_positions']:
        print("Already holding:")
        for pos in gme_check['conflicting_positions']:
            print(f"  - {pos['hold_type']} (expires in {pos['expires_in']} days)")
    else:
        print("No conflicting GME positions. Safe to add.")

    # How did different strategies perform?
    print("\n=== Performance by Hold Duration ===")
    perf = interface.get_performance_by_strategy()
    for duration, stats in perf.items():
        print(f"{duration}: {stats['count']} trades, {stats['win_rate']} win rate, ${stats['avg_pnl']:.2f} avg P&L")
