#!/usr/bin/env python3
"""
AI Trading Sandbox — Main Runtime (Phase 0 Complete)

This is the master program that:
- Loads segmented portfolio configuration
- Runs the appropriate strategy for each segment (Growth vs Stable)
- Enforces global trading rules (daily limits, position sizing, min hold time)
- Uses a ResearchAgent to suggest what to buy/sell
- Prepares for Alpaca paper account integration

Run with: python main.py
"""

import json
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from datetime import datetime

from portfolio.manager import PortfolioManager
from research.agent import ResearchAgent

console = Console()

def load_config():
    """Load main configuration."""
    config_path = Path("config/strategies.json")
    if not config_path.exists():
        console.print("[red]Error: config/strategies.json not found[/red]")
        return None
    with open(config_path) as f:
        return json.load(f)

def print_status(manager: PortfolioManager, research: ResearchAgent, simulated_capital: float = 10000.0):
    """Print rich dashboard of current state."""
    status = manager.get_status()
    
    table = Table(title="AI Trading Sandbox — Portfolio Status")
    table.add_column("Segment", style="cyan")
    table.add_column("Strategy", style="magenta")
    table.add_column("Allocation", style="green")
    table.add_column("Status", style="yellow")
    
    for seg in status["segments"]:
        allocation = next((s["allocation_percent"] for s in manager.config["segments"] if s["name"] == seg), 0)
        table.add_row(seg, manager.segments[seg].name, f"{allocation}%", "Paper Mode - Ready")
    
    console.print(table)
    console.print(f"\n[bold]Simulated Capital:[/bold] ${simulated_capital:,.2f}")
    console.print(f"[bold]Daily Trades Used:[/bold] {status['total_trades_today']}/{status['global_rules']['max_daily_trades']}")
    console.print(f"[bold]Min Hold Days:[/bold] {status['global_rules'].get('min_holding_days', 2)}")
    console.print(f"[bold]Max Position Size:[/bold] {status['global_rules'].get('max_position_size_percent', 25)}% per position\n")

def main():
    console.print(Panel.fit(
        "[bold green]AI Trading Sandbox Runtime[/bold green]\n"
        "Segmented Portfolio + Strategy Manager + Research Loop\n"
        "Phase 0 Skeleton Complete — Ready for Alpaca Paper Integration",
        title="WaldoInc Research",
        border_style="blue"
    ))
    
    config = load_config()
    if not config:
        return
    
    manager = PortfolioManager()
    researcher = ResearchAgent()
    
    print_status(manager, researcher, simulated_capital=10000.0)
    
    # Demo research + signal generation
    console.print("\n[bold cyan]Research Agent Output:[/bold cyan]")
    analysis = researcher.analyze_market({})
    console.print(json.dumps(analysis, indent=2))
    
    console.print("\n[yellow]Next Steps:[/yellow]")
    console.print("1. Connect to your real Alpaca paper account (next turn)")
    console.print("2. Pull live market data + backtesting engine")
    console.print("3. Run full simulation loop with actual signals")
    console.print("4. Add LLM-powered research layer (Karpathy-style optimization loop)")
    
    console.print("\n[green]Skeleton is ready. Run `python main.py` anytime to see dashboard.[/green]")

if __name__ == "__main__":
    main()
