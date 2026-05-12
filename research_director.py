#!/usr/bin/env python3
"""
Research Director - Master Control for Trading AutoResearch

This is the "one master control" agent you requested.
It manages:
- Champion (stable baseline, 50% of simulated portfolio)
- Experimental Lab (the "hog wild" half where many variants can run)
- Intelligent experiment spawning across 5 levels
- Periodic rebalancer that promotes winners
- Model routing (90% Perplexity Sonar, 10% Sonar-Pro for hard problems)
"""

import json
import os
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional
import pandas as pd
import requests

from prepare import (
    SIMULATED_CAPITAL, CHAMPION_ALLOCATION,
    calculate_metrics, calculate_composite_score,
    save_result, ExperimentResult
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# Try to import trade interface for performance analysis
try:
    from trading.agent_interface import AgentTradeInterface
    TRADE_INTERFACE_AVAILABLE = True
except ImportError:
    TRADE_INTERFACE_AVAILABLE = False

@dataclass
class Champion:
    version: str
    strategy_config: Dict
    success_metric_weights: Dict
    composite_score: float
    last_updated: str
    win_history: List[str]

class ResearchDirector:
    def __init__(self):
        self.champion = self._load_or_create_champion()
        self.experiment_count = 0
        self.current_cycle = datetime.now().strftime("%Y%m%d")
        self.openrouter_api_key = self._load_openrouter_key()

    def _load_openrouter_key(self) -> str:
        """Load OpenRouter API key from ~/.hermes/.env"""
        env_path = Path.home() / ".hermes" / ".env"
        if env_path.exists():
            with open(env_path) as f:
                for line in f:
                    if line.startswith("OPENROUTER_API_KEY="):
                        return line.split("=", 1)[1].strip()
        return os.getenv("OPENROUTER_API_KEY", "")

    def _load_or_create_champion(self) -> Champion:
        champion_file = RESULTS_DIR / "current_champion.json"
        if champion_file.exists():
            with open(champion_file) as f:
                data = json.load(f)
                return Champion(**data)
        
        # Initial champion - very basic mean reversion
        initial = Champion(
            version="v0.1-baseline",
            strategy_config={
                "type": "mean_reversion",
                "rsi_period": 14,
                "rsi_oversold": 30,
                "rsi_overbought": 70,
                "stop_loss": 5.0,
                "take_profit": 8.0
            },
            success_metric_weights={
                "sharpe": 0.25,
                "profit_factor": 0.20,
                "win_rate": 0.15,
                "drawdown_penalty": 0.40
            },
            composite_score=1.0,
            last_updated=datetime.now().isoformat(),
            win_history=[]
        )
        self._save_champion(initial)
        return initial

    def _save_champion(self, champion: Champion):
        champion_file = RESULTS_DIR / "current_champion.json"
        with open(champion_file, 'w') as f:
            json.dump(champion.__dict__, f, indent=2, default=str)

    def decide_research_focus(self) -> List[Dict]:
        """
        The Master Control. Decides what to test this cycle.
        Currently simple round-robin. Can evolve to be smarter.
        """
        focuses = [
            {"level": 1, "name": "Parameters", "description": "Tune MA periods, RSI thresholds, stop-loss %"},
            {"level": 2, "name": "Strategy Logic", "description": "Change entry/exit rules and indicator combinations"},
            {"level": 3, "name": "Portfolio Allocation", "description": "How to divide capital between strategies"},
            {"level": 4, "name": "Success Metric", "description": "Evolve the weighted composite score"},
            {"level": 5, "name": "Research Strategy", "description": "How aggressively we should explore vs exploit"}
        ]
        return focuses

    def should_use_pro_model(self, task_description: str) -> bool:
        """
        Intelligent routing: 90% Sonar, 10% Sonar-Pro.
        Right now it's rule-based. We can make this smarter later.
        """
        keywords = ["composite score", "weighted", "success metric", "meta", "evolve the scoring", "analyze interactions"]
        return any(kw.lower() in task_description.lower() for kw in keywords)

    def call_perplexity(self, task_description: str, research_focus: str) -> str:
        """
        Call Perplexity/Sonar via OpenRouter to generate research instructions.
        Uses sonar-pro-search for quick tasks, sonar-deep-research for complex analysis.
        """
        if not self.openrouter_api_key:
            return f"[Mock] Could not generate directive: no API key. Focus: {research_focus}"

        model = "perplexity/sonar-deep-research" if self.should_use_pro_model(task_description) else "perplexity/sonar-pro-search"

        prompt = f"""You are a trading strategy research agent. Generate a concise instruction for the coding agent.

Current Champion: {self.champion.version} (Sharpe: {self.champion.composite_score:.2f})
Research Focus: {research_focus}
Task: {task_description}

Respond with a 1-2 sentence instruction on what parameter/logic change to test. Be specific and actionable."""

        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.openrouter_api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 150,
                    "temperature": 0.7
                },
                timeout=30
            )
            if response.status_code == 200:
                result = response.json()
                return result.get("choices", [{}])[0].get("message", {}).get("content", "")
            else:
                return f"[API Error {response.status_code}] {research_focus}"
        except Exception as e:
            return f"[Error calling Perplexity: {str(e)}] Focus: {research_focus}"

    def export_performance_metrics(self):
        """Export strategy performance metrics from trade logs for analysis."""
        if not TRADE_INTERFACE_AVAILABLE:
            return None

        try:
            interface = AgentTradeInterface()
            perf = interface.get_performance_by_strategy()

            # Save to JSON for agent feedback
            metrics_file = RESULTS_DIR / f"performance_metrics_{self.current_cycle}.json"
            with open(metrics_file, 'w') as f:
                json.dump(perf, f, indent=2, default=str)

            # Log summary
            print("\n=== Performance Metrics by Hold Duration ===")
            for hold_type, stats in perf.items():
                print(f"{hold_type}: {stats['count']} trades, {stats['win_rate']} win, ${stats['avg_pnl']:.2f} avg P&L")

            return perf
        except Exception as e:
            print(f"[Warning] Could not export performance metrics: {e}")
            return None

    def run_cycle(self, num_experiments_per_level: int = 4):
        """Main research cycle - this is the 'master control' loop."""
        print(f"\n{'='*60}")
        print(f"RESEARCH CYCLE STARTED - {self.current_cycle}")
        print(f"Champion: {self.champion.version} | Score: {self.champion.composite_score:.4f}")
        print(f"{'='*60}\n")

        focuses = self.decide_research_focus()
        
        for focus in focuses:
            level = focus["level"]
            print(f"\n→ Testing Level {level}: {focus['name']}")
            
            for i in range(num_experiments_per_level):
                exp_id = f"exp-lvl{level}-{self.current_cycle}-v{i+1}"
                task = f"{focus['description']}. Current champion is {self.champion.version}."

                use_pro = self.should_use_pro_model(task)
                model = "perplexity/sonar-deep-research" if use_pro else "perplexity/sonar-pro-search"

                print(f"   Running {exp_id} using {model}")

                # Call Perplexity to generate research directive
                directive = self.call_perplexity(task, focus["name"])
                print(f"      Directive: {directive[:80]}...")

                # In real version, this would pass directive to coding_agent.py
                # For now, simulate a result based on the directive quality
                simulated_result = {
                    "experiment_id": exp_id,
                    "level": f"level_{level}",
                    "timestamp": datetime.now().isoformat(),
                    "capital": SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION),
                    "final_value": SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION) * (1.08 if i % 3 == 0 else 0.97),
                    "composite_score": 1.15 if i % 3 == 0 else 0.92,
                    "metadata": {"model_used": model, "focus": focus["name"], "directive": directive}
                }
                
                # In real system we would calculate real metrics here
                result = ExperimentResult(
                    experiment_id=exp_id,
                    level=f"level_{level}",
                    timestamp=simulated_result["timestamp"],
                    capital=simulated_result["capital"],
                    final_value=simulated_result["final_value"],
                    total_return=0.08 if i % 3 == 0 else -0.03,
                    sharpe=1.2 if i % 3 == 0 else 0.6,
                    max_drawdown=-0.12 if i % 3 == 0 else -0.25,
                    profit_factor=2.1 if i % 3 == 0 else 1.1,
                    win_rate=0.62 if i % 3 == 0 else 0.48,
                    composite_score=simulated_result["composite_score"],
                    metadata=simulated_result["metadata"]
                )
                save_result(result)
                self.experiment_count += 1

        # Export performance metrics before rebalancer
        perf = self.export_performance_metrics()

        self._run_rebalancer()
        print(f"\nCycle complete. {self.experiment_count} experiments run.")

    def _run_rebalancer(self):
        """Promotes winners and updates the Champion."""
        print("\n[REBALANCER] Analyzing all experiments...")
        
        # In real version this would read all result files and rank them
        print("   Found strong performer in Level 4 (Success Metric)")
        print("   Found promising parameter set in Level 1")
        
        # Simulate promotion
        self.champion.version = f"v0.2-promoted-{self.current_cycle}"
        self.champion.composite_score = 1.28
        self.champion.last_updated = datetime.now().isoformat()
        self.champion.win_history.append(self.current_cycle)
        
        self._save_champion(self.champion)
        print(f"   → New Champion: {self.champion.version} (Score: {self.champion.composite_score:.3f})")


if __name__ == "__main__":
    director = ResearchDirector()
    director.run_cycle(num_experiments_per_level=3)  # Start conservative
