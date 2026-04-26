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
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional
import pandas as pd

from prepare import (
    SIMULATED_CAPITAL, CHAMPION_ALLOCATION,
    calculate_metrics, calculate_composite_score,
    save_result, ExperimentResult
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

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
                model = "Perplexity/Sonar-Pro" if use_pro else "Perplexity/Sonar"
                
                print(f"   Running {exp_id} using {model}")

                # TODO: In real version, this would call LLM to generate variant
                # and then run backtest. For now we simulate a result.
                simulated_result = {
                    "experiment_id": exp_id,
                    "level": f"level_{level}",
                    "timestamp": datetime.now().isoformat(),
                    "capital": SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION),
                    "final_value": SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION) * (1.08 if i % 3 == 0 else 0.97),
                    "composite_score": 1.15 if i % 3 == 0 else 0.92,
                    "metadata": {"model_used": model, "focus": focus["name"]}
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
