#!/usr/bin/env python3
"""
Coding Agent - Reads research instruction files and implements code changes.
This agent specializes in generating Python code for strategy variants.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import subprocess

INSTRUCTIONS_DIR = Path("research_instructions")
STRATEGIES_DIR = Path("strategies")
VARIANTS_DIR = Path("strategies/variants")

# Default family for coding-agent templates (mean_reversion levels 1–5).
# Momentum variants are hand-authored under strategies/variants/momentum_*.json.
_DEFAULT_STRATEGY = "mean_reversion"


def write_variant_json(path: Path, config: Dict[str, Any]) -> None:
    """Write a variant JSON, requiring an explicit strategy field.

    Refuses to write ambiguous files that research_loop._load_variants would
    skip (missing strategy). Callers must set strategy before writing.
    """
    if not config.get("strategy"):
        raise ValueError(
            f"Refusing to write {path.name}: variant config must include a "
            f"non-empty 'strategy' field (got keys: {list(config.keys())})"
        )
    path.parent.mkdir(exist_ok=True, parents=True)
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


class CodingAgent:
    def __init__(self, use_pro_model: bool = False):
        self.use_pro_model = use_pro_model
        self.implemented_variants = []
        VARIANTS_DIR.mkdir(exist_ok=True, parents=True)

    def _write_variant(self, path: Path, config: Dict[str, Any]) -> None:
        """Ensure strategy is set, then write via write_variant_json."""
        if "strategy" not in config:
            config = {**config, "strategy": _DEFAULT_STRATEGY}
        write_variant_json(path, config)

    def read_instruction_files(self) -> Dict[str, str]:
        """Read all instruction files from research_instructions/."""
        instructions = {}
        
        for filepath in INSTRUCTIONS_DIR.glob("level*.md"):
            level_name = filepath.stem  # e.g., "level1_parameters"
            try:
                with open(filepath) as f:
                    instructions[level_name] = f.read()
            except Exception as e:
                print(f"Warning: Could not read {filepath}: {e}")
        
        return instructions

    def implement_parameters_level(self, instructions: str) -> Dict[str, Any]:
        """Implement Level 1: Parameter optimization variants."""
        print("\n[CODING AGENT] Implementing Level 1: Parameters")
        
        # Parse instructions for specific parameter changes
        # This is a simplified implementation - real version would use LLM to generate code
        
        variant_configs = [
            {
                "name": "v1_rsi_25",
                "changes": {"rsi_oversold": 25, "take_profit_percent": 10.0},
                "description": "RSI oversold 25, take-profit 10%"
            },
            {
                "name": "v2_ma_fast",
                "strategy": "momentum",
                "changes": {"fast_ma": 20, "slow_ma": 100},
                "description": "Fast MA crossover (20/100) — momentum family"
            },
            {
                "name": "v3_volatility_adj",
                "changes": {"position_size_adjustment": "atr_based"},
                "description": "ATR-based position sizing"
            }
        ]
        
        results = []
        for config in variant_configs:
            variant_path = VARIANTS_DIR / f"parameter_{config['name']}.json"
            self._write_variant(variant_path, config)
            
            results.append({
                "variant": config['name'],
                "file": str(variant_path),
                "status": "implemented"
            })
            print(f"  ✓ Implemented: {config['description']}")
        
        return {"level": "parameters", "variants": results}

    def implement_strategy_level(self, instructions: str) -> Dict[str, Any]:
        """Implement Level 2: Strategy logic variants."""
        print("\n[CODING AGENT] Implementing Level 2: Strategy Logic")
        
        variant_configs = [
            {
                "name": "v1_volume_confirm",
                "changes": {"volume_confirmation": True, "min_volume_ratio": 1.5},
                "description": "Add volume confirmation to signals"
            },
            {
                "name": "v2_multi_timeframe",
                "changes": {"multi_timeframe": True, "timeframes": ["daily", "4h"]},
                "description": "Multi-timeframe alignment"
            }
        ]
        
        results = []
        for config in variant_configs:
            variant_path = VARIANTS_DIR / f"strategy_{config['name']}.json"
            self._write_variant(variant_path, config)
            
            results.append({
                "variant": config['name'],
                "file": str(variant_path),
                "status": "implemented"
            })
            print(f"  ✓ Implemented: {config['description']}")
        
        return {"level": "strategy", "variants": results}

    def implement_allocation_level(self, instructions: str) -> Dict[str, Any]:
        """Implement Level 3: Portfolio allocation variants."""
        print("\n[CODING AGENT] Implementing Level 3: Portfolio Allocation")
        
        variant_configs = [
            {
                "name": "v1_dynamic_vol",
                "changes": {"dynamic_allocation": "volatility_based", "growth_base": 0.5},
                "description": "Volatility-based dynamic allocation"
            }
        ]
        
        results = []
        for config in variant_configs:
            variant_path = VARIANTS_DIR / f"allocation_{config['name']}.json"
            self._write_variant(variant_path, config)
            
            results.append({
                "variant": config['name'],
                "file": str(variant_path),
                "status": "implemented"
            })
            print(f"  ✓ Implemented: {config['description']}")
        
        return {"level": "allocation", "variants": results}

    def implement_metric_level(self, instructions: str) -> Dict[str, Any]:
        """Implement Level 4: Success metric variants."""
        print("\n[CODING AGENT] Implementing Level 4: Success Metric")
        
        variant_configs = [
            {
                "name": "v1_strong_drawdown",
                "changes": {
                    "weights": {"sharpe": 0.20, "profit_factor": 0.20, "win_rate": 0.10, "drawdown_penalty": 0.50}
                },
                "description": "Stronger drawdown penalty (0.50)"
            },
            {
                "name": "v2_with_sortino",
                "changes": {
                    "weights": {"sharpe": 0.20, "profit_factor": 0.20, "win_rate": 0.15, "drawdown_penalty": 0.35, "sortino": 0.10}
                },
                "description": "Add Sortino ratio component"
            }
        ]
        
        results = []
        for config in variant_configs:
            variant_path = VARIANTS_DIR / f"metric_{config['name']}.json"
            self._write_variant(variant_path, config)
            
            results.append({
                "variant": config['name'],
                "file": str(variant_path),
                "status": "implemented"
            })
            print(f"  ✓ Implemented: {config['description']}")
        
        return {"level": "metric", "variants": results}

    def implement_research_level(self, instructions: str) -> Dict[str, Any]:
        """Implement Level 5: Research strategy variants."""
        print("\n[CODING AGENT] Implementing Level 5: Research Strategy")
        
        variant_configs = [
            {
                "name": "v1_variance_focus",
                "changes": {"focus_strategy": "high_variance", "min_improvement": 0.05},
                "description": "Focus on high-variance levels, 5% min improvement"
            }
        ]
        
        results = []
        for config in variant_configs:
            variant_path = VARIANTS_DIR / f"research_{config['name']}.json"
            self._write_variant(variant_path, config)
            
            results.append({
                "variant": config['name'],
                "file": str(variant_path),
                "status": "implemented"
            })
            print(f"  ✓ Implemented: {config['description']}")
        
        return {"level": "research", "variants": results}

    def process_all_instructions(self) -> Dict[str, Any]:
        """Read and implement all instruction files."""
        print("\n[CODING AGENT] Reading research instructions...")
        
        instructions = self.read_instruction_files()
        
        if not instructions:
            print("No instruction files found. Nothing to implement.")
            return {"status": "no_instructions"}
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "implemented": []
        }
        
        # Process each level based on available instructions
        if "level1_parameters" in instructions:
            result = self.implement_parameters_level(instructions["level1_parameters"])
            results["implemented"].append(result)
        
        if "level2_strategy" in instructions:
            result = self.implement_strategy_level(instructions["level2_strategy"])
            results["implemented"].append(result)
        
        if "level3_allocation" in instructions:
            result = self.implement_allocation_level(instructions["level3_allocation"])
            results["implemented"].append(result)
        
        if "level4_metric" in instructions:
            result = self.implement_metric_level(instructions["level4_metric"])
            results["implemented"].append(result)
        
        if "level5_research" in instructions:
            result = self.implement_research_level(instructions["level5_research"])
            results["implemented"].append(result)
        
        results["total_variants_implemented"] = sum(len(r["variants"]) for r in results["implemented"])
        
        return results


if __name__ == "__main__":
    agent = CodingAgent()
    results = agent.process_all_instructions()
    print(f"\n=== Coding Agent Results ===")
    print(json.dumps(results, indent=2))
