# AI Trading Sandbox (Research Project)

**Purpose**: Test the "crazy idea" of multi-agent auto-research (Karpathy-style) for algorithmic trading strategies. Pure paper-trading mode only for now.

**Dual-book manual / conviction (paper only):** beside the algo executor you can run
discretionary paper trades and `no_auto_exit` holds via `python manual_trade.py`
(`buy|sell|hold|release|status`). Design: `docs/dual-book.md`. Never live money.

**Location**: `WaldoTrader/`
**Version**: v0.2.0
**Test Suite**: 467 tests passing

**Key files**:
- `config/alpaca.json` — API credentials (paper key already saved)
- `strategies/` — individual rule-based trading strategies
- `agents/` — auto-research agents that propose, test, and rank strategy variants
- `backtester/` — backtesting and A/B tournament engine
- `experiments/` — logs of past runs and champion selection

**Current Status**: Initial setup. Phase 0 in progress.

**Security note**: This is a research sandbox separate from WaldoAI core (avoids polluting constrained-tier manifests and audit chain). Once proven, reusable patterns (agent harness, tournament logic, memory of experiments) will be ported back into Waldo.

**To run**:
```bash
cd ~/Documents/Waldo/WaldoInc/Research/ai-trading-sandbox
python3 -m venv venv
source venv/bin/activate
pip install alpaca-py pandas vectorbt pandas-ta rich
```

Next step: Build baseline backtester + first strategy (MA crossover) and connect to Alpaca paper account.

**Do not commit real secrets to git.** Use .gitignore for config/.

---

This project was started from the Crazy-Idea transcripts in the Waldo Wiki. It follows the recommendation to build outside Waldo first for speed and flexibility, then selectively port learnings back.