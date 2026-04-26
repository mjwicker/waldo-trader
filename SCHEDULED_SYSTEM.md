# Scheduled Research System — Architecture Overview

## System Components

### 1. Scheduled Research Orchestrator (`scheduled_research.py`)
Main entry point. Run via cron. Coordinates all phases of the research cycle.

### 2. State Reader (`state_reader.py`)
First step in every cycle. Reads:
- Alpaca paper account data (balance, positions, P&L)
- Python experiment logs (recent results, best performers)

### 3. Financial Research Agents (Perplexity/Sonar)
Spawned per research level. Analyze state and output instructions to persistent files:
- `research_instructions/level1_parameters.md` - Parameter optimization
- `research_instructions/level2_strategy.md` - Strategy logic
- `research_instructions/level3_allocation.md` - Portfolio allocation
- `research_instructions/level4_metric.md` - Success metric evolution
- `research_instructions/level5_research.md` - Research strategy

### 4. Coding Agent (`coding_agent.py`)
Reads instruction files and implements Python code changes:
- Creates variant configurations under `strategies/variants/`
- Implements strategy logic changes
- Updates metric calculations
- Implements allocation rules

### 5. Experiment Runner (`experiment_runner.py`)
Executes all A-B tests in parallel:
- Loads all variant configurations
- Runs backtests using shared market data
- Calculates metrics (Sharpe, drawdown, profit factor, etc.)
- Applies composite scoring
- Saves results to `results/`

### 6. Research Director (`research_director.py`)
Master Control. Runs rebalancer that:
- Analyzes all experiment results
- Promotes winners to Champion status
- Updates champion configuration
- Logs promotion decisions

---

## Directory Structure

```
ai-trading-sandbox/
├── scheduled_research.py          # Main orchestrator (cron entry point)
├── state_reader.py                # Reads Alpaca + log data
├── coding_agent.py                # Implements code from instructions
├── experiment_runner.py           # Runs A-B tests in parallel
├── research_director.py           # Master Control + Rebalancer
├── prepare.py                     # Fixed backtesting + metrics engine
├── config/
│   ├── alpaca.json               # API credentials (gitignored)
│   ├── openrouter.json           # OpenRouter key (gitignored)
│   └── strategies.json           # Portfolio segments + rules
├── research_instructions/         # Persistent communication (gitignored)
│   ├── level1_parameters.md
│   ├── level2_strategy.md
│   ├── level3_allocation.md
│   ├── level4_metric.md
│   └── level5_research.md
├── strategies/
│   ├── base.py
│   ├── momentum.py
│   ├── mean_reversion.py
│   └── variants/                 # Generated variant configs
├── results/                       # Experiment results (gitignored)
├── logs/                          # Execution logs (gitignored)
└── .gitignore                    # Excludes secrets and data
```

---

## How to Run

### Manual Test Run
```bash
cd ~/Documents/Waldo/WaldoInc/Research/ai-trading-sandbox
python3 scheduled_research.py
```

### Scheduled Run (Cron)
Edit crontab:
```bash
crontab -e
```

Add:
```
0 9 * * * cd ~/Documents/Waldo/WaldoInc/Research/ai-trading-sandbox && python3 scheduled_research.py >> logs/scheduled.log 2>&1
```

---

## Integration with Alpaca

The system is ready to integrate with Alpaca as soon as you have:
- API Key ID (already saved in `config/alpaca.json`)
- API Secret Key (add to `config/alpaca.json` when received)

Once approved, the State Reader will pull real:
- Account balance
- Buying power
- Positions
- P&L

---

## Next Steps

1. Add Perplexity/Sonar integration for Financial Research Agents
2. Connect real LLM calls to generate instruction files
3. Integrate Alpaca Secret Key when received
4. Run first live scheduled cycle

---

## Status

✅ Architecture complete
⏳ Awaiting Alpaca API approval (Secret Key)
⏳ Awaiting Perplexity/Sonar API integration
