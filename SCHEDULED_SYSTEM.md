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

### 7. Phase 5 Research Loop (`research_loop.py`)
The Sunday job's only champion-promotion path. Each strategy (momentum, mean_reversion, meta)
gets ONE sweep of 24 backtests seeded from its own intra champion
(`results/current_champion_{family}.json`): 1 preserve (the champion unchanged) + 8 explore +
15 exploit, all mutated from the champion's params. Scale adaptation is unchanged (exploit
0.05-0.50, explore 0.20-1.00, step 0.05). Before this change, momentum and mean_reversion looped
10 seed variant files x 16 runs = 160 backtests.

The bar a candidate must beat is the champion's stored score, but only while its **validity key**
still matches. The key (stamped in the champion file as `validity_key`) has three parts: the
scoring-function version (`SCORING_VERSION` in `research_loop.py`), a hash of the strategy's own
code file, and a fingerprint of the screened symbol list. The growing downloaded data window does
not feed the key.

- **Key matches**: the stored score stands; the preserve slot is skipped (8 explore + 15 exploit).
- **Key differs** (scorer changed, strategy code changed, or the universe changed; unstamped legacy
  champions land here too): the champion runs first as the preserve, its fresh same-sweep score
  becomes the bar, and the file is re-stamped with the new key even if no candidate beats it.

The 10 seed variant files stay in `strategies/variants/`. `python research_loop.py --strategy
momentum --reseed` runs the old per-seed schedule (1 + 5 + 10 per seed) on demand; the Sunday job
never uses it. With no champion file yet, the seed files bootstrap the first sweep.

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

### Scheduled Run (systemd user timer, since 2026-11-10)
The Sunday 18:00 research run is a systemd user timer, not a cron line. The Sunday 17:30
screener and the weekday executor and trend lines stay in cron.

| File (in `scripts/`) | Role |
|---|---|
| `waldotrader-research.timer` | `OnCalendar=Sun *-*-* 18:00:00`, `Persistent=false` (a missed run is not caught up) |
| `waldotrader-research.service` | oneshot; `Nice=15`, `IOSchedulingClass=idle`, `CPUWeight=20`, `Restart=on-failure`, `RestartSec=300`, at most 3 starts per 6 h |
| `run_scheduled_research.sh` | the one script the service runs: `NUMBA_NUM_THREADS=1 venv/bin/python scheduled_research.py >> logs/scheduled_YYYYMMDD.log` |
| `install_research_timer.sh` | links the units into `~/.config/systemd/user`, enables the timer, saves the crontab to `~/.local/state/waldotrader/crontab.before-research-timer.<timestamp>`, removes only the Sunday 18:00 research line, verifies exactly one schedule is active (restores on failure); idempotent; no sudo |
| `uninstall_research_timer.sh` | disables and removes the timer and links, restores the research line from the newest backup; reverses the install in one command |

Priority alone makes the run yield to other work and take the cores back when they idle;
nothing pauses or stops the process.

**Resume.** `scheduled_research.py` checkpoints per strategy in `results/scheduled_resume_YYYYMMDD.json`
(finished strategies plus the byte length of `results/index_YYYYMMDD.jsonl` at that moment). A
restart the same day cuts the index back to that length (dropping the in-flight strategy's
partial rows), skips finished strategies and reruns the rest, which reloads
`mutation_bounds.json`. Phases 1-4 (state, coding agent, diagnostics) rerun on resume. A
checkpoint from another day is discarded; a fully successful run deletes its checkpoint.

**SIGTERM** (`systemctl --user stop`, shutdown, `kill`): the in-flight strategy's rows are
dropped, the checkpoint is flushed, a job-level `JOB_END` with `status=interrupted` is written,
and the process exits 143 (so `Restart=on-failure` resumes it after 300 s unless the stop came
from systemd). SIGKILL cannot be caught; `scripts/health_check.py` raises a SOFT alarm
(event and finding code `SOFT_JOB_UNFINISHED`) when a `scheduled_research` `JOB_START` has no
job-level `JOB_END` or `JOB_FAIL` after 12 h.

Commands:
```bash
bash scripts/install_research_timer.sh      # activate (cron line out, timer in)
bash scripts/uninstall_research_timer.sh    # revert (timer out, cron line back)
systemctl --user list-timers --all | grep waldotrader-research
journalctl --user -u waldotrader-research.service
```

---

### Full-universe research run (T-TRADER-FULL-UNIVERSE-1, shipped off)
`WALDO_TRADER_UNIVERSE` picks the symbol list for `prepare.load_screened_tickers`:
`capped` (default, today's live lists), `screened` (`stable_candidates_full.json` +
`trend_candidates_full.json`) or `full` (index members + BlackRock caches, about 1,495
symbols). In `full` and `screened` only symbols with a usable `data/{SYMBOL}_5y.csv` run, and
`research_loop` loads them cache-only, so the Sunday run never downloads. The first log line
of a run reads `UNIVERSE mode=... universe=N cached=N skipped_no_5y_cache=N`. An unknown mode
raises. `live_executor` still reads the capped lists.

Live sequence (Michael authorizes each step; nothing here is applied by the code change):
1. Backfill: `nice -n 10 uv run python scripts/backfill_5y.py` (long, rate-limited, resumable,
   about 850 symbols; try `--dry-run` or `--limit 25` first). Writes a coverage summary to
   `logs/backfill_5y_coverage_*.json`.
2. Enable: `bash scripts/enable_full_universe.sh` (refuses below 90% coverage; installs the
   `waldotrader-research.service.d/fulluniverse.conf` drop-in with `MemoryHigh=7G`,
   `MemoryMax=8G`; never starts the service). Undo with `bash scripts/disable_full_universe.sh`.
3. Check: after the Sunday 18:00 run read `logs/scheduled_YYYYMMDD.log` for the `UNIVERSE`
   line, record wall time per strategy and peak memory. Memory under 8 GB for 5 workers is
   unmeasured until this run.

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
