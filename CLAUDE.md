# Waldo Trader — Project Context

Multi-agent AI trading research sandbox. Automated research pipeline that proposes,
tests, and iterates on algorithmic trading strategies in paper mode. No prediction —
the AI reads trade results and proposes strategy adjustments for the next run.

## Planning and Roadmap
See `~/Documents/Waldo/Wiki/projects/waldo-trader/roadmap.md` for roadmap and sprint state.
The Wiki is the source of truth for all planning — this file is identity + conventions only.

## What It Is

A local-first algorithmic trading research environment with a 5-level multi-agent
research loop:
1. **State Reader** — reads Alpaca account data (balance, positions, P&L)
2. **Financial Research Agents** (Perplexity/Sonar) — analyze state, write strategy instructions
3. **Coding Agent** — reads instructions, implements strategy variants
4. **Experiment Runner** — A/B backtests all variants in parallel, scores with Sharpe/drawdown/profit factor
5. **Research Director** — promotes winners to Champion status, logs decisions

## Architecture

- **Broker**: Alpaca paper trading API (credentials in `config/alpaca.json`)
- **Data**: Market CSV data + Alpaca live feed
- **Strategies**: `strategies/base.py`, `momentum.py`, `mean_reversion.py` + variants
- **Backtesting**: VectorBT + pandas-ta
- **AI analysis**: Perplexity/Sonar (financial research agents)
- **AI coding**: `coding_agent.py` — implements code from instruction files
- **Scheduling**: cron → `scheduled_research.py`

## Protected Files (Haiku may not touch — Sonnet handles directly)
- `config/alpaca.json` — broker credentials, never modify programmatically
- `strategies/base.py` — base class all strategies inherit; changes break the whole fleet
- `scheduled_research.py` — cron entry point; high blast radius
- `coding_agent.py` — AI agent entry point; changes affect all strategy generation

## Commit Convention
- Format: `vX.Y.Z - Short description`
- Independent git repo — not part of WaldoAI versioning
- Co-authored commits: `Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>`

### Before Every Commit
1. Update `Wiki/projects/waldo-trader/changelog.md` — new entry at top (ADDED/FIXED/CHANGED/REMOVED + WHY); explain why changes were made, not just what changed
2. Stage changelog + code in one commit
3. Append to `Wiki/log.md`: `## [YYYY-MM-DD] claude | commit | waldo-trader — vX.Y.Z description`
4. Update `Wiki/sprint.md` task status if applicable (🔵 → ✅)

Do NOT report a task as complete until the changelog entry is staged.

## Key Claims

These are verifiable code-state facts. `doc-check` runs each command and reports VERIFIED or WRONG.

| Claim | Verify with |
|-------|-------------|
| All pipeline entry points exist | `test -f scheduled_research.py && test -f research_loop.py && test -f research_director.py` |
| Strategy base class exists | `test -f strategies/base.py` |
| Both active strategies exist | `test -f strategies/momentum.py && test -f strategies/mean_reversion.py` |
| Strategy variants directory exists | `test -d strategies/variants` |
| Backtester exists | `test -f backtest.py` |
| Alpaca client exists | `test -f alpaca_client.py` |
| Coding agent exists | `test -f coding_agent.py` |

## Shared-State Discipline
After any significant task or session:
1. Append to `~/Documents/Waldo/Wiki/log.md`:
   `## [YYYY-MM-DD] claude | action | waldo-trader — subject`
2. Update `Wiki/projects/waldo-trader/roadmap.md` if sprint state changed
3. Update `Wiki/sprint.md` task status (⚪ → 🔵 when starting, 🔵 → ✅ when done)
