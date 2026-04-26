# Waldo Trader — Project Context

Paper trading sandbox using AI to analyze market data, summarize strategy performance,
and iterate on trading logic. The goal is AI-assisted strategy research — not prediction.

## Planning and Roadmap
See `~/Documents/Waldo/Wiki/projects/waldo-trader/roadmap.md` for roadmap and sprint state.
The Wiki is the source of truth for all planning — this file is identity + conventions only.

## What It Is

A local-first algorithmic trading research environment. The AI layer summarizes and
analyzes trade history, flags strategy weaknesses, and suggests iterations — it does not
attempt to predict markets. All trading is paper (simulated) unless explicitly configured
otherwise.

## Architecture (TBD)
- Data feed: TBD (broker API, yfinance, or similar)
- Strategy engine: TBD (backtesting framework — Backtrader, VectorBT, or custom)
- AI analysis layer: local LLM via llama.cpp (consistent with WaldoAI backend)
- Interface: TBD (CLI first, Gradio or web later)

## Commit Convention
- Format: `vX.Y.Z - Short description`
- Independent git repo — not part of WaldoAI versioning
- Co-authored commits: `Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>`

## Shared-State Discipline
After any significant task or session:
1. Append to `~/Documents/Waldo/Wiki/log.md`:
   `## [YYYY-MM-DD] claude | action | waldo-trader — subject`
2. Update `Wiki/projects/waldo-trader/roadmap.md` if sprint state changed
3. Update `Wiki/sprint.md` task status (⚪ → 🔵 when starting, 🔵 → ✅ when done)
