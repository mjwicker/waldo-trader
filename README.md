# Waldo Trader

**Multi-agent paper-trading research sandbox** — evolve algorithmic strategies
against portfolio-level scores. Part of the [Waldo](https://github.com/mjwicker)
local-first AI platform family.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.5.9-purple)](#)

> **Research prototype · paper trading only.**  
> This is not a live broker product, not financial advice, and not production
> trading software. Never commit real API keys. Use Alpaca **paper** credentials
> only (`config/alpaca.json` is gitignored).

---

## What it is

A local Python stack that:

1. Downloads historical market data  
2. Runs strategy variants (momentum, mean-reversion, **meta-strategy**)  
3. Scores runs with Sharpe / drawdown / profit factor → **composite score**  
4. Keeps a **champion** config and mutates candidates (Karpathy-style autoresearch)  
5. Optionally wires paper execution via Alpaca + optional broker MCP  

**Meta-strategy overhaul (TR-1…TR-4, v0.5.9):** portfolio backtests,  
`MetaStrategy` regime routing, confidence sizing, and evolvable **meta-config**
(including C·σ deviation gates) via `python research_loop.py --meta`.

---

## Status

| Item | State |
|------|--------|
| Version | **v0.5.9** |
| Mode | Paper / research only |
| License | MIT |
| Secrets in git | No (`config/alpaca.json` ignored) |

---

## Quick start

```bash
git clone https://github.com/mjwicker/waldo-trader.git
cd waldo-trader
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# or: uv sync   # if using uv

# Paper API keys (never commit the real file)
cp config/alpaca.json.example config/alpaca.json
# edit config/alpaca.json with Alpaca *paper* keys only

# Leaf-strategy research loop
python research_loop.py --strategy momentum --runs 5

# TR-4 meta-config evolution (portfolio composite)
python research_loop.py --meta --quick

# Tests
uv run pytest --tb=no -q
# or: pytest --tb=no -q
```

---

## Layout (high level)

| Path | Role |
|------|------|
| `research_loop.py` | Evolutionary research loop (`run`, `run_per_candidate`, `run_meta`) |
| `backtest.py` | Portfolio backtester |
| `strategies/` | Momentum, mean-reversion, **meta** + variants |
| `strategies/meta_config.py` | Meta genome (C·σ, floors, sizing) |
| `regime_classifier.py` | Trending vs ranging + confidence |
| `broker_mcp/` | Generic broker MCP socket (optional) |
| `form4_consensus/` | Form-4 consensus filter (paper side lane) |
| `trading/manual_book.py` | Dual-book manual / conviction paper trades |
| `results/` | Champions + indexes (local runtime; not a secret store) |
| `config/alpaca.json` | **Local only** — paper keys (gitignored) |

---

## Security

- Do **not** commit `config/alpaca.json`, `.env`, or recovery codes.  
- Example placeholder: `config/alpaca.json.example`.  
- Live trading is out of scope for this public research tree.

---

## Relation to Waldo

Built outside the WaldoAI hub so research can move fast without polluting
constrained-tier manifests. Patterns that prove out (tournament scoring,
manifest-style jobs, hybrid transport ideas) may port back into WaldoAI.

---

## License

MIT — see [LICENSE](LICENSE).

Copyright (c) 2026 Michael Wicker / Waldo Systems LLC.
