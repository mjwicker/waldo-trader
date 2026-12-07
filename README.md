# Waldo Trader

**A paper-trading research sandbox** that evolves algorithmic strategies against portfolio-level scores.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.5.57-purple)](#)

> **Research prototype · paper trading only.**
> Algorithmic trading can help and can lose money. Nothing here guarantees results. **You** are responsible for any use of these tools. This is not a live broker product, not financial advice, and not production trading software. Never commit real API keys. Use Alpaca **paper** credentials only (`config/alpaca.json` is gitignored). Do not send live orders. Do not advertise live.

## Screenshot

The paper-only console (`python3 paper_app.py`, the entry point for the Windows build) showing the disclaimer and its simulated demo status. The status block is hardcoded demo text: it does not connect to a broker or send orders. Captured from a real terminal.

![Terminal showing the Waldo Trader paper-only disclaimer and simulated paper demo portfolio](docs/screenshots/paper-console.png)

## Status

Local code is **v0.5.57** (November 2026).

**What works today (in the local tree):**

- Downloads historical market data and runs strategy variants (momentum, mean-reversion, and a meta-strategy)
- Scores runs with Sharpe / drawdown / profit factor into a composite score
- Keeps a champion config and mutates candidates in a research loop
- Optional paper execution through Alpaca paper credentials, plus an optional broker MCP socket
- A Form-4 consensus filter as a paper-side lane
- A paper-only Windows exe workflow is defined in `.github/workflows/windows-paper-exe.yml` (it packs `paper_app.py` into `WaldoTrader-Paper.exe`). No release artifact has been published yet

**In progress / not done:**

- Live trading is out of scope for this public research tree
- macOS and Linux packages are not shipped

## Vision / roadmap

Waldo Trader is a place to test whether simple, inspectable strategies can be improved in a loop, on paper, without putting real money at risk. The longer-term idea is a public research tool (and, later, maybe a paper-only packaged app) that reports honestly and never pretends to be a live broker.

Work toward a public `.exe` is on the local roadmap and is paper-only. Live-account design exists as an internal note and is not a feature of this public project.

## Quick start

```bash
git clone https://github.com/mjwicker/waldo-trader.git
cd waldo-trader
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# or: uv sync

# Paper API keys only (never commit the real file)
cp config/alpaca.json.example config/alpaca.json
# edit config/alpaca.json with Alpaca *paper* keys only

# Leaf-strategy research loop
python research_loop.py --strategy momentum --runs 5

# Meta-config evolution (portfolio composite)
python research_loop.py --meta --quick

# Tests
uv run pytest --tb=no -q
```

## Layout (high level)

| Path | Role |
|------|------|
| `research_loop.py` | Evolutionary research loop |
| `backtest.py` | Portfolio backtester |
| `strategies/` | Momentum, mean-reversion, meta, and variants |
| `regime_classifier.py` | Trending vs ranging + confidence |
| `broker_mcp/` | Optional broker MCP socket |
| `form4_consensus/` | Form-4 consensus filter (paper side lane) |
| `config/alpaca.json` | **Local only** — paper keys (gitignored) |

## Security

- Do **not** commit `config/alpaca.json`, `.env`, or recovery codes
- Use `config/alpaca.json.example` as the placeholder
- Live trading is out of scope for this public research tree

## License

MIT — see [LICENSE](LICENSE).

Copyright (c) 2026 Michael Wicker / Waldo Systems LLC.
