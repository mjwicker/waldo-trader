# Plan: Backtesting Harness + Strategy Research Loop

## Context

WaldoTrader has two trading strategies (`mean_reversion.py`, `momentum.py`) that are tested only via live paper trading — no historical backtesting exists. The strategies use crude hand-rolled indicator approximations (e.g., RSI proxy) instead of proper technical indicators. There is an `experiment_runner.py` but it doesn't run historical backtests.

## Goal

Build a backtesting framework that:
1. Runs any strategy against historical market data
2. Computes proper performance metrics (Sharpe, drawdown, win rate, profit factor)
3. Provides an autonomous research loop (similar to Karpathy's autoresearch but for trading) that modifies strategy params → backtests → evaluates → keeps improvements

## Tasks

### Task 1: Create `backtest.py` — Core Backtesting Engine

- **File**: `WaldoTrader/backtest.py` (new)
- **What it does**:
  - `Backtester` class: takes a strategy instance + historical price data dict `{symbol: {prices: [], volumes: []}}`
  - Runs the strategy's `generate_signals()` over the data with a simulated portfolio
  - Tracks: entry/exit trades, P&L, drawdown, position over time
  - Computes metrics: **total return, Sharpe ratio (annualized), max drawdown, win rate, profit factor, avg trade duration**
  - Supports `paper=True` mode for Alpaca paper API (fetch real historical data) and `dry_run=True` (static data from file/df)
  - Uses `pandas` and `pandas-ta` (already in venv) for proper indicators — update strategies to use real indicators

### Task 2: Enhance Strategies with Real Indicators

- **Files**: `strategies/mean_reversion.py`, `strategies/momentum.py`
- **What to do**:
  - Replace hand-rolled RSI proxy with real RSI via `pandas-ta` (e.g., `ta.rsi(prices, length=14)`)
  - Add Bollinger Bands, MACD, ATR for mean reversion
  - Add volume confirmation, VWAP for momentum
  - Each strategy's `generate_signals()` should accept real OHLCV data

### Task 3: Create `research_loop.py` — Autonomous Iteration

- **File**: `WaldoTrader/research_loop.py` (new)
- **What it does**:
  - Loads strategies and parameter variants from `strategies/variants/`
  - For each variant: run backtest → record metrics → compare to champion
  - Keep only improvements (like Karpathy's `keep/discard` logic)
  - Log results to `results/backtest_YYYYMMDD.tsv`
  - Fixed time budget per experiment (e.g., 3 min max per backtest run)
  - Loop runs autonomously; output is a ranked leaderboard of strategy variants
  - **Interface**: `python research_loop.py --strategy mean_reversion --runs 10`

### Task 4: Wire `experiment_runner.py` to Backtester

- **File**: `experiment_runner.py` (modify)
- Connect the existing experiment runner to use `Backtester` for pre-live validation
- Add a `--backtest-only` flag to run experiments against historical data without placing real paper orders

### Task 5: Add Metrics Dashboard to `results/`

- **File**: `results/backtest_TEMPLATE.json` (schema)
- Backtest output should produce a JSON with: `{run_id, strategy, params, metrics: {sharpe, max_dd, win_rate, profit_factor, total_return}, trades: [...], timestamp}`

## Constraints

- Paper trading only (`paper=True`) — no live orders
- Use `pandas-ta` for indicators (already in venv requirements)
- No external backtesting libraries (just pandas, numpy, pandas-ta)
- All results go to `WaldoTrader/results/backtest_*.tsv` and `results/backtest_*.json`
- Max 10% liquid net worth risk per Alpaca disclosures
- Do NOT modify `alpaca_client.py` (already working)

## Dependencies

- `pandas`, `numpy`, `pandas-ta` — verify in `venv/lib/python3.12/site-packages/`; if missing: `pip install pandas numpy pandas-ta`
- `requests` for fetching historical Alpaca data

## Verification

After each task:
1. Run `python -c "import pandas_ta; print('pandas-ta OK')"` in venv
2. Run `python backtest.py` (or with `--dry-run`) to verify engine works
3. Run `python research_loop.py --strategy mean_reversion --runs 3` to verify loop
4. Run `python experiment_runner.py --backtest-only` to verify wiring
