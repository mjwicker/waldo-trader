# Performance logging baseline (TR-PERF-LOG)

**Status:** Phase 0–1b + **1c live daily/weekly** + **1d cost stress** shipped.  
**Guard:** `ResearchLoop.ENFORCE_TRADE_COUNT_SANITY = False` (2026-07-22) — high multi-name trade counts are observed, not hard-crashed. Do **not** re-arm a flat 200-trade abort without per-cause metrics.

## Why this exists

Champion meta runs can produce ~2–3k trades over ~5 years × ~35 symbols (stops, take-profits, partials). That is an **investigation target**, not automatically a bug. Optimization needs:

- entries vs trims (`is_partial`, `n_partial_sells`)
- hold quality (median hold, % holds &lt; 2d / 5d)
- per-symbol thrash rate
- optional cost stress offline

## Research trade schema (`trades[]`)

| Field | Legacy | TR-PERF-LOG-1a+ |
|-------|--------|-----------------|
| `symbol`, `action`, `quantity`, `price`, `timestamp`, `pnl`, `reason` | yes | yes |
| `is_partial` | — | sell left qty remaining |
| `qty_remaining` | — | position size after fill (0 if flat) |
| `exit_kind` | — | `full`* / `partial_trim` / `stop` / `take_profit` / `signal` / `eod` |
| `strategy_family` | — | `momentum` \| `mean_reversion` \| `unknown` |

\*Full signal exits use `exit_kind=signal` (not a separate `full` string); partials use `partial_trim`.

**SoT for deep forensics:** full keep JSON under `results/backtest_*.json`.  
**Index:** `results/index_YYYYMMDD.jsonl` carries scalars only (`trade_profile` fields + `composite_score`).

## Run summary: `trade_profile`

Attached on every completed research result (worker path):

```text
n_buys, n_sells, n_partial_sells
median_hold_days, pct_holds_lt_2d, pct_holds_lt_5d
trades_per_year, trades_per_symbol_per_year_mean/max
top_symbols_by_trades, span_years, n_hold_samples
```

Offline re-audit (legacy JSON OK — FIFO hold inference):

```bash
python scripts/audit_trade_profile.py results/backtest_20260722_portfolio_meta_*.json
```

## Cost stress (1d — offline only)

Re-score keep JSON `trades[]` with per-fill commission + slippage (bps). Does **not** change live trading or the backtest engine — forensic only.

```bash
# Single keep file
python scripts/audit_trade_profile.py results/backtest_CHAMP.json \
  --commission-bps 10 --slippage-bps 5

# Champion vs lower-trade keep: rank by net PnL; flags cost_prefers_lower_trade
python scripts/audit_trade_profile.py champ.json low_trade.json \
  --commission-bps 10 --slippage-bps 5 --compare
```

Each fill side pays `notional * (commission_bps + slippage_bps) / 1e4`. Net PnL = sum(trade.pnl) − total friction. When JSON (or `--capital`) provides starting equity, also reports `gross_return` / `net_return` / `return_drag`.

| Helper | Role |
|--------|------|
| `research.trade_profile.cost_stress` | pure re-score |
| `research.trade_profile.compare_cost_stress` | multi-run rank + churn inversion flag |
| `scripts/audit_trade_profile.py --commission-bps …` | CLI |

## Index row fields (1b)

In addition to sharpe / DD / win_rate / profit_factor / total_return / num_trades / status:

- `composite_score`
- `n_buys`, `n_sells`, `n_partial_sells`
- `median_hold_days`, `pct_holds_lt_2d`, `trades_per_year`

## Live / weekly (Phase 1c — shipped)

Same `EXEC_PHASE_SUMMARY` event (no second schema):

| Surface | Metrics added |
|---------|----------------|
| `live_executor.py` (every phase, including zero signals) | `n_buy`/`n_sell` signals, `n_orders`, `n_skipped`, `skip_reasons`, `settled_cash`, `deployable_cash`, `cash_before`/`cash_after`, `dry_run` |
| `trading/live_record.py` | `is_partial` when sell qty &lt; held; `phase` + `order_id` on notes + lifecycle audit |
| `portfolio/weekly_rotation.py` | `n_prune`, `n_buy`, `n_orders`, `cash_before`/`cash_after` |

## Investigation playbook

| Symptom | Check | Action |
|---------|--------|--------|
| High `num_trades`, high `pct_holds_lt_2d` | Bounce / tight stops | Cooldown, hysteresis, min hold |
| High trades, low `n_buys`, high `n_partial_sells` | Trim spam | Review trailing trim fraction |
| One symbol `trades_per_year` ≫ others | Symbol hypersensitivity | Cap or exclude |
| Score collapses after cost stress | Zero-cost overfitting | Prefer lower-trade genome |
| Live fill rate ≪ sim | Session schedule / cash floor | Compare **orders/session**, not raw sim N |

Re-enable `ENFORCE_TRADE_COUNT_SANITY` only with **per-symbol annual** and/or **pct_holds_lt_2d** thresholds — never flat 200 alone.

## Related files

| File | Role |
|------|------|
| `backtest.py` | `Trade` enrichment + `classify_exit_kind` / `infer_strategy_family` |
| `research/trade_profile.py` | `compute_trade_profile`, `cost_stress`, `compare_cost_stress` |
| `research_loop.py` | attach profile, index columns, HIGH_TRADE_COUNT detail |
| `scripts/audit_trade_profile.py` | offline audit CLI (+ 1d cost stress flags) |
| `live_executor.py` | `EXEC_PHASE_SUMMARY` (extend in 1c) |
| `OBSERVABILITY.md` | events / activity / heartbeats plant |
