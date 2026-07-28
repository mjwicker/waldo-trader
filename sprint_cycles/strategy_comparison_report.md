# Strategy Comparison Report — momentum vs mean_reversion vs meta

**Date:** 2026-07-24
**Author:** research task (Claude)
**Purpose:** Explain why the momentum-only champion (Sharpe 0.958) beats the meta/mean-reversion
legs, given Michael expected meta to be strictly better since it nominally contains momentum
as a special case.

## TL;DR

The comparison is **not apples-to-apples** and none of the three numbers below should be trusted
as a fair fight yet:

1. **Momentum's own champion number is stale/bug-laden.** The current champion backtest
   (`results/backtest_20260724_momentum_v3_classic_11_12_e262de.json`) predates the
   `min_position_value` dust-floor fix. `trade_profile` shows `n_sells: 214, n_partial_sells: 209`
   — 98% of its sells are the trim-decay bug, and only 4 of ~1500 candidate symbols ever traded
   because the bug permanently blocked re-entry on any symbol it touched. **This number needs a
   post-fix re-run before it means anything**, momentum included.
2. **Meta is structurally excluded from the automated champion rotation.** `scheduled_research.py`
   only runs the strategy family named in `WALDO_TRADER_RESEARCH_STRATEGIES`, default `"momentum"`
   (`scheduled_research.py:48-49`), and no crontab entry overrides it (`crontab -l` has no
   `WALDO_TRADER_RESEARCH_STRATEGIES=`). So momentum gets re-evolved and re-promoted every Sunday
   champion refresh; meta and mean_reversion do not compete at all in that loop. Meta's only two
   full-portfolio backtests are ad-hoc TR-4 genome runs from 2026-07-22, and the TR-4 cycle report
   explicitly says `run_meta()`'s full backtest path was **"not smoke-run"** before merge
   (`sprint_cycles/cycle_46_2026-07-22-tr4-meta.md:29`).
3. **Mean-reversion has no recent full-universe backtest at all.** Its most recent result files
   (2026-06-23, 2026-06-26) are small dev/grid-search sanity runs on 3-6 hand-picked symbols
   (PG/KO/QQQ/AMD/NVDA/TSLA), not the ~1500-symbol screened universe momentum's champion ran
   against. No comparable number exists — this is a real gap, not a result to draw conclusions
   from.

With those caveats, here's what the numbers that *do* exist say, plus two well-supported
root-cause hypotheses for why meta underperforms even on its own (pre-fix) numbers.

## Comparison Table

| Metric | Momentum (champion) | Meta — genome_1 "explore" | Meta — genome_2 "exploit" | Mean-reversion |
|---|---|---|---|---|
| Source file | `results/backtest_20260724_momentum_v3_classic_11_12_e262de.json` | `results/backtest_20260722_portfolio_meta_meta_genome_1_explore_2_75cd9d.json` | `results/backtest_20260722_portfolio_meta_meta_genome_2_exploit_3_452f60.json` | **no full-portfolio run exists** |
| Run date | 2026-07-24 (pre-trim-fix) | 2026-07-22 (pre-trim-fix) | 2026-07-22 (pre-trim-fix) | best small-universe test: 2026-06-23/26 |
| Sharpe | 0.958 | 0.573 | 0.680 | n/a (small tests: 1.07–1.28, not comparable) |
| Total return | 44.8% | 39.9% | 53.0% | n/a (small tests: 21–61%, 3–6 symbols only) |
| Max drawdown | 5.6% | 31.0% | 25.5% | n/a (small tests up to 82.7%) |
| Win rate | 90.0% | 36.7% | 47.7% | n/a |
| Profit factor | 13.07 | 6.46 | 7.18 | n/a |
| Num trades | 219 | 608 | 3,112 | n/a (small tests: 26) |
| Symbols traded | 4 (SMCI, LQDA, WBD, AVNS) — bug artifact, not a real universe scan | 35 | 35 | 3–6 (dev tests) |
| Trim/dust-bug-tagged sells | 209/214 sells (98%) — `trade_profile.n_partial_sells` | 150/364 sells (41%) — `"Trailing stop hit"` reason count | 1,608/2,271 sells (71%) — same | n/a — MeanReversionStrategy has no trim path at all (see below) |

All figures pulled directly from the JSON files listed; none fabricated. Where "n/a" appears,
no real data exists and none was invented.

## Does mean_reversion.py have a trim/dust bug of its own?

**No — structurally different exit path, no analogous bug.** Read in full at
`strategies/mean_reversion.py:245-264`. Its only two exits are:

```python
elif position > 0:
    entry_price = data.get("entry_price", current_price)
    if current_price >= entry_price * (1 + self.take_profit_percent/100):
        signals.append(TradeSignal(..., action="sell", quantity=position, reason="Take profit reached", ...))
    elif current_price <= entry_price * (1 - self.stop_loss_percent/100):
        signals.append(TradeSignal(..., action="sell", quantity=position, reason="Stop loss triggered", ...))
```

Both exits use `quantity=position` — a **full close**, always. There is no partial-trim
concept anywhere in this file, so it cannot decay toward zero the way momentum's pre-fix
trailing-stop trim did. I also checked whether `entry_price` could silently default to
`current_price` every bar (which would make both conditions permanently false, since
`current_price >= current_price * 1.0x` never fires) — that was a real risk given the
`.get("entry_price", current_price)` fallback, but `backtest.py:716-718` explicitly overwrites
`market_data[symbol]["entry_price"]` with the tracked position's real entry price on every bar
once a position is open, so this is **not** a silent no-op. mean_reversion.py looks structurally
sound.

`research_loop.py`'s `_build_strategy_instance` mean_reversion branch (lines 224-243) threads
every key listed in `_RECOGNIZED_KEYS["mean_reversion"]` through to `MeanReversionStrategy.__init__`
correctly — no silent-no-op gap of the kind the code comment at `research_loop.py:208-214`
documents for momentum's pre-2026-07-17 `stop_loss_percent`. So mean_reversion's own logic and
config wiring aren't the reason it's absent from results — the reason is simply that it isn't
being run (see TL;DR point 3 / point 2 above — it shares the same cron-exclusion issue as meta).

mean_reversion's real structural risk is a **risk/reward mismatch**, visible in the genome
configs meta actually used: `stop_loss_percent` 6.2–8.0% vs `take_profit_percent` 2.5–3.2%
(`results/backtest_20260722_portfolio_meta_meta_genome_1_explore_2_75cd9d.json` →
`meta_config.mean_reversion`). That geometry needs roughly a 70%+ win rate to break even, and
the observed win rates on those exact runs were 36.7% and 47.7% — consistent with a losing leg
by construction, not a bug.

## Why does meta underperform even on its own pre-fix numbers?

Two code-cited hypotheses, both concrete mechanisms in `strategies/meta.py`:

### Hypothesis 1 — the C·σ deviation gate routes most trading days to the weaker leg

`meta.py:170-184` (`_classify_symbol`): when `use_deviation_gate=True` (the TR-4 default, and
`True` in both genome configs), the day's regime label is overridden by

```python
z = self._deviation_zscore(prices)
if z is not None:
    c = self.deviation_sigma_mult
    if z < c:
        regime = "ranging"   # → routed to mean_reversion leg
    else:
        regime = "trending"  # → routed to momentum leg
```

`deviation_sigma_mult` (`c`) in the two genomes was **0.97 and 1.10** — i.e. "is today's
|return| less than ~1 standard deviation of its own recent volatility?" By construction, for a
roughly normal return distribution, **most days satisfy `z < 1`** (~68% under a normal
approximation) regardless of whether the symbol is in a genuine multi-week uptrend. That biases
the day-by-day routing toward mean_reversion far more often than a Hurst/ADX-based *trend regime*
classification would, which is consistent with what the trade `reason` tallies actually show:
in genome_1, mean-reversion-style exits ("Take profit reached" + "Stop loss triggered" = 178)
outnumber momentum-style exits ("MA crossover bearish" = 3) by ~59:1; in genome_2 it's 547:25.
The stronger leg (momentum, 90% win rate once isolated) is getting a small minority of the
trading activity.

### Hypothesis 2 — confidence×size_scale undersizes every entry, diluting compounding

`meta.py:279-288`:

```python
for sig in signals:
    if sig.action in ("buy", "sell") and sig.quantity <= 0:
        confidence = self._current_confidences.get(sig.symbol, 0.5)
        if confidence < self.confidence_floor:
            sig.quantity = 0.0
        else:
            weight = confidence * self.size_scale
            sig.quantity = min(1.0, max(1e-6, weight))
```

`backtest.py:775-784` treats any `0 < quantity <= 1.0` as a **fraction of the full equal-weight
allocation**, not a share count — so this line scales down every entry (both legs, including
momentum's own buy signals, since momentum also emits `quantity=0` and gets caught by this same
`<= 0` check). With genome-observed `confidence_floor` 0.68–0.71 and `size_scale` 0.56–0.72,
typical position sizes land around **0.3–0.7× of what momentum-alone gets on the same signal**.
A pure momentum run always gets full equal-weight sizing (`backtest.py:769-774`,
`quantity <= 0` → full `dollars/price`). In a 5-year mostly-trending backtest window, that
systematic undersizing directly caps total_return/compounding relative to the momentum-only
champion, independent of routing quality.

### Bug propagation to meta's momentum leg

The dust-floor fix lives in `MomentumStrategy.__init__`'s class default
(`strategies/momentum.py:60`: `self.min_position_value = config.get("min_position_value", 5.0)`).
Because `MetaStrategy` instantiates `MomentumStrategy(momentum_cfg)` directly
(`strategies/meta.py:90`) and `meta_config.py`'s `momentum` leaf block only carries whatever keys
a genome explicitly set (`meta_config.py:48`, defaults to `{}`), the fix's class-level default
applies automatically to meta's momentum leg too — **no separate threading fix is needed for
meta**, it just needs a fresh backtest post-fix. The two existing meta genome result files
(41% and 71% of sells tagged "Trailing stop hit") are pre-fix and will change once re-run,
same as momentum's own champion number.

## What would make this a fair comparison

1. Re-run momentum's champion config post-dust-floor-fix on the full ~1500-symbol universe (this
   was already flagged as outstanding before this task started).
2. Add `mean_reversion` and `meta` to `WALDO_TRADER_RESEARCH_STRATEGIES` (or run `ResearchLoop`
   for those families manually) against the same full universe/date range, post-fix, so all
   three have a genuinely comparable, current, full-scope number.
3. Only then is "meta underperforms momentum" a real finding rather than an artifact of meta
   getting 1/10th the iteration budget and mean_reversion getting essentially none.
