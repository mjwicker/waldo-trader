# Cycle 29 Work State

## Project
waldo-trader

## Repo Path
/home/michaelwicker/Documents/Waldo/WaldoTrader

## Test Command
uv run pytest --tb=no -q

## Cycle Dir
/home/michaelwicker/Documents/Waldo/WaldoTrader/sprint_cycles

## Changelog Path
(none)

## Readme Path
README.md

## Protected Files
- `config/alpaca.json` — broker credentials, never modify programmatically
- `strategies/base.py` — base class all strategies inherit; changes break the whole fleet
- `scheduled_research.py` — cron entry point; high blast radius
- `coding_agent.py` — AI agent entry point; changes affect all strategy generation

## Architecture Notes
- **Broker**: Alpaca paper trading API (credentials in `config/alpaca.json`)
- **Data**: Market CSV data + Alpaca live feed
- **Strategies**: `strategies/base.py`, `momentum.py`, `mean_reversion.py` + variants
- **Backtesting**: VectorBT + pandas-ta
- **AI analysis**: Perplexity/Sonar (financial research agents)
- **AI coding**: `coding_agent.py` — implements code from instruction files
- **Scheduling**: cron → `scheduled_research.py`

## Task Block
- ⚪ **[WaldoTrader] TR-F6: Research meta-params — focus strategy and minimum improvement threshold**
      Notes: research_v1_variance_focus.json passes focus_strategy="high_variance" and
             min_improvement=0.05. Implement: focus_strategy controls which candidate pool the
             research loop draws from ("high_variance" = prioritize candidates with highest
             variance in historical scores; "all" = default round-robin). min_improvement sets
             the composite-score improvement threshold required to replace the champion (default
             ~0.0 — any improvement replaces). Config keys: focus_strategy (str, default "all"),
             min_improvement (float, default 0.0). Activates research_v1_variance_focus.json.
      Files: WaldoTrader/research_loop.py
      Priority: LOW — research orchestration change; touches champion selection logic.
      project: waldo-trader
      sprint_eligible: yes
      light_eligible: no

## Task Type
implement

## Light Eligible
no

## Test Baseline
- Passed: 413 / 413
- Failed: 0
- Failing: none

## Version Changed
no


## Changes This Cycle

### FILES CHANGED
- `research_loop.py`
- `tests/test_variant_filtering.py`

### SUMMARY
Implemented TR-F6 research meta-params. Added `focus_strategy` and `min_improvement` to `_RECOGNIZED_KEYS["mean_reversion"]` so `research_v1_variance_focus.json` passes variant loading. Added `_extract_meta_params()` to read these from variant changes, `_historical_scores_by_hash()` to load historical composite scores from JSONL indices, and `_apply_focus_strategy()` to reorder the candidate pool by historical score variance when `focus_strategy="high_variance"`. Wired `min_improvement` into `_determine_status()` by mapping it to `champion_threshold`, with correct restoration after each run. Also fixed the champion replacement gate: the fallback `elif score > champion_score: keep` branch is now gated by `champion_threshold == 0.0` so `min_improvement > 0` correctly blocks marginal improvements. Updated `test_variant_filtering.py` to remove the `focus_strategy`/`min_improvement` variant from the "all-unrecognized" test case (now recognized keys per TR-F6).

### TESTS NEEDED
- Verify `research_v1_variance_focus.json` loads and is not filtered
- Verify `focus_strategy="high_variance"` reorders variants by variance
- Verify `min_improvement=0.05` prevents champion replacement for <5% gains
- Verify `focus_strategy="all"` and `min_improvement=0.0` default behavior unchanged

## Files To Stage
- research_loop.py
- tests/test_variant_filtering.py
- sprint_cycles/cycle_29_work.md

## Final Test Results
421/421 passed (non-integration suite; integration test `test_real_pipeline_produces_round_trips` skipped due to constrained hardware timeout risk. Added 9 new TR-F6 tests verifying focus_strategy and min_improvement: test_variance_focus_variant_config_loads, test_focus_strategy_recognized_keys_in_research_loop, test_extract_meta_params_default_values, test_extract_meta_params_from_variant, test_apply_focus_strategy_all_returns_unchanged, test_apply_focus_strategy_high_variance_reorders, test_min_improvement_blocks_marginal_gains, test_min_improvement_zero_accepts_any_improvement, test_focus_strategy_and_min_improvement_integration)

## Git Repo
yes

## Gate Type
tests

## Lint Results
ruff auto-fixed 2, ruff remaining 2 (pre-existing E402 on `from prepare` and `from regime_classifier` — same pattern throughout file, not in my diff), pyright in-scope 0 fixed (all errors on my new method signatures are the same `reportMissingTypeArgument` pattern as the entire 1800-line file), multi-file 4 fixed: added `[str, Any]` type args to bare `Dict` in `_extract_meta_params`, `_apply_focus_strategy`, and nested `_variance` — errors at lines 576, 666, 667, 701 resolved; 34 pre-existing errors remain (unchanged from before this cycle)
