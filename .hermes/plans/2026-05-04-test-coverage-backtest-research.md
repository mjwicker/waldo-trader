# Plan: WaldoTrader – Backtest Engine + Research Loop Test Coverage

**Date**: 2026-05-04  
**Goal**: Add meaningful, fast, automated test coverage for the core trading backtesting engine and the autonomous research loop (the "autoresearch agent" for trading strategies).  
**Constraint**: Must follow the new mandatory **Sprint Close Gate** — tests must be written and passing *before* any Changelog, README, or roadmap updates.

## Context & Motivation

- Current tests (`tests/test_trade_log.py`) only cover the logging/agent interface layer.
- The real heart of the system (`backtest.py`, `research_loop.py`, `experiment_runner.py`, strategies) has **zero** test coverage.
- The `slow` marker exists in `pyproject.toml` but is unused.
- Recent commits added comprehensive trade logging and research infrastructure, but without tests these pieces are fragile.

## High-Level Plan (Gate-Enforced)

All work will be done with **tests first**:
1. Write tests (or expand existing ones) for the most critical paths.
2. Make tests pass.
3. Only then consider any documentation or planning file updates.

## Tasks (Assigned to Subagent)

### Task 1: Core Backtest Engine Tests (Fast Unit/Integration)
**File**: `tests/test_backtest.py` (new)

**Scope**:
- Test `Backtester` with small synthetic + real small yfinance slices (fast mode).
- Verify:
  - Correct signal generation → trade lifecycle
  - PnL, win rate, profit factor, max drawdown calculations
  - Equity curve integrity
  - `dry_run=True` path (no external network)
  - Strategy interface contract (`MeanReversionStrategy`, `MomentumStrategy`)

**Test Count Target**: 8–12 tests  
**Marker**: Most should be fast (use small date ranges). One or two can use the `slow` marker for fuller backtests.

**Acceptance**:
- `pytest tests/test_backtest.py -q` passes in < 30 seconds (fast tier).

---

### Task 2: Research Loop Smoke Tests
**File**: `tests/test_research_loop.py` (new)

**Scope**:
- Smoke test the `ResearchLoop` class:
  - Variant loading (`_load_variants`)
  - Market data loading (small ticker set)
  - Single iteration run with timeout
  - Status determination (`_determine_status`)
  - Champion loading / update logic (mocked)

**Key Constraints**:
- Must be *fast* (< 60s total) — use very small `runs=2` and limited tickers.
- Mock or use tiny local data where possible.
- Exercise the real `_run_real_backtest` path when feasible.

**Test Count Target**: 5–7 tests

**Acceptance**:
- `pytest tests/test_research_loop.py -q --tb=short` passes cleanly.
- One test should use the `slow` marker for a real (but short) research iteration.

---

### Task 3: Strengthen Existing Trade Log Tests (if needed)
- Add 1–2 additional edge-case tests to `tests/test_trade_log.py` discovered while building the backtest integration (e.g., portfolio summary with mixed hold types).

---

### Task 4: Final Verification (Gate Compliance)
- Run full test suite: `uv run python -m pytest -q`
- Confirm speed: fast tier < 30s, slow tier optional.
- Update only the plan file or sprint.md **after** all tests are green (do not touch README or Changelog yet).

## Success Criteria

- At least **12–15 total new or significantly improved tests** across backtesting and research loop.
- All new tests are deterministic and run in CI-friendly time.
- The `slow` marker is now actually used for at least one integration path.
- No regressions in existing `test_trade_log.py` tests.

## Subagent Instructions (for delegation)

**Role**: leaf  
**Toolsets**: terminal, file  
**Context**:  
- Work **only** inside `/home/michaelwicker/Documents/Waldo/WaldoTrader`
- Follow the plan above strictly (tests first, docs last).
- Use `uv run python -m pytest` (respect the project's pyproject.toml).
- When a test is added, immediately verify it passes before moving to the next task.
- Do not modify any non-test files except when strictly necessary for testability (document why).
- After completing Tasks 1–3, run the full verification step (Task 4).
- Report back with:
  - List of new test files and test counts
  - Pass/fail summary
  - Any blockers or suggestions for the next sprint

This plan itself can be updated **only** after tests are green.