# Dual-book manual / conviction trading (paper)

**Task:** TR-MANUAL-1  
**Status:** Phase A design + Phase B playable v1  
**Scope:** paper account only — never live money

## Product intent

WaldoTrader already runs an **algo book** (champion / live_executor / prune).
This feature adds a **manual / conviction book** beside it so a human can:

1. Add, reduce, or **force-hold** size on symbols the algo also tracks  
   without prune / strategy exits silently liquidating the conviction lot.
2. Trade **outside the algo universe** (manual-only symbols) without
   touching `research_loop` or scheduled research.

MCP tools and chat surfaces are **Phase C / optional** — not required for v1.

## Non-goals

- Replacing evolutionary research
- Live trading, PDT games, social/copy trading
- Full UI (CLI first)
- Requiring MCP for v1
- Rewriting `research_loop.py` / `scheduled_research.py`

## Dual book

| Book | Who opens/closes | Auto-exit / prune |
|------|------------------|-------------------|
| **algo** | research champion + `live_executor` | yes (normal risk + strategy) |
| **manual** | user via `manual_trade.py` | no when `no_auto_exit` is set |
| **mixed** | both have touched the symbol | no when `no_auto_exit` is set |

Broker open quantity remains **source of truth for fills**. Local state tracks
intent flags, tags, and last reason — not a second ledger of cash.

## Intent tags (v1 enum)

| Tag | Meaning |
|-----|---------|
| `discretionary` | Normal manual trade |
| `conviction_hold` | Hold preference; implies `no_auto_exit` until `release` |
| `algo_override` | Manual action on a symbol the algo also tracks (audit) |

Optional free-text `reason` is stored for audit / status only.

## State schema (`waldotrader_data/position_state.json`)

Extend the existing peaks file (single file keeps prune hooks simple):

```json
{
  "peaks": {
    "PYPL": 56.82
  },
  "updated": "2026-07-21T16:50:03.719112",
  "books": {
    "TSLA": {
      "book": "manual",
      "no_auto_exit": true,
      "tags": ["conviction_hold"],
      "manual_qty": 5.0,
      "reason_last": "earnings conviction",
      "updated_at": "2026-07-21T18:00:00"
    }
  }
}
```

### Per-symbol fields

| Field | Type | Notes |
|-------|------|--------|
| `book` | `algo` \| `manual` \| `mixed` | Classification for status filters |
| `no_auto_exit` | bool | When true, prune + strategy sells skip this symbol |
| `tags` | list[str] | From v1 enum above |
| `manual_qty` | float | Last known manual target / contribution (informational) |
| `reason_last` | str | Last human reason string |
| `updated_at` | ISO str | Last manual-book mutation |

`live_executor.save_position_state` **must preserve** the `books` key when
rewriting peaks.

## Commands (CLI — `manual_trade.py`)

```
python manual_trade.py buy  SYMBOL QTY [--tag TAG] [--reason "..."] [--dry-run]
python manual_trade.py sell SYMBOL QTY|ALL [--tag TAG] [--reason "..."] [--dry-run]
python manual_trade.py hold SYMBOL [--reason "..."] [--dry-run]
python manual_trade.py release SYMBOL [--dry-run]
python manual_trade.py status [--book algo|manual|all]
```

- **Dry-run:** print intended action; **no** broker order and **no** state write.
- **Paper only:** uses `AlpacaPaperClient` (`paper=True`). Live credentials path rejected.
- Mutating commands emit structured events (`MANUAL_*`) when available.

## Prune / auto-exit interaction

1. `_prune_check` still computes risk flags as today.
2. Before submit, `live_executor` filters **all** auto sell sources
   (prune + champion + off-family strategy exits) through
   `trading.manual_book.filter_auto_exit_signals`.
3. Skipped symbols log:  
   `[MANUAL-HOLD] skipped auto-exit SYM`  
   and never fail silently.
4. Explicit user `--liquidate` **overrides** holds (operator emergency exit).
5. `manual release SYMBOL` clears `no_auto_exit` so the algo may manage again.

## Risk policy (v1)

| Knob | Default | Where |
|------|---------|--------|
| `manual_book_max_pct` | 25 | `config/strategies.json` → `risk_management` |
| Paper-only | always | client + CLI guard |
| Gate-4 soft “new buys blocked” | still applies to algo buys | manual path may document `--force-manual` later (default off; **not in Phase B**) |

Manual buys that would push estimated manual-book market value above
`manual_book_max_pct` of portfolio equity are rejected (unless dry-run preview
of the rejection).

## Files

| Path | Role |
|------|------|
| `docs/dual-book.md` | This design note |
| `trading/manual_book.py` | Schema helpers, hold/release, filter, order API |
| `manual_trade.py` | CLI entry |
| `live_executor.py` | Preserve `books`; honor `no_auto_exit` on auto sells |
| `tests/test_manual_book.py` | Schema, prune block, dry-run order |
| `config/strategies.json` | `manual_book_max_pct` |

## Acceptance map (Phase B)

1. Design note matches schema — this file.  
2. CLI dry-run places no orders.  
3. Paper buy/sell (mocked in tests) updates state + audit path.  
4. `no_auto_exit` blocks `_prune_check` / auto-exit path (tested).  
5. Manual-only symbol works without research_loop changes.  
6. `research_loop` / `scheduled_research` untouched.  
7. No secrets; paper-only documented in README blurb.

## Phase C (out of scope unless asked)

- `broker_mcp` tools mirroring CLI  
- WaldoAI chat surface  
