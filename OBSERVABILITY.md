# WaldoTrader Observability

How to watch the plant — events, heartbeats, activity, and when to dig into cron stdout.

Ops traffic stays **inside this project**. the maintainer wiki log (private, not in this repo) is for agent/dev work only.

---

## Lanes (do not collapse them)

| Lane | Path | Role |
|------|------|------|
| **Events spine** | `logs/events.jsonl` | Machine-readable; one JSON object per line |
| **Activity** | `logs/activity.md` | Human newest-first one-liners (executor / sweeps / rotation) |
| **Heartbeats** | `logs/heartbeats/<job>.json` | Last run marker per cron job |
| **Stdout dumps** | `logs/executor_*.log`, `scheduled_*.log`, … | Full verbose trace (cron redirects) |
| **Lifecycle seal** | `waldotrader_data/audit/audit.jsonl` | HMAC-chained sparse events (promote / trade) — not the ops bus |
| **Trade history** | trade log CSV via `trading/trade_log.py` | Position memory, not job health |
| **Lab artifacts** | `results/*.json`, `logs/cycle_*.json` | Backtest and research cycle detail |
| **Perf forensics** | `docs/performance-logging-baseline.md` · `trade_profile` · `scripts/audit_trade_profile.py` | High-trade / bounce / partial audits (TR-PERF-LOG) |

All under `logs/` are **gitignored** (runtime). This file is tracked.

---

## Debug order

1. **`logs/events.jsonl`** — filter by `corr_id`, `job`, `severity`, or `event_code`
2. **`logs/heartbeats/`** — is the job still firing?
3. **`logs/activity.md`** — human summary of the day
4. **Matching stdout log** — full traceback for that date / phase
5. **`logs/cycle_*.json`** or `results/` — research detail

```bash
# Recent errors
python3 -c "
import json
from pathlib import Path
for line in Path('logs/events.jsonl').read_text().splitlines()[-200:]:
    r=json.loads(line)
    if r.get('severity') in ('ERROR','CRITICAL','WARN'):
        print(r.get('ts'), r.get('event_code'), r.get('job'), r.get('message','')[:80])
"

# Heartbeats
ls -la logs/heartbeats/
```

---

## Event schema

Required: `ts`, `job`, `severity`, `event_code`, `message`  
Optional: `phase`, `host`, `champion`, `symbol`, `run_id`, `duration_ms`, `metrics`, `error_class`, `corr_id`, `op`

Severities: `DEBUG` | `INFO` | `WARN` | `ERROR` | `CRITICAL`

Emit via:

```python
from logging_utils import emit_event, job_context, write_heartbeat

emit_event("BROKER_API_ERROR", job="executor", severity="ERROR",
           message="get_account failed", error_class="APIError")

with job_context("executor", phase="close") as ctx:
    ...  # emits JOB_START / JOB_END or JOB_FAIL; heartbeat on success
```

**Contract:** `emit_event` never raises (trading paths must not die on log I/O).

---

## Event code catalog

**Alarm class** (T-ALARM-1, added 2026-07-26): generalizes the `HARD | SOFT | ignored`
vocabulary `preflight.py` already defines for Gate 4 (`_GATE4_HARD_CODES`,
`_GATE4_ALERT_CODES`) — class is defined by required response, not by log severity. `HARD` =
full-stop/urgent; `SOFT` = worth recording, not worth interrupting anyone for on its own;
`ignored` = routine, not an alert regardless of severity. Codes already covered by
`preflight.py`'s own lists are authoritative (`BROKER_AUTH_FAIL` is the one HARD code today);
the rest are this doc's judgment call, not a formally enforced mapping — see
`logging-and-observability.md` §8 for why a single dominant code (`BT_CRASH`, 478 of 541
WARN events in this spine) shouldn't get a blanket "WARN notifies" rule.

| Family | Codes | Alarm class |
|--------|--------|--------|
| Job lifecycle | `JOB_START`, `JOB_END`, `JOB_FAIL`, `HEARTBEAT_OK` | `JOB_FAIL`: HARD (Gate 4) · rest: ignored |
| Broker | `BROKER_AUTH_FAIL`, `BROKER_TIMEOUT`, `BROKER_API_ERROR`, `BROKER_ORDER_OK`, `BROKER_ORDER_REJECT` | `BROKER_AUTH_FAIL`: HARD (Gate 4) · `TIMEOUT`/`API_ERROR`/`ORDER_REJECT`: SOFT · `ORDER_OK`: ignored |
| Executor | `EXEC_NO_CHAMPION`, `EXEC_ZERO_SIGNALS`, `EXEC_ORPHAN`, `EXEC_PRUNE`, `EXEC_PHASE_SUMMARY` | `PHASE_SUMMARY`: ignored · rest: SOFT |
| Data | `DATA_STALE`, `DATA_EMPTY_BARS`, `UNIVERSE_SIZE`, `MARKET_DATA_FAIL`, `MARKET_DATA_RETRY`, `MARKET_DATA_STALE_FALLBACK` | `DATA_STALE`/`DATA_EMPTY_BARS`/`MARKET_DATA_FAIL`: SOFT · `UNIVERSE_SIZE`/`MARKET_DATA_RETRY`/`STALE_FALLBACK`: ignored (retry-in-progress / informational) |
| Doctor (soft) | `SOFT_ZERO_SIGNAL_STREAK`, `SOFT_HIGH_CRASH_RATE`, `SOFT_STALE_CHAMPION`, `SOFT_POSITION_DRAWDOWN`, `SOFT_JOB_UNFINISHED` | SOFT (`SOFT_HIGH_CRASH_RATE` confirmed via Gate 4's own `_GATE4_ALERT_CODES`; rest follow the same "soft" naming intent; `SOFT_JOB_UNFINISHED` is the unfinished-research alarm, emitted by health_check at severity WARN) |
| Backtest / research | `BT_RUN_END`, `BT_CRASH`, `BT_DEGENERATE`, `BT_TIMEOUT`, `SWEEP_SUMMARY`, `PROMOTE_OK`, `PROMOTE_SKIP` | `BT_CRASH`/`BT_DEGENERATE`/`BT_TIMEOUT`: SOFT (expected during exploratory sweeps — do not wire to urgent) · rest: ignored |
| Control | `PREFLIGHT_OK`, `PREFLIGHT_FAIL`, `CRON_MISSED`, `SYNC_CONFLICT` | `PREFLIGHT_FAIL`: SOFT (Gate 4) · `CRON_MISSED`/`SYNC_CONFLICT`: SOFT · `PREFLIGHT_OK`: ignored |
| Soft fail | `SOFT_ZERO_SIGNAL_STREAK`, `SOFT_HIGH_CRASH_RATE`, `SOFT_STALE_CHAMPION`, `SOFT_JOB_UNFINISHED` | SOFT (same codes as Doctor row above) |

Unknown codes still write (one-time console warning). Prefer extending this table deliberately.

---

## Who emits what

| Job / module | Key events |
|--------------|------------|
| `live_executor` | job wrap, preflight (via preflight), zero signals, orphans, phase summary |
| `alpaca_client` | all API failures + order ok/reject |
| `research_loop` | `SWEEP_SUMMARY`, `BT_CRASH` / `BT_TIMEOUT` / `BT_DEGENERATE` |
| `scheduled_research` | job wrap, phase notes, promote ok/skip |
| `preflight` | `PREFLIGHT_OK` / `PREFLIGHT_FAIL` |
| `weekly_rotation` | job wrap + rotation summary |
| `screener` / `trend_finder` | job wrap + `UNIVERSE_SIZE` |

---

## Preflight gate 4

Reads **both** `events.jsonl` and `activity.md` for the last 3 days:

- Events: `severity` ERROR/CRITICAL, hard codes (`BROKER_AUTH_FAIL`, `JOB_FAIL`, …), or `SWEEP_SUMMARY` with `metrics.status == ALERT`
- Activity: header `status: ALERT` or body `[ALERT]` tags
- Ignores `job=preflight` / `PREFLIGHT_*` (no self-latch) and smoke/test jobs

---

## Stdout retention

Keep daily cron logs for ~30 days; they are the deep trace when an event only has `error_class` + short message. Prefer not dumping full tracebacks into `events.jsonl`.

---

## Phase 2 (shipped)

### health_check (doctor CLI)

```bash
python scripts/health_check.py
python scripts/health_check.py --json
python scripts/health_check.py --no-emit
```

Exit: `0` OK · `1` WARN · `2` FAIL

**Conservative thresholds (locked):**

| Check | WARN | FAIL |
|-------|------|------|
| Executor heartbeat | >36h | >3 days |
| Research heartbeat | >10d | >16d |
| Zero-signal streak | 5 | 10 |
| Sweep crash rate | >40% | >70% |
| Champion age | >28d | >60d |
| Sync-conflict files | present | — |

Findings emit as **WARN** severity (job=`health_check`) so gate4 does not latch on the doctor.

### HMAC lifecycle audit

- Key: env `WALDO_TRADER_AUDIT_KEY` (hex/base64) **or** auto-created `waldotrader_data/audit/audit.key`
- Override data root: `WALDOTRADER_DATA_DIR`
- Writes: `TRADE_OPENED` / `TRADE_CLOSED` (live orders), `STRATEGY_PROMOTED` (champion write), `RESEARCH_CYCLE` (scheduled end)
- Never blocks paper trading if key missing (`AUDIT_SKIP` event)
- Helper: `security/lifecycle.py` → `try_append_lifecycle`

### Live trade_log

- `trading/live_record.record_live_order` after successful submit (executor + weekly_rotation)
- CSV: `data/trades.csv` (gitignored); dry-run skips
- Hold type inferred from reason/job (default Swing Trade; rotation → Position Build)

## Phase 3 (concept only — not implemented)

Flywheel: weekly ops brief, RCM failure-mode sheet, `/logs` skill cliffs, optional Command Center.

**Concept doc:** kept in the maintainer wiki (private, not in this repo).

Suggested slices when greenlit: **3a** rollup CLI → **3b** `/logs` skill → **3c** RCM sheet → **3d** Command Center (optional).

**Cross-project model (resume / audit other repos):**  
Documented in the maintainer wiki (private, not in this repo).

---

## Related

- `logging_utils.py` — `emit_event`, `job_context`, `write_heartbeat`, `prepend_activity_log`
- `security/audit.py` / `security/lifecycle.py` — integrity chain (sparse)
- `scripts/health_check.py` — Phase 2 doctor
- `TRADE_LOGGING.md` — trade record schema
- Wiki changelog: observability entries
- Maintainer wiki (private, not in this repo): multi-project audit playbook
