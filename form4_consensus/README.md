# Form-4 consensus filter (TR-FORM4-1) — Phase 1

**Paper-only side lane.** Multi-scout **k-of-n** consensus over SEC Form 4 *style*
insider-transaction signals. Orthogonal to `research_loop` / evo champion path
(same posture as Broker MCP: side lane, not live buy wiring).

**Not investment advice.** Research sandbox only.

## Design choice

| Setting | Default | Why |
|---------|---------|-----|
| `enabled` | **`False`** | Opt-in; zero effect on existing paper/live paths until flipped |
| `k` / `n` | **3-of-5** | subjects.md “3/5 scouts must agree”; five deterministic scouts, no LLM |
| `paper_only` | **`True`** (hard) | Config raises if set False in Phase 1 |

Scouts (stable order):

1. `purchase_scout` — open-market purchase present  
2. `size_scout` — purchase notional ≥ `min_transaction_value`  
3. `role_scout` — officer or 10% owner among buyers  
4. `cluster_scout` — ≥2 distinct buyers in `cluster_window_days`  
5. `non_plan_scout` — at least one non-10b5-1 (discretionary) purchase  

## How to enable (paper path only)

```python
from form4_consensus import (
    Form4ConsensusConfig,
    filter_universe,
    load_filings_from_path,
)

filings = load_filings_from_path("form4_consensus/fixtures/sample_filings.json")
cfg = Form4ConsensusConfig(enabled=True)  # still paper_only=True
result = filter_universe(["AAPL", "MSFT", "GOOG", "NVDA", "AMZN", "XYZ"], filings, cfg)
print(result.kept_symbols)   # consensus-approved only
print(result.dropped_symbols)
# Inspect audit trail:
for sym, dec in result.decisions.items():
    print(sym, dec.note, [(v.scout, v.yes) for v in dec.votes])
```

**Do not** import this from `live_executor.py` buy paths until paper metrics exist
and Michael signs off (task acceptance rule 4).

## Data

Phase 1 uses **fixtures** (`fixtures/sample_filings.json`) and any caller-supplied
list of dicts via `parse_filings`. No live SEC EDGAR network client yet — a future
feed can emit the same JSON shape.

## Tests

```bash
cd WaldoTrader
venv/bin/python -m pytest tests/test_form4_consensus.py -q
```

## Scope honesty

Shipped: parse + 5 scouts + k-of-n math + `filter_universe` interface + fixtures +
unit tests + this README. **Not** shipped: live EDGAR pull, research_loop mutation
hooks, live_executor integration.
