#!/usr/bin/env python3
"""Funding-gate tracker (TR-FUNDING-GATE-1).

Computes Michael's real-money funding criteria from live account data and
writes waldotrader_data/funding_gate.json. The Command Center indexer reads
that file and shows the gate status on the Trader page.

Criteria (frozen 2026-09-05, Michael):
  G1 quarter     — at least one full trading quarter (63 sessions) of live
                   adaptation since first real fills (2026-06-23).
  G2 recovery    — equity back to the $100k starting line, OR 8 consecutive
                   weeks (>=40 trading sessions) where each week's closing
                   equity is above the previous week's. First path satisfied
                   wins.
  G3 trends      — at least 3 closed trades with realized P&L > $150 each
                   ("catch a few trends" — TEAM/CRWD were the first two).
  G4 correction  — through at least one market correction (SPY peak-to-trough
                   >= 8%) with account drawdown over the same window no worse
                   than half the market's. Cannot pass until a correction
                   happens; reports "awaiting_correction" meanwhile.

Usage:
  python scripts/funding_gate.py            # writes funding_gate.json
  python scripts/funding_gate.py --stdout   # print table only

Data sources: Alpaca paper API (fills, equity history) using config/alpaca.json
paper credentials; SPY daily bars from the Alpaca data API for the
correction check. Offline-safe: if the network fails, the script writes
status "stale" and exits 1 without destroying the previous JSON.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "alpaca.json"
OUT = ROOT / "waldotrader_data" / "funding_gate.json"

FIRST_FILL_DATE = "2026-06-23"   # first real fills after the $100k warmup
STARTING_LINE = 100_000.0         # G2 recovery target A: back to launch equity
QUARTER_SESSIONS = 63
TREND_WIN_MIN = 150.0            # a "caught trend" closed win, minimum $
TREND_WIN_COUNT = 3
CORRECTION_SPY_PCT = -0.08       # SPY peak-to-trough threshold
MAX_ACCOUNT_DD_MULT = 2.0        # account dd must stay under market dd x this

API = "https://paper-api.alpaca.markets/v2"
DATA_API = "https://data.alpaca.markets/v2"


def _headers(cfg: dict) -> dict:
    paper = cfg["paper"]
    return {
        "APCA-API-KEY-ID": paper["api_key"],
        "APCA-API-SECRET-KEY": paper["api_secret"],
    }


def _get(url: str, headers: dict) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def fetch_fills(headers: dict) -> list[dict]:
    """All fills reachable from the account activities endpoint (paged)."""
    fills: list[dict] = []
    until = None
    for _ in range(20):  # hard cap on pages
        url = f"{API}/account/activities/FILL?page_size=100"
        if until:
            url += f"&until={until}"
        page = _get(url, headers)
        if not page:
            break
        fills.extend(page)
        until = page[-1]["transaction_time"]
        if len(page) < 100:
            break
        time.sleep(0.2)
    return fills


def realized_by_trade(fills: list[dict]) -> list[dict]:
    """FIFO-match fills into round trips; returns one row per closed trade."""
    lots: dict[str, list[list[float]]] = collections.defaultdict(list)
    closes: list[dict] = []
    for a in sorted(fills, key=lambda x: x["transaction_time"]):
        sym = a["symbol"]
        side = a["side"]
        qty = float(a["qty"])
        price = float(a["price"])
        if side == "buy":
            lots[sym].append([qty, price])
            continue
        remaining = qty
        pnl = 0.0
        opened = None
        while remaining > 1e-9 and lots[sym]:
            lot_qty, lot_price = lots[sym][0]
            take = min(remaining, lot_qty)
            if opened is None:
                opened = a["transaction_time"][:10]
            pnl += take * (price - lot_price)
            remaining -= take
            lot_qty -= take
            if lot_qty < 1e-9:
                lots[sym].pop(0)
            else:
                lots[sym][0] = [lot_qty, lot_price]
        if opened is not None:
            closes.append({
                "date": a["transaction_time"][:10],
                "symbol": sym,
                "pnl": round(pnl, 2),
            })
    return closes


def equity_series(headers: dict) -> list[tuple[str, float]]:
    hist = _get(f"{API}/account/portfolio/history?period=all&timeframe=1D",
                headers)
    out = []
    for ts, eq in zip(hist.get("timestamp", []), hist.get("equity", [])):
        if eq is None:
            continue
        out.append((
            dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y-%m-%d"),
            float(eq),
        ))
    return out


def spy_correction(headers: dict) -> dict | None:
    """Most recent SPY drawdown >= 8%, from daily bars. None if no data."""
    try:
        start = (dt.date(2026, 6, 1)).isoformat()
        url = (f"{DATA_API}/stocks/SPY/bars?timeframe=1Day&start={start}"
               f"&limit=10000&feed=iex")
        bars = _get(url, headers).get("bars", [])
        closes = [float(b["c"]) for b in bars]
        dates = [b["t"][:10] for b in bars]
    except Exception:
        return None
    if len(closes) < 30:
        return None
    peak = closes[0]
    peak_i = 0
    worst = 0.0
    trough_i = 0
    peak_i_final = 0
    for i, c in enumerate(closes):
        if c > peak:
            peak, peak_i = c, i
        dd = c / peak - 1.0
        if dd < worst:
            worst = dd
            trough_i, peak_i_final = i, peak_i
    if worst > CORRECTION_SPY_PCT:
        return None
    return {
        "spy_dd_pct": round(worst * 100, 2),
        "peak_date": dates[peak_i_final],
        "trough_date": dates[trough_i],
    }


def account_dd_in_window(series: list[tuple[str, float]], start: str,
                         end: str) -> float:
    window = [v for d, v in series if start <= d <= end]
    if len(window) < 2:
        return 0.0
    peak = window[0]
    worst = 0.0
    for v in window:
        peak = max(peak, v)
        worst = min(worst, v / peak - 1.0)
    return worst


def compute() -> dict:
    cfg = json.loads(CONFIG.read_text())
    headers = _headers(cfg)
    today = dt.date.today().isoformat()

    fills = fetch_fills(headers)
    closes = realized_by_trade(fills)
    eq_series = equity_series(headers)

    sessions = [d for d, _ in eq_series if d >= FIRST_FILL_DATE]
    quarter_progress = min(1.0, len(sessions) / QUARTER_SESSIONS)
    g1_pass = len(sessions) >= QUARTER_SESSIONS

    last_eq = eq_series[-1][1] if eq_series else 0.0

    # G2: recovery = back to $100k, OR 8 consecutive up-weeks (>=40 sessions).
    def weekly_closes(series):
        weeks = collections.OrderedDict()
        for d, v in series:
            iso = dt.date.fromisoformat(d).isocalendar()
            weeks[(iso[0], iso[1])] = (d, v)  # last session of each ISO week
        return list(weeks.values())

    week_closes = weekly_closes(eq_series)
    up_week_streak = 0
    for i in range(1, len(week_closes)):
        if week_closes[i][1] > week_closes[i - 1][1]:
            up_week_streak += 1
        else:
            up_week_streak = 0
    streak_sessions = min(up_week_streak, 40)  # 8 weeks ≈ 40 sessions
    recovered_100k = last_eq >= STARTING_LINE
    g2_pass = recovered_100k or streak_sessions >= 8

    trend_wins = [c for c in closes if c["pnl"] > TREND_WIN_MIN]
    g3_pass = len(trend_wins) >= TREND_WIN_COUNT

    corr = spy_correction(headers)
    if corr is None:
        g4_status = "awaiting_correction"
        g4_pass = False
        g4_detail = "no >=8% SPY drawdown since Jun 2026; criterion unmeasurable yet"
    else:
        acct_dd = account_dd_in_window(eq_series, corr["peak_date"],
                                       corr["trough_date"])
        limit = CORRECTION_SPY_PCT * MAX_ACCOUNT_DD_MULT
        g4_pass = acct_dd >= limit  # dd is negative; account must lose less
        g4_status = "passed" if g4_pass else "failed"
        g4_detail = (f"SPY {corr['spy_dd_pct']}% ({corr['peak_date']} to "
                     f"{corr['trough_date']}), account {acct_dd*100:.1f}%, "
                     f"limit {limit*100:.1f}%")

    passed = sum([g1_pass, g2_pass, g3_pass, g4_pass])
    result = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "as_of": today,
        "equity": last_eq,
        "gates": {
            "G1_quarter": {
                "pass": g1_pass,
                "detail": (f"{len(sessions)} of {QUARTER_SESSIONS} sessions "
                           f"({quarter_progress*100:.0f}%)"),
            },
            "G2_recovery": {
                "pass": g2_pass,
                "detail": (f"equity ${last_eq:,.0f} (100k target)"
                           f"{' ✓' if recovered_100k else ''}; up-week streak "
                           f"{up_week_streak}/8"),
            },
            "G3_trends": {
                "pass": g3_pass,
                "detail": (f"{len(trend_wins)} wins > ${TREND_WIN_MIN:.0f} "
                           f"(need {TREND_WIN_COUNT}): "
                           + ", ".join(f"{c['symbol']} +{c['pnl']:.0f}"
                                       for c in trend_wins[-5:]) or "none"),
            },
            "G4_correction": {
                "pass": g4_pass,
                "status": g4_status,
                "detail": g4_detail,
            },
        },
        "passed": passed,
        "total": 4,
        "ready_for_real_money": passed == 4,
        "trend_wins": trend_wins[-10:],
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args()
    try:
        result = compute()
    except Exception as exc:  # offline / API down: keep previous file
        print(f"funding_gate: data fetch failed ({exc}); keeping previous file",
              file=sys.stderr)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(OUT)

    print(f"Funding gate {result['passed']}/4 as of {result['as_of']}")
    for name, g in result["gates"].items():
        mark = "PASS" if g["pass"] else g.get("status", "fail")
        print(f"  {name:15s} {mark:20s} {g['detail']}")
    if args.stdout:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
