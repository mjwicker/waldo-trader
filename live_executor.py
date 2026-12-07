#!/usr/bin/env python3
"""
WaldoTrader phased executor (supports multiple runs per day).

Loads the current champion config, classifies each symbol's market regime
(trending → momentum strategy, ranging → mean-reversion strategy), runs
signals against the price history, and submits paper orders to Alpaca.

Supports running at the **beginning** (open ~9:30), **middle** (~12:30), and **end**
(close ~16:50) of the trading day for better responsiveness to daily fluctuations.

Holiday handling: On holidays (detected via Alpaca clock), we still compute and
log the intended signals for performance/position monitoring (heartbeat continues),
but skip actual order submission. Use --force to override on holidays if needed.

Intended to be scheduled ~3x on weekdays via crontab (update your crontab; no auto-install yet like research):
  30 9 * * 1-5  cd $WALDO_TRADER_DIR && venv/bin/python live_executor.py --phase open
  30 12 * * 1-5 cd $WALDO_TRADER_DIR && venv/bin/python live_executor.py --phase mid
  50 16 * * 1-5 cd $WALDO_TRADER_DIR && venv/bin/python live_executor.py --phase close
  # Holidays: signals for monitoring are still computed and logged (see holiday handling below)

The daily_deploy_rate and strategy cooldowns (e.g. exit_cooldown_days) still govern
overall frequency to avoid violating holding/trade rules.

Usage:
    python live_executor.py --phase close
    python live_executor.py --phase open --dry-run
    python live_executor.py --force               # for after-hours or holiday override
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Enable faulthandler early for better segfault diagnostics (especially in cron runs)
faulthandler.enable()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parent
_RESULTS_DIR = _REPO / "results"
_CHAMPION_FILE = _RESULTS_DIR / "current_champion.json"
_LOG_DIR = _REPO / "logs"

_LOG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Imports from existing WaldoTrader modules
# ---------------------------------------------------------------------------
sys.path.insert(0, str(_REPO))

from alpaca_client import AlpacaPaperClient
from logging_utils import emit_event, job_context, prepend_activity_log
from portfolio.lifecycle import rank_buy_signals, resolve_sell_quantity
from portfolio.manager import PortfolioManager
from preflight import run_gates
from prepare import download_data, load_screened_tickers
from regime_classifier import (
    classify_candidates,
    strategy_family_for_regime,
)
from strategies.base import TradeSignal
from strategies.mean_reversion import MeanReversionStrategy
from strategies.meta import MetaStrategy
from strategies.meta_config import (
    meta_config_from_champion,
    normalize_meta_config,
)
from strategies.champion_generation import format_champion_ref
from strategies.meta_sizing import attach_portfolio, mark_to_market_equity
from strategies.momentum import MomentumStrategy
from trading_calendar import is_trading_day

# Cross-run peak tracking for live trailing stops (avg_entry alone is not enough).
_DATA_DIR = _REPO / "waldotrader_data"
_POSITION_STATE_FILE = _DATA_DIR / "position_state.json"

# ---------------------------------------------------------------------------
# PDT (Pattern Day Trader) compliance gate (T-TRADER-ENTRY-1, Part B)
# ---------------------------------------------------------------------------
# SEC rule: an account with equity under $25,000 is limited to 3 day trades
# (round-trip buy+sell of the same symbol on the same day) within any rolling
# 5-trading-day window; a 4th flags/restricts the account. Alpaca already
# tracks this per-account via ``daytrade_count`` — a live, broker-computed
# count of day trades in the trailing 5-trading-day window — so this gate
# reads that field (plus equity) straight off the real account object rather
# than re-deriving the rolling window itself.
_PDT_EQUITY_THRESHOLD = 25_000.0
_PDT_DAY_TRADE_LIMIT = 3  # a 4th day trade while under threshold is the violation


def pdt_gate_blocks_sell(account: dict) -> tuple[bool, str]:
    """Hard, read-only PDT check against the real Alpaca account object.

    Returns (blocked, reason). Blocks SELL orders (the leg that can complete
    a same-day round trip) once the account is under the $25K equity
    threshold and has already used up its 3 allowed day trades in the
    trailing 5-trading-day window — submitting further sells could complete
    a same-day round trip and trip the 4th-day-trade violation. Not aware of
    which specific position was opened intraday (no per-trade entry-date
    ledger exists yet), so this errs conservative: once the account is at
    the cap, it treats every sell as day-trade-risk until Alpaca's own
    rolling window rolls the account back under the limit — a hard,
    strategy-logic-cannot-override gate, not a scoring heuristic.

    Buys are never blocked here — a buy alone cannot complete a day trade.
    """
    if not isinstance(account, dict) or "error" in account:
        # Unknown account state — fail safe means do NOT claim clearance.
        # Callers should already have aborted on a failed account fetch
        # (see _run_executor), so this branch is defensive only.
        return True, "PDT gate: account state unavailable, blocking sell as a precaution"

    equity = float(account.get("equity") or account.get("portfolio_value") or 0.0)
    daytrade_count = int(account.get("daytrade_count") or 0)
    pdt_flagged = bool(account.get("pattern_day_trader"))

    if equity >= _PDT_EQUITY_THRESHOLD:
        return False, ""
    if daytrade_count >= _PDT_DAY_TRADE_LIMIT or pdt_flagged:
        return True, (
            f"PDT limit: equity=${equity:,.2f} < ${_PDT_EQUITY_THRESHOLD:,.0f}, "
            f"daytrade_count={daytrade_count} (limit {_PDT_DAY_TRADE_LIMIT}), "
            f"pattern_day_trader={pdt_flagged}"
        )
    return False, ""


# ---------------------------------------------------------------------------
# Champion loading
# ---------------------------------------------------------------------------

def format_champion_sharpe(sharpe: object) -> str:
    """Render champion Sharpe for logs. None/non-finite is not printed as 0.0."""
    if sharpe is None or isinstance(sharpe, bool):
        return "insufficient_data"
    if isinstance(sharpe, (int, float)):
        s = float(sharpe)
    elif isinstance(sharpe, str):
        try:
            s = float(sharpe)
        except ValueError:
            return "insufficient_data"
    else:
        return "insufficient_data"
    if not math.isfinite(s):
        return "insufficient_data"
    return f"{s:.3f}"


def load_champion() -> dict | None:
    """Return champion dict from current_champion.json, or None if missing/invalid."""
    if not _CHAMPION_FILE.exists():
        print("[ERROR] No champion file found. Run the research loop first.")
        emit_event(
            "EXEC_NO_CHAMPION",
            job="executor",
            severity="ERROR",
            message="No champion file found",
        )
        return None
    try:
        with _CHAMPION_FILE.open() as fh:
            return json.load(fh)
    except Exception as e:
        print(f"[ERROR] Could not read champion file: {e}")
        emit_event(
            "EXEC_NO_CHAMPION",
            job="executor",
            severity="ERROR",
            message=f"Could not read champion file: {e}",
            error_class=type(e).__name__,
        )
        return None


def champion_uses_meta(champion: dict) -> bool:
    """True when live path should run MetaStrategy.

    Opt-in via ``strategy: \"meta\"`` only — presence of a nested meta_config
    seed on a leaf champion does not flip the live path (avoids surprise).
    """
    if not isinstance(champion, dict):
        return False
    return str(champion.get("strategy") or "").lower() == "meta"


def build_strategy_from_champion(champion: dict):
    """Instantiate the live strategy for a champion dict.

    - strategy == \"meta\" or meta_config present → MetaStrategy (regime + C·σ + both leaves)
    - strategy == \"mean_reversion\" → MeanReversionStrategy(params)
    - else → MomentumStrategy(params)
    """
    if champion_uses_meta(champion):
        meta = meta_config_from_champion(champion)
        # Prefer explicit meta_config; fall back to wrap of leaf params.
        if isinstance(champion.get("meta_config"), dict):
            meta = normalize_meta_config(champion["meta_config"])
        # If leaf blocks empty, seed from champion.params for continuity.
        params = champion.get("params") or {}
        if params and not meta.get("momentum") and str(champion.get("strategy")) != "mean_reversion":
            meta["momentum"] = dict(params)
        if params and not meta.get("mean_reversion") and str(champion.get("strategy")) == "mean_reversion":
            meta["mean_reversion"] = dict(params)
        return MetaStrategy(normalize_meta_config(meta))

    params = champion.get("params") or {}
    if str(champion.get("strategy") or "") == "mean_reversion":
        return MeanReversionStrategy(params)
    return MomentumStrategy(params)


def hydrate_meta_leaves(
    meta_strategy: MetaStrategy,
    *,
    positions: dict[str, float],
    avg_entry: dict[str, float],
    peaks: dict[str, float],
    market_data: dict,
) -> dict[str, float]:
    """Hydrate MetaStrategy hub + both leaf strategies for stops/exits."""
    peaks = hydrate_strategy_exits(
        meta_strategy,
        positions=positions,
        avg_entry=avg_entry,
        peaks=peaks,
        market_data=market_data,
    )
    # Leaves own trailing/entry state for exit signals
    for leaf in (getattr(meta_strategy, "_momentum", None), getattr(meta_strategy, "_mean_rev", None)):
        if leaf is None:
            continue
        leaf.current_positions = dict(positions)
        peaks = hydrate_strategy_exits(
            leaf,
            positions=positions,
            avg_entry=avg_entry,
            peaks=peaks,
            market_data=market_data,
        )
    return peaks


# ---------------------------------------------------------------------------
# Data conversion
# ---------------------------------------------------------------------------

def held_symbols_missing_from_universe(
    held_symbols: list[str] | set[str] | dict,
    growth_tickers: list[str],
    stable_tickers: list[str],
) -> list[str]:
    """Return held symbols not in the screener universe (need extra download).

    Used so out-of-universe positions (orphans) still get market data and
    exit evaluation instead of being log-only skipped.
    """
    if isinstance(held_symbols, dict):
        held = list(held_symbols.keys())
    else:
        held = list(held_symbols)
    screened = set(growth_tickers) | set(stable_tickers)
    return sorted(s for s in held if s not in screened)


def dataframe_to_strategy_format(
    market_data: dict,
    entry_prices: dict[str, float] | None = None,
) -> dict:
    """Convert {symbol: DataFrame} → {symbol: {prices, volumes, bar_time, …}}.

    Optional ``entry_prices`` injects broker cost basis per symbol so mean-reversion
    (and any strategy that reads ``data["entry_price"]``) can evaluate stops on a
    fresh instance without backtest-style in-memory history.
    """
    entry_prices = entry_prices or {}
    result = {}
    for symbol, df in market_data.items():
        if df is None or df.empty:
            continue
        # DataFrame has columns: Close, Open, High, Low, Volume; index = Date
        close_col = next((c for c in df.columns if c.lower() == "close"), None)
        vol_col   = next((c for c in df.columns if c.lower() == "volume"), None)
        if close_col is None:
            continue
        prices  = df[close_col].dropna().tolist()
        volumes = df[vol_col].dropna().tolist() if vol_col else [1.0] * len(prices)
        bar_time = df.index[-1] if hasattr(df.index[-1], "to_pydatetime") else datetime.now()
        if hasattr(bar_time, "to_pydatetime"):
            bar_time = bar_time.to_pydatetime()
        row = {"prices": prices, "volumes": volumes, "bar_time": bar_time}
        if symbol in entry_prices and entry_prices[symbol] > 0:
            row["entry_price"] = float(entry_prices[symbol])
        result[symbol] = row
    return result


def avg_entry_from_positions(raw_positions: list) -> dict[str, float]:
    """Map symbol → broker avg_entry_price for open lots."""
    out: dict[str, float] = {}
    for p in raw_positions or []:
        sym = p.get("symbol")
        if not sym:
            continue
        try:
            avg = float(p.get("avg_entry_price") or 0)
        except (TypeError, ValueError):
            avg = 0.0
        if avg > 0:
            out[str(sym)] = avg
    return out


def last_close_from_market_data(market_data: dict, symbol: str) -> float | None:
    """Best-effort last close for a symbol DataFrame in raw_data."""
    df = market_data.get(symbol)
    if df is None or getattr(df, "empty", True):
        return None
    close_col = next((c for c in df.columns if str(c).lower() == "close"), None)
    if close_col is None:
        return None
    series = df[close_col].dropna()
    if series.empty:
        return None
    try:
        return float(series.iloc[-1])
    except (TypeError, ValueError, IndexError):
        return None


def load_position_state(path: Path = _POSITION_STATE_FILE) -> dict:
    """Load peak/entry state (+ dual-book metadata) across executor runs.

    ``books`` is the TR-MANUAL-1 dual-book map (manual / conviction holds).
    Peaks remain algo trail-stop state; books must survive peak rewrites.
    """
    if not path.exists():
        return {"peaks": {}, "books": {}}
    try:
        with path.open() as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {"peaks": {}, "books": {}}
        peaks = data.get("peaks") or {}
        if not isinstance(peaks, dict):
            peaks = {}
        books = data.get("books") or {}
        if not isinstance(books, dict):
            books = {}
        return {
            "peaks": {str(k): float(v) for k, v in peaks.items() if float(v) > 0},
            "books": books,
        }
    except Exception as exc:
        print(f"[WARN] could not read position_state.json: {exc}")
        return {"peaks": {}, "books": {}}


def save_position_state(
    peaks: dict[str, float],
    held_symbols: set[str] | list[str] | dict,
    path: Path = _POSITION_STATE_FILE,
) -> None:
    """Persist peaks for still-held symbols; drop peaks for fully exited names.

    Preserves the dual-book ``books`` key (TR-MANUAL-1) so peak updates never
    wipe manual/conviction hold flags.
    """
    if isinstance(held_symbols, dict):
        held = set(held_symbols.keys())
    else:
        held = set(held_symbols)
    cleaned = {
        sym: float(px)
        for sym, px in (peaks or {}).items()
        if sym in held and float(px) > 0
    }
    # Preserve books from existing file (manual CLI owns that map).
    books: dict = {}
    try:
        if path.exists():
            with path.open() as fh:
                prev = json.load(fh)
            if isinstance(prev, dict) and isinstance(prev.get("books"), dict):
                books = prev["books"]
    except Exception:
        books = {}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "peaks": cleaned,
            "books": books,
            "updated": datetime.now().isoformat(),
        }
        with path.open("w") as fh:
            json.dump(payload, fh, indent=2)
    except Exception as exc:
        print(f"[WARN] could not write position_state.json: {exc}")


def hydrate_strategy_exits(
    strategy,
    *,
    positions: dict[str, float],
    avg_entry: dict[str, float],
    peaks: dict[str, float],
    market_data: dict,
) -> dict[str, float]:
    """Seed a fresh strategy instance with broker cost basis + cross-run peaks.

    Momentum uses instance ``entry_prices`` / ``peak_prices``. Mean-reversion reads
    ``entry_price`` from market_data (injected separately via dataframe_to_strategy_format).

    Returns the updated peaks map (for symbols in this family) to persist after the run.
    """
    updated_peaks = dict(peaks)
    for sym, qty in (positions or {}).items():
        if qty <= 0:
            continue
        entry = avg_entry.get(sym)
        if entry is None or entry <= 0:
            continue
        last = last_close_from_market_data(market_data, sym)
        prior_peak = updated_peaks.get(sym)
        # Peak must never be below entry; track max of prior peak, entry, and last close.
        candidates = [entry]
        if prior_peak is not None and prior_peak > 0:
            candidates.append(float(prior_peak))
        if last is not None and last > 0:
            candidates.append(float(last))
        peak = max(candidates)
        updated_peaks[sym] = peak

        if hasattr(strategy, "entry_prices") and isinstance(strategy.entry_prices, dict):
            strategy.entry_prices[sym] = float(entry)
        if hasattr(strategy, "peak_prices") and isinstance(strategy.peak_prices, dict):
            strategy.peak_prices[sym] = float(peak)

    return updated_peaks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _refresh_command_center() -> None:
    """Run the Command Center indexer to keep state.json current after data changes."""
    indexer = _REPO.parent / "waldo-command-center" / "indexer.py"
    if not indexer.exists():
        print(f"[WARN] Command Center indexer not found at {indexer} — skipping state.json refresh")
        return
    try:
        result = subprocess.run(
            [sys.executable, str(indexer)],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            print("[INFO] Command Center state.json refreshed.")
        else:
            print(f"[WARN] indexer exited {result.returncode}: {result.stderr[:200]}")
    except Exception as e:
        print(f"[WARN] Command Center indexer failed (non-fatal): {e}")


def _snapshot_equity(dry_run: bool, client) -> None:
    """Equity snapshot + Command Center refresh — must run every phase, signals or
    not. 2026-07-02 fix: this used to live only after order submission, so a
    signal-less day (the common case) returned early and skipped it — silently
    freezing the live equity chart for as long as no trades fired, which turned
    out to be the entire week leading up to this fix.
    """
    if dry_run or client is None:
        return
    try:
        from fetch_live_equity import fetch_and_save
        fetch_and_save(period="all", client=client)
    except Exception as e:
        print(f"[WARN] fetch_live_equity failed (non-fatal): {e}")
    _refresh_command_center()


def main() -> int:
    parser = argparse.ArgumentParser(description="WaldoTrader phased live executor (open/mid/close)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute signals and print; skip order submission")
    parser.add_argument("--force", action="store_true",
                        help="Skip market-hours gate (use for manual after-close runs)")
    parser.add_argument("--phase", choices=["open", "mid", "close"], default="close",
                        help="Execution phase: 'open' (beginning of day), 'mid' (middle), 'close' (end of day / market close)")
    parser.add_argument("--liquidate", action="store_true",
                        help="Force-sell all open positions regardless of strategy signals. Ignores buy signals. Use to exit all positions manually.")
    args = parser.parse_args()

    with job_context("executor", phase=args.phase) as ctx:
        return _run_executor(args, ctx)


def _run_executor(args: argparse.Namespace, ctx) -> int:
    print(f"\n{'='*60}")
    print(f"WaldoTrader Live Executor — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    mode_label = "DRY RUN" if args.dry_run else "LIVE PAPER"
    if args.liquidate:
        mode_label += " [LIQUIDATE ALL]"
    print(f"Mode: {mode_label}  Phase: {args.phase.upper()}")
    print(f"corr_id: {ctx.corr_id}")
    print(f"{'='*60}\n")

    # ── 1. Preflight gates ───────────────────────────────────────────────
    print("Running preflight gates...")
    # For close phase we want to allow after-hours/holiday runs for monitoring,
    # so treat close phase like --force for the market hours gate.
    effective_skip_market = args.force or (args.phase == "close")
    preflight = run_gates(
        skip_market_hours=effective_skip_market,
        skip_alpaca=args.dry_run,
    )
    if preflight.reason:
        print(f"  {preflight.reason}")
    # Hard fail (Gate 4 hard codes, gates 1–3/5/6, paper-mode): full abort.
    # Soft Gate-4 alerts: continue so risk exits / prune still run; block buys later.
    if not preflight.exits_allowed and not args.dry_run:
        print("\n[ABORT] Preflight hard-fail. Use --force to skip market-hours gate.")
        ctx.ok = False
        ctx.metrics["error"] = "preflight failed"
        return 2
    new_buys_blocked = bool(preflight.new_buys_blocked)
    if new_buys_blocked and preflight.exits_allowed:
        print(
            "[PREFLIGHT] Soft alerts — new buys blocked; risk exits still allowed."
        )
        ctx.metrics["new_buys_blocked"] = True
        ctx.metrics["preflight_soft"] = True
    print()

    # ── 2. Load champion ────────────────────────────────────────────────
    champion = load_champion()
    if champion is None:
        ctx.ok = False
        ctx.metrics["error"] = "no champion"
        return 1

    strategy_name = champion.get("strategy", "momentum")
    params        = champion.get("params", {})
    champ_sharpe  = champion.get("sharpe", 0)
    champ_score   = champion.get("composite_score", 0)
    use_meta      = champion_uses_meta(champion)

    print(
        f"Champion: {format_champion_ref(champion, strategy_name)}  "
        f"score={champ_score:.4f}  "
        f"sharpe={format_champion_sharpe(champ_sharpe)}"
    )
    if use_meta:
        _mc = champion.get("meta_config") or {}
        print(
            f"  Mode: META (C·σ={_mc.get('deviation_sigma_mult', 2.0)}, "
            f"confidence_floor={_mc.get('confidence_floor', 0.5)}, "
            f"size_scale={_mc.get('size_scale', 1.0)}, "
            f"mr_clip={_mc.get('mr_cash_clip', 0.10)}, "
            f"mr_ticket={_mc.get('mr_min_ticket_frac', 0.05)})"
        )
    print(f"Params:   {params}\n")

    # ── 3. Connect to Alpaca first (live) so held symbols join the download ──
    # Held positions that fell out of the screener universe must still get bars
    # and exit evaluation (orphan policy — 2026-07-13).
    client: AlpacaPaperClient | None = None
    settled_cash = 0.0
    current_positions: dict[str, float] = {}
    market_open = True  # default for dry-run; real value set below for live
    prune_signals: list = []
    raw_positions: list = []

    if not args.dry_run:
        client = AlpacaPaperClient()
        if client.client is None:
            print("[ERROR] Could not connect to Alpaca. Use --dry-run to test offline.")
            return 1

        # Market guard - now always compute signals for monitoring on holidays.
        # We still fetch positions/buying_power, generate intended trades, log them,
        # but only submit orders if market is open (or --force).
        market_open = client.is_market_open()
        if not market_open:
            # Use trading calendar to distinguish holidays from after-hours
            now = datetime.now()
            is_holiday = not is_trading_day(now.date())
            reason = "holiday" if is_holiday else "after-hours/weekend"
            print(f"[INFO] Market is closed ({reason}). Computing signals for performance/position monitoring but will skip actual order submission (use --force to override).")

        account = client.get_account()
        if "error" in account:
            print(f"[ERROR] Could not fetch account: {account['error']}")
            return 1
        settled_cash = client.get_settled_cash()

        ok, raw_positions = client.try_get_positions()
        if not ok:
            print("[ERROR] Could not fetch positions (API failure). Aborting — will not trade blind.")
            return 1
        for p in raw_positions:
            current_positions[p["symbol"]] = float(p["qty"])

        portfolio_value = account.get("portfolio_value", 0.0)
        prune_signals = _prune_check(settled_cash, raw_positions, portfolio_value)
        if prune_signals:
            print(f"[PRUNE] {len(prune_signals)} position(s) flagged for forced exit — "
                  f"will be prepended to sell signals")
            emit_event(
                "EXEC_PRUNE",
                job="executor",
                severity="WARN",
                message=f"{len(prune_signals)} position(s) flagged for forced exit",
                phase=args.phase,
                corr_id=ctx.corr_id,
                metrics={"count": len(prune_signals),
                         "symbols": [s.symbol for s in prune_signals]},
            )

        print(f"Alpaca account: settled_cash=${settled_cash:,.2f}  "
              f"portfolio_value=${portfolio_value:,.2f}  "
              f"open positions={len(current_positions)}\n")
    else:
        settled_cash = 100_000.0   # simulated capital for dry-run display
        print(f"Dry-run: simulating ${settled_cash:,.0f} settled cash\n")

    # ── 4. Download / refresh market data (screener ∪ held symbols) ──────
    print("Loading market data...")
    growth_tickers, stable_tickers = load_screened_tickers()
    held_extra = held_symbols_missing_from_universe(
        current_positions, growth_tickers, stable_tickers
    )
    raw_data: dict = {}
    raw_data.update(download_data(growth_tickers))
    raw_data.update(download_data(stable_tickers))
    if held_extra:
        print(
            f"  Re-registering {len(held_extra)} out-of-universe held "
            f"position(s) for exit evaluation: {sorted(held_extra)}"
        )
        raw_data.update(download_data(held_extra))
        for sym in held_extra:
            if sym in raw_data and raw_data[sym] is not None and not getattr(raw_data[sym], "empty", False):
                print(
                    f"[INFO] re-registered out-of-universe position {sym} "
                    f"for exit evaluation"
                )
            else:
                print(
                    f"[ERROR] Orphan position {sym}: held but no market data "
                    f"returned — exit not evaluated."
                )
                emit_event(
                    "MARKET_DATA_FAIL",
                    job="executor",
                    severity="ERROR",
                    message=f"held {sym}: no bars after re-registration download",
                    symbol=sym,
                    phase=args.phase,
                    corr_id=ctx.corr_id,
                )
    print(f"  Loaded {len(raw_data)} symbols\n")

    # ── 5. Regime classification ─────────────────────────────────────────
    print("Classifying regimes...")
    regimes = classify_candidates(raw_data)
    momentum_data: dict = {}
    mean_rev_data: dict = {}
    for symbol, df in raw_data.items():
        regime = regimes.get(symbol, "ranging")
        family = strategy_family_for_regime(regime)
        if family == "momentum":
            momentum_data[symbol] = df
        else:
            mean_rev_data[symbol] = df
    print(f"  Trending (momentum):      {sorted(momentum_data.keys())}")
    print(f"  Ranging  (mean-reversion): {sorted(mean_rev_data.keys())}\n")

    # ── 6. Generate signals ───────────────────────────────────────────────────
    # Leaf mode: champion family entries + off-family stranded exits.
    # Meta mode (TR-4): MetaStrategy routes full book (momentum vs MR + C·σ).
    avg_entry = avg_entry_from_positions(raw_positions)
    position_state = load_position_state()
    peaks: dict[str, float] = dict(position_state.get("peaks") or {})
    off_sell_signals: list = []

    if use_meta:
        champ_data = {**momentum_data, **mean_rev_data}
        off_data: dict = {}
        champ_strategy = build_strategy_from_champion(champion)
        if not champ_data:
            print("[WARN] No market data for MetaStrategy — no signals this session.")
        champ_strategy.current_positions = dict(current_positions)
        peaks = hydrate_meta_leaves(
            champ_strategy,  # type: ignore[arg-type]
            positions=champ_strategy.current_positions,
            avg_entry=avg_entry,
            peaks=peaks,
            market_data=champ_data,
        )
        if champ_strategy.current_positions and avg_entry:
            for sym in sorted(champ_strategy.current_positions):
                if sym in avg_entry:
                    last = last_close_from_market_data(champ_data, sym)
                    last_s = f"{last:.2f}" if last is not None else "?"
                    print(
                        f"  [HYDRATE] {sym} entry={avg_entry[sym]:.2f} "
                        f"peak={peaks.get(sym, avg_entry[sym]):.2f} last={last_s}"
                    )
        orphans = [s for s in current_positions if s not in champ_data]
        held_missing_bars = list(orphans)
        for sym in orphans:
            print(
                f"[ERROR] Orphan position {sym}: not in meta dataset after "
                f"re-registration, exit not evaluated."
            )
            emit_event(
                "EXEC_ORPHAN",
                job="executor",
                severity="ERROR",
                message=f"orphan {sym}: exit not evaluated (held missing bars)",
                symbol=sym,
                phase=args.phase,
                corr_id=ctx.corr_id,
            )
        champ_fmt = (
            dataframe_to_strategy_format(champ_data, entry_prices=avg_entry)
            if champ_data
            else {}
        )
        if champ_fmt:
            _eq = None
            if not args.dry_run:
                try:
                    _eq = float(
                        account.get("equity")
                        or account.get("portfolio_value")
                        or 0.0
                    )
                except (TypeError, ValueError, NameError):
                    _eq = None
            if not _eq:
                _eq = mark_to_market_equity(
                    settled_cash, current_positions, champ_fmt
                )
            champ_fmt = attach_portfolio(champ_fmt, settled_cash, _eq)
        champ_signals: list = (
            champ_strategy.generate_signals(champ_fmt) if champ_fmt else []
        )
        if champ_signals:
            n_buy = sum(1 for s in champ_signals if s.action == "buy")
            n_sell = sum(1 for s in champ_signals if s.action == "sell")
            print(f"  MetaStrategy signals: {n_buy} buy / {n_sell} sell")
    else:
        if strategy_name == "mean_reversion":
            champ_strategy = MeanReversionStrategy(params)
            champ_data     = mean_rev_data
            off_data       = momentum_data
            OffStrategy    = MomentumStrategy
        else:
            champ_strategy = MomentumStrategy(params)
            champ_data     = momentum_data
            off_data       = mean_rev_data
            OffStrategy    = MeanReversionStrategy

        if not champ_data:
            print("[WARN] No symbols routed to champion family — checking off-family exits only.")

        champ_strategy.current_positions = {
            s: q for s, q in current_positions.items() if s in champ_data
        }

        peaks = hydrate_strategy_exits(
            champ_strategy,
            positions=champ_strategy.current_positions,
            avg_entry=avg_entry,
            peaks=peaks,
            market_data=champ_data,
        )
        if champ_strategy.current_positions and avg_entry:
            for sym in sorted(champ_strategy.current_positions):
                if sym in avg_entry:
                    last = last_close_from_market_data(champ_data, sym)
                    last_s = f"{last:.2f}" if last is not None else "?"
                    print(
                        f"  [HYDRATE] {sym} entry={avg_entry[sym]:.2f} "
                        f"peak={peaks.get(sym, avg_entry[sym]):.2f} last={last_s}"
                    )

        orphans = [
            s for s in current_positions if s not in champ_data and s not in off_data
        ]
        held_missing_bars = list(orphans)
        for sym in orphans:
            print(
                f"[ERROR] Orphan position {sym}: not in any family dataset after "
                f"re-registration, exit not evaluated."
            )
            emit_event(
                "EXEC_ORPHAN",
                job="executor",
                severity="ERROR",
                message=f"orphan {sym}: exit not evaluated (held missing bars)",
                symbol=sym,
                phase=args.phase,
                corr_id=ctx.corr_id,
            )

        champ_signals = (
            champ_strategy.generate_signals(
                dataframe_to_strategy_format(champ_data, entry_prices=avg_entry)
            )
            if champ_data
            else []
        )

        off_positions = {s: q for s, q in current_positions.items() if s in off_data}
        if off_positions and off_data:
            off_strategy = OffStrategy({})
            off_strategy.current_positions = off_positions
            peaks = hydrate_strategy_exits(
                off_strategy,
                positions=off_positions,
                avg_entry=avg_entry,
                peaks=peaks,
                market_data=off_data,
            )
            raw_off = off_strategy.generate_signals(
                dataframe_to_strategy_format(off_data, entry_prices=avg_entry)
            )
            off_sell_signals = [s for s in raw_off if s.action == "sell"]
            if off_sell_signals:
                print(f"  Off-family exits: {[s.symbol for s in off_sell_signals]}")

    # Persist peaks for still-held symbols (drops fully exited names)
    save_position_state(peaks, current_positions)

    # Entries: champion family only. Exits: both families + risk prune.
    # Prune signals lead so they take priority; dedup by symbol drops later duplicates.
    # Held symbols with no bars: block new buys this session (exits on bar-backed names still run).
    buy_signals  = [s for s in champ_signals if s.action == "buy"]
    if held_missing_bars and buy_signals:
        print(
            f"[ERROR] Blocking {len(buy_signals)} new buy(s) — held symbol(s) missing bars: "
            f"{sorted(held_missing_bars)}"
        )
        emit_event(
            "MARKET_DATA_FAIL",
            job="executor",
            severity="ERROR",
            message=(
                f"blocked new buys; held missing bars: {sorted(held_missing_bars)}"
            ),
            phase=args.phase,
            corr_id=ctx.corr_id,
            metrics={
                "held_missing": sorted(held_missing_bars),
                "blocked_buys": [s.symbol for s in buy_signals],
            },
        )
        buy_signals = []
    # Gate 4 soft arming: soft ops alerts block new buys only — never risk exits.
    # (Hard preflight already aborted above; preflight.py already emitted the soft event.)
    if new_buys_blocked and buy_signals:
        print(
            f"[PREFLIGHT] Blocking {len(buy_signals)} new buy(s) — soft Gate-4 alerts active"
        )
        buy_signals = []
    _raw_sells   = prune_signals + [s for s in champ_signals if s.action == "sell"] + off_sell_signals
    _seen_sells: set[str] = set()
    sell_signals = []
    for _s in _raw_sells:
        if _s.symbol not in _seen_sells:
            sell_signals.append(_s)
            _seen_sells.add(_s.symbol)

    # TR-MANUAL-1: dual-book conviction holds block prune + strategy auto-exits.
    # Explicit --liquidate below overrides holds (operator emergency exit).
    if not args.liquidate and sell_signals:
        try:
            from trading.manual_book import (
                filter_auto_exit_signals,
                log_manual_hold_skips,
                symbols_with_no_auto_exit,
            )
            _held_manual = symbols_with_no_auto_exit()
            if _held_manual:
                sell_signals, _skipped_holds = filter_auto_exit_signals(
                    sell_signals, _held_manual
                )
                if _skipped_holds:
                    _skipped_syms = log_manual_hold_skips(_skipped_holds)
                    emit_event(
                        "MANUAL_HOLD_SKIP",
                        job="executor",
                        severity="INFO",
                        message=(
                            f"skipped auto-exit for {len(_skipped_syms)} "
                            f"no_auto_exit symbol(s)"
                        ),
                        phase=args.phase,
                        corr_id=ctx.corr_id,
                        metrics={"symbols": _skipped_syms},
                    )
        except Exception as _mb_exc:
            print(f"[WARN] manual-book filter failed (non-fatal): {_mb_exc}")

    if args.liquidate:
        # Override all signals: force-sell every open position at current market price.
        # Intentionally ignores no_auto_exit — operator emergency path.
        all_symbols = {**dataframe_to_strategy_format(raw_data)}
        liquidate_signals = []
        for sym, qty in current_positions.items():
            price = all_symbols[sym]["prices"][-1] if sym in all_symbols else 0.0
            liquidate_signals.append(TradeSignal(
                symbol=sym, action="sell", quantity=qty, price=price,
                reason="--liquidate flag: force-exit all positions",
                timestamp=datetime.now(),
            ))
        buy_signals  = []
        sell_signals = liquidate_signals
        print(f"[LIQUIDATE] Overriding signals — force-selling {len(liquidate_signals)} position(s): "
              f"{[s.symbol for s in liquidate_signals]}")

    # ── 6b. Rank all buy signals (no one-buy-per-session cap) ──────────────
    # Cash-floor sizing splits deployable cash across every buy this session.
    # Mid/close re-run meta on the full universe + all live holdings for exits.
    _trend_scores: dict[str, float] = {}
    _trend_file = _REPO / "waldotrader_data" / "trend_candidates.json"
    if _trend_file.exists():
        try:
            with _trend_file.open() as _tf:
                _td = json.load(_tf)
            for _c in _td.get("candidates", []):
                _trend_scores[_c["symbol"]] = float(_c.get("score", 0.0))
        except Exception as _e:
            print(f"[WARN] Could not load trend scores for buy ranking: {_e}")

    if buy_signals:
        buy_signals = rank_buy_signals(buy_signals, _trend_scores)
        if len(buy_signals) > 1:
            print(
                f"  Multi-buy session: {len(buy_signals)} candidates "
                f"(ranked by trend; sized from cash-floor deployable pool)"
            )

    # Sells first so same-session exits can free cash before buys are sized.
    signals = sell_signals + buy_signals

    print(f"Signals generated: {len(buy_signals)} buy / {len(sell_signals)} sell")
    for sig in signals:
        print(f"  {sig.action.upper():4s}  {sig.symbol:6s}  @{sig.price:.2f}  — {sig.reason}")
    print()

    # Portfolio equity for cash-floor deployable (zero-signal path needs this too).
    pm = PortfolioManager()
    portfolio_value = float(settled_cash)
    if not args.dry_run and client is not None:
        try:
            _acct = client.get_account()
            if "error" not in _acct:
                portfolio_value = float(
                    _acct.get("portfolio_value") or _acct.get("equity") or settled_cash
                )
        except Exception:
            pass
    cash_before = float(settled_cash)
    deployable_start = float(pm.deployable_cash(cash_before, portfolio_value))

    if not signals:
        print("No signals today. Nothing to submit.")
        emit_event(
            "EXEC_ZERO_SIGNALS",
            job="executor",
            severity="INFO",
            message=f"zero signals phase={args.phase} strategy={strategy_name}",
            phase=args.phase,
            champion=strategy_name,
            corr_id=ctx.corr_id,
            metrics={"n_buy": 0, "n_sell": 0, "n_orders": 0},
        )
        zero_metrics = {
            "n_buy": 0,
            "n_sell": 0,
            "n_buy_signals": 0,
            "n_sell_signals": 0,
            "n_orders": 0,
            "n_skipped": 0,
            "skip_reasons": {},
            "settled_cash": cash_before,
            "deployable_cash": deployable_start,
            "cash_before": cash_before,
            "cash_after": cash_before,
            "dry_run": args.dry_run,
        }
        emit_event(
            "EXEC_PHASE_SUMMARY",
            job="executor",
            severity="INFO",
            message=f"{args.phase} {strategy_name} 0B/0S → 0 orders",
            phase=args.phase,
            champion=strategy_name,
            corr_id=ctx.corr_id,
            metrics=zero_metrics,
        )
        ctx.metrics.update({"n_buy": 0, "n_sell": 0, "n_orders": 0})
        _append_log(strategy_name, params, signals, settled_cash, dry_run=args.dry_run, phase=args.phase)
        _snapshot_equity(args.dry_run, client)
        return 0

    # ── 7. Size and submit orders (sells first; multi-buy cash-floor) ─────
    orders_submitted = []
    orders_skipped   = []

    working_cash = float(settled_cash)
    should_submit = not args.dry_run and (market_open or args.force)

    def _submit(sig, qty: float, held_at_submit: float | None = None) -> bool:
        """Submit or dry-run one order. Returns True if counted as filled/accepted."""
        nonlocal working_cash
        print(
            f"  {'[DRY RUN] ' if args.dry_run else ''}"
            f"{'BUY' if sig.action == 'buy' else 'SELL'} "
            f"{qty:.4f} {sig.symbol} @ ~{sig.price:.2f}"
        )
        if args.dry_run:
            orders_submitted.append(
                {
                    "symbol": sig.symbol,
                    "side": sig.action,
                    "qty": qty,
                    "status": "dry_run",
                    "held_qty": held_at_submit,
                }
            )
            return True
        if not should_submit:
            reason = "holiday" if not market_open else "after-hours"
            print(f"    [SKIP - {reason}] Market closed - monitoring only, no order submitted")
            orders_skipped.append((sig.symbol, f"market closed ({reason})"))
            return False
        assert client is not None
        # PDT hard gate (T-TRADER-ENTRY-1, Part B) — sell-side only, checked
        # right before submission so no strategy/signal-ranking path upstream
        # can bypass it. See pdt_gate_blocks_sell docstring for why sells
        # (not buys) are the gated leg.
        if sig.action == "sell":
            blocked, pdt_reason = pdt_gate_blocks_sell(account)
            if blocked:
                print(f"    [BLOCKED - PDT] {pdt_reason}")
                emit_event(
                    "PDT_LIMIT_WARNING",
                    job="executor",
                    severity="WARN",
                    message=pdt_reason,
                    symbol=sig.symbol,
                    phase=args.phase,
                    corr_id=ctx.corr_id,
                    metrics={
                        "equity": account.get("equity") if isinstance(account, dict) else None,
                        "daytrade_count": account.get("daytrade_count") if isinstance(account, dict) else None,
                        "pattern_day_trader": account.get("pattern_day_trader") if isinstance(account, dict) else None,
                    },
                )
                orders_skipped.append((sig.symbol, pdt_reason))
                return False
        result = client.submit_order(sig.symbol, qty, sig.action)
        if "error" in result:
            print(f"    [ERROR] {result['error']}")
            orders_skipped.append((sig.symbol, result["error"]))
            return False
        print(f"    Order {result['order_id']} submitted — status={result['status']}")
        orders_submitted.append(result)
        try:
            from trading.live_record import record_live_order
            record_live_order(
                side=sig.action,
                symbol=sig.symbol,
                qty=qty,
                price=float(sig.price or 0),
                reason=getattr(sig, "reason", "") or "",
                strategy=strategy_name,
                order_id=str(result.get("order_id", "")),
                job="executor",
                dry_run=False,
                held_qty=held_at_submit,
                phase=args.phase,
            )
        except Exception as rec_exc:
            print(f"    [WARN] live_record failed (non-fatal): {rec_exc}")
        return True

    # Pass 1 — sells (free cash / reduce risk before buys)
    for sig in sell_signals:
        held = current_positions.get(sig.symbol, 0.0)
        qty = resolve_sell_quantity(sig.quantity, held)
        if qty <= 0:
            orders_skipped.append((sig.symbol, "no position to sell"))
            continue
        notional = float(qty) * float(sig.price or 0)
        if _submit(sig, qty, held_at_submit=float(held)):
            working_cash += notional
            current_positions[sig.symbol] = max(
                0.0, float(held) - float(qty)
            )

    # Pass 2 — multi-buy: equal split of post-sell deployable (cash floor)
    n_buy = len(buy_signals)
    deployable = pm.deployable_cash(working_cash, portfolio_value)
    print(
        f"Cash-floor sizing: settled/working=${working_cash:,.2f} equity≈${portfolio_value:,.2f} "
        f"deployable=${deployable:,.2f} across {n_buy} buy signal(s)"
    )

    pre_sized = [
        s for s in buy_signals
        if getattr(s, "qty_is_shares", False) and float(s.quantity or 0) > 0
    ]
    leftover_buys = [s for s in buy_signals if s not in pre_sized]

    if pre_sized:
        print(
            f"  Family-clip buys: {len(pre_sized)} pre-sized share lots "
            f"(MR 5% ticket / n=1; momentum may spend the cash floor)"
        )
        for sig in pre_sized:
            qty = float(sig.quantity)
            price = float(sig.price or 0)
            notional = qty * price
            if price <= 0 or notional <= 0:
                orders_skipped.append((sig.symbol, "qty too small / cash floor"))
                continue
            if notional > working_cash + 1e-9:
                orders_skipped.append((sig.symbol, "insufficient cash after prior fills"))
                continue
            if _submit(sig, qty, held_at_submit=None):
                working_cash = max(0.0, working_cash - notional)

    if leftover_buys and not pm.can_trade(working_cash, portfolio_value):
        print(
            f"[SKIP] Deployable ${deployable:,.2f} below min trade — no new leftover buys."
        )
        for sig in leftover_buys:
            orders_skipped.append((sig.symbol, "cash floor / min trade"))
    elif leftover_buys:
        n_left = len(leftover_buys)
        deployable = pm.deployable_cash(working_cash, portfolio_value)
        dollars_each = deployable / n_left
        max_frac = float(
            pm.config["global_rules"].get("max_buy_fraction_of_deployable", 1.0)
        )
        max_frac = min(max(max_frac, 0.0), 1.0)
        if max_frac > 0:
            dollars_each = min(dollars_each, deployable * max_frac)
        print(f"  Equal-split budget: ${dollars_each:,.2f} per buy signal")
        for sig in leftover_buys:
            fractionable = client.is_fractionable(sig.symbol) if client else True
            room = pm.deployable_cash(working_cash, portfolio_value)
            spend = min(dollars_each, room)
            qty = pm.shares_for_dollars(spend, float(sig.price or 0), fractionable)
            if qty < 0.001:
                orders_skipped.append((sig.symbol, "qty too small / cash floor"))
                continue
            notional = float(qty) * float(sig.price or 0)
            if _submit(sig, qty, held_at_submit=None):
                working_cash = max(0.0, working_cash - notional)

    if orders_skipped:
        print(f"\nSkipped: {orders_skipped}")

    print(f"\n✓ {len(orders_submitted)} order(s) submitted, {len(orders_skipped)} skipped.")

    n_buy = sum(1 for s in signals if s.action == "buy")
    n_sell = sum(1 for s in signals if s.action == "sell")
    skip_reasons: dict[str, int] = {}
    for item in orders_skipped:
        reason = str(item[1]) if isinstance(item, tuple) and len(item) >= 2 else str(item)
        key = reason[:80]
        skip_reasons[key] = skip_reasons.get(key, 0) + 1
    phase_metrics = {
        "n_buy": n_buy,
        "n_sell": n_sell,
        "n_buy_signals": n_buy,
        "n_sell_signals": n_sell,
        "n_orders": len(orders_submitted),
        "n_skipped": len(orders_skipped),
        "skip_reasons": skip_reasons,
        "settled_cash": cash_before,
        "deployable_cash": float(deployable),
        "cash_before": cash_before,
        "cash_after": float(working_cash),
        "dry_run": args.dry_run,
    }
    emit_event(
        "EXEC_PHASE_SUMMARY",
        job="executor",
        severity="INFO",
        message=(
            f"{args.phase} {strategy_name} {n_buy}B/{n_sell}S → "
            f"{len(orders_submitted)} orders"
        ),
        phase=args.phase,
        champion=strategy_name,
        corr_id=ctx.corr_id,
        metrics=phase_metrics,
    )
    ctx.metrics.update({
        "n_buy": n_buy,
        "n_sell": n_sell,
        "n_orders": len(orders_submitted),
        "n_skipped": len(orders_skipped),
        "deployable_cash": float(deployable),
    })

    # ── 8. Log to project activity log (logs/activity.md) ────────────────
    _append_log(strategy_name, params, signals, settled_cash,
                orders=orders_submitted, dry_run=args.dry_run, phase=args.phase)

    # ── 9. Equity snapshot + dashboard refresh (every phase, signals or not) ─
    # Reuses the already-connected client — no second auth round-trip.
    _snapshot_equity(args.dry_run, client)

    return 0


def _prune_check(settled_cash: float, raw_positions: list, portfolio_value: float) -> list[TradeSignal]:
    """
    Inspect open positions for risk violations and return forced-sell signals.

    Triggers (configured in strategies.json → risk_management):
      1. settled_cash < 0  — account is in margin debt (illegal on a cash account)
      2. position market value > prune_oversized_pct of portfolio equity
      3. unrealized loss >= prune_max_loss_pct vs broker avg_entry_price (default 8%)

    Prune signals are prepended to sell_signals so they run before strategy exits
    and cannot be blocked by the buy-side cash guard. Uses broker-truth cost basis,
    so it works even when strategy instances are fresh each run (no entry_prices).
    """
    try:
        with open(_REPO / "config" / "strategies.json") as fh:
            cfg = json.load(fh)
    except Exception:
        print("[WARN] _prune_check: could not read strategies.json — using conservative defaults")
        cfg = {}  # defaults below match the intended config values; prune check still runs

    risk        = cfg.get("risk_management", {})
    oversized   = risk.get("prune_oversized_pct", 50) / 100
    neg_cash    = risk.get("prune_on_negative_cash", True)
    max_loss_pct = float(risk.get("prune_max_loss_pct", 8))

    if not raw_positions:
        return []

    signals = []
    seen    = set()

    for p in raw_positions:
        symbol       = p["symbol"]
        qty          = float(p.get("qty", 0))
        market_value = float(p.get("market_value", 0))
        price        = market_value / qty if qty > 0 else 0.0
        try:
            avg_entry = float(p.get("avg_entry_price") or 0)
        except (TypeError, ValueError):
            avg_entry = 0.0

        if qty <= 0 or symbol in seen:
            continue

        reasons = []
        loss_pct: float | None = None

        if neg_cash and settled_cash < 0:
            reasons.append(f"settled_cash=${settled_cash:,.2f} — margin debt detected on cash account")

        if portfolio_value > 0 and market_value / portfolio_value > oversized:
            reasons.append(
                f"position is {market_value / portfolio_value * 100:.1f}% of portfolio "
                f"(limit {oversized * 100:.0f}%)"
            )

        # Broker-truth unrealized loss vs cost basis (independent of strategy state)
        if avg_entry > 0 and price > 0 and max_loss_pct > 0:
            loss_pct = (avg_entry - price) / avg_entry * 100.0
            if loss_pct >= max_loss_pct:
                reasons.append(
                    f"unrealized loss {loss_pct:.1f}% >= prune_max_loss_pct "
                    f"{max_loss_pct:.0f}% (entry={avg_entry:.2f}, mark={price:.2f})"
                )

        if reasons:
            reason_str = "; ".join(reasons)
            print(f"  [PRUNE] {symbol} mkt_val=${market_value:,.2f}: {reason_str}")
            signals.append(TradeSignal(
                symbol=symbol, action="sell", quantity=qty, price=price,
                reason=f"risk prune — {reason_str}",
                timestamp=datetime.now(),
            ))
            seen.add(symbol)

    return signals


def _append_log(strategy: str, params: dict, signals, settled_cash: float,
                orders: list | None = None, dry_run: bool = False, phase: str = "close") -> None:
    """Prepend a one-line summary entry to the project activity log."""
    date_str  = datetime.now().strftime("%Y-%m-%d")
    mode      = "dry-run" if dry_run else "live-paper"
    n_buy     = sum(1 for s in signals if s.action == "buy")
    n_sell    = sum(1 for s in signals if s.action == "sell")
    n_orders  = len(orders) if orders else 0
    entry = (
        f"## [{date_str}] Claude | executor | waldo-trader — "
        f"{mode} {phase} {strategy} {n_buy}B/{n_sell}S signals → {n_orders} orders submitted\n"
    )
    prepend_activity_log(entry)


if __name__ == "__main__":
    sys.exit(main())
