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
  30 9 * * 1-5  cd /home/michaelwicker/Documents/Waldo/WaldoTrader && venv/bin/python live_executor.py --phase open
  30 12 * * 1-5 cd /home/michaelwicker/Documents/Waldo/WaldoTrader && venv/bin/python live_executor.py --phase mid
  50 16 * * 1-5 cd /home/michaelwicker/Documents/Waldo/WaldoTrader && venv/bin/python live_executor.py --phase close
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
import json
import subprocess
import sys
import faulthandler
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
_WIKI_LOG = _REPO.parent / "Wiki" / "log.md"

_LOG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Imports from existing WaldoTrader modules
# ---------------------------------------------------------------------------
sys.path.insert(0, str(_REPO))

from prepare import download_data, load_screened_tickers  # noqa: E402
from regime_classifier import classify_candidates, strategy_family_for_regime  # noqa: E402
from strategies.momentum import MomentumStrategy  # noqa: E402
from strategies.mean_reversion import MeanReversionStrategy  # noqa: E402
from alpaca_client import AlpacaPaperClient  # noqa: E402
from preflight import run_gates  # noqa: E402
from trading_calendar import is_trading_day  # noqa: E402
from portfolio.manager import PortfolioManager  # noqa: E402
from strategies.base import TradeSignal  # noqa: E402


# ---------------------------------------------------------------------------
# Champion loading
# ---------------------------------------------------------------------------

def load_champion() -> dict | None:
    """Return champion dict from current_champion.json, or None if missing/invalid."""
    if not _CHAMPION_FILE.exists():
        print("[ERROR] No champion file found. Run the research loop first.")
        return None
    try:
        with _CHAMPION_FILE.open() as fh:
            return json.load(fh)
    except Exception as e:
        print(f"[ERROR] Could not read champion file: {e}")
        return None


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


def dataframe_to_strategy_format(market_data: dict) -> dict:
    """Convert {symbol: DataFrame} → {symbol: {prices, volumes, bar_time}}."""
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
        result[symbol] = {"prices": prices, "volumes": volumes, "bar_time": bar_time}
    return result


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

    print(f"\n{'='*60}")
    print(f"WaldoTrader Live Executor — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    mode_label = "DRY RUN" if args.dry_run else "LIVE PAPER"
    if args.liquidate:
        mode_label += " [LIQUIDATE ALL]"
    print(f"Mode: {mode_label}  Phase: {args.phase.upper()}")
    print(f"{'='*60}\n")

    # ── 1. Preflight gates ───────────────────────────────────────────────
    print("Running preflight gates...")
    # For close phase we want to allow after-hours/holiday runs for monitoring,
    # so treat close phase like --force for the market hours gate.
    effective_skip_market = args.force or (args.phase == "close")
    passed, message = run_gates(
        skip_market_hours=effective_skip_market,
        skip_alpaca=args.dry_run,
    )
    if message:
        print(f"  {message}")
    if not passed and not args.dry_run:
        print("\n[ABORT] Preflight gates failed. Use --force to skip market-hours gate.")
        return 2
    print()

    # ── 2. Load champion ────────────────────────────────────────────────
    champion = load_champion()
    if champion is None:
        return 1

    strategy_name = champion.get("strategy", "momentum")
    params        = champion.get("params", {})
    champ_sharpe  = champion.get("sharpe", 0)
    champ_score   = champion.get("composite_score", 0)

    print(f"Champion: {strategy_name}  score={champ_score:.4f}  sharpe={champ_sharpe:.3f}")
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
            if sym in raw_data:
                print(
                    f"[INFO] re-registered out-of-universe position {sym} "
                    f"for exit evaluation"
                )
            else:
                print(
                    f"[WARN] Orphan position {sym}: held but no market data "
                    f"returned — exit not evaluated."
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

    # ── 6. Generate signals (champion family for entries; both for exits) ──────────
    # Champion params drive the champion family (entries + intra-family exits).
    # The off-family strategy runs with default params to evaluate any sell signals
    # on positions stranded there by a regime or champion flip.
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

    # Seed champion strategy with positions in its own family
    champ_strategy.current_positions = {s: q for s, q in current_positions.items()
                                         if s in champ_data}

    # Remaining orphans = held but still no bars after re-registration attempt
    orphans = [s for s in current_positions
               if s not in champ_data and s not in off_data]
    for sym in orphans:
        print(
            f"[WARN] Orphan position {sym}: not in any family dataset after "
            f"re-registration, exit not evaluated."
        )

    # Champion-family signals (entries + exits within that family)
    champ_signals: list = (
        champ_strategy.generate_signals(dataframe_to_strategy_format(champ_data))
        if champ_data else []
    )

    # Off-family exit signals — only instantiate if we actually hold positions there
    off_positions = {s: q for s, q in current_positions.items() if s in off_data}
    off_sell_signals: list = []
    if off_positions and off_data:
        off_strategy = OffStrategy({})          # default params fine — exit evaluation only
        off_strategy.current_positions = off_positions
        raw_off = off_strategy.generate_signals(dataframe_to_strategy_format(off_data))
        off_sell_signals = [s for s in raw_off if s.action == "sell"]
        if off_sell_signals:
            print(f"  Off-family exits: {[s.symbol for s in off_sell_signals]}")
    # Entries: champion family only. Exits: both families + risk prune.
    # Prune signals lead so they take priority; dedup by symbol drops later duplicates.
    buy_signals  = [s for s in champ_signals if s.action == "buy"]
    _raw_sells   = prune_signals + [s for s in champ_signals if s.action == "sell"] + off_sell_signals
    _seen_sells: set[str] = set()
    sell_signals = []
    for _s in _raw_sells:
        if _s.symbol not in _seen_sells:
            sell_signals.append(_s)
            _seen_sells.add(_s.symbol)

    if args.liquidate:
        # Override all signals: force-sell every open position at current market price.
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

    # ── 6b. Sort buy signals by trend score; enforce one-buy-per-session ────
    # Load trend scores written by trend_finder.py (if available).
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
        buy_signals.sort(
            key=lambda s: _trend_scores.get(s.symbol, float("-inf")),
            reverse=True,
        )
        if len(buy_signals) > 1:
            queued_buys = buy_signals[1:]
            buy_signals = [buy_signals[0]]
            for _q in queued_buys:
                _qscore = _trend_scores.get(_q.symbol)
                _score_str = f"{_qscore:.4f}" if _qscore is not None else "n/a"
                print(
                    f"  [QUEUED] {_q.symbol} (score={_score_str}) — "
                    f"queued: insufficient cash for this session"
                )

    signals      = buy_signals + sell_signals

    print(f"Signals generated: {len(buy_signals)} buy / {len(sell_signals)} sell")
    for sig in signals:
        print(f"  {sig.action.upper():4s}  {sig.symbol:6s}  @{sig.price:.2f}  — {sig.reason}")
    print()

    if not signals:
        print("No signals today. Nothing to submit.")
        _append_log(strategy_name, params, signals, settled_cash, dry_run=args.dry_run, phase=args.phase)
        _snapshot_equity(args.dry_run, client)
        return 0

    # ── 7. Size and submit orders ────────────────────────────────────────
    pm = PortfolioManager()
    orders_submitted = []
    orders_skipped   = []

    if buy_signals and not pm.can_trade(settled_cash):
        print(f"[SKIP] Insufficient settled cash (${settled_cash:,.2f}) to meet minimum trade size. No buys submitted.")
        buy_signals = []
        signals = sell_signals

    for sig in signals:
        if sig.action == "buy":
            fractionable = client.is_fractionable(sig.symbol) if client else True
            qty = pm.compute_position_size(settled_cash, len(buy_signals), sig.price, fractionable)
            if qty < 0.001:
                orders_skipped.append((sig.symbol, "qty too small"))
                continue
        else:
            # Sell: use actual held quantity from Alpaca
            qty = current_positions.get(sig.symbol, sig.quantity)
            if qty <= 0:
                orders_skipped.append((sig.symbol, "no position to sell"))
                continue

        print(f"  {'[DRY RUN] ' if args.dry_run else ''}"
              f"{'BUY' if sig.action == 'buy' else 'SELL'} "
              f"{qty:.4f} {sig.symbol} @ ~{sig.price:.2f}")

        should_submit = not args.dry_run and (market_open or args.force)

        if args.dry_run:
            orders_submitted.append({"symbol": sig.symbol, "side": sig.action,
                                     "qty": qty, "status": "dry_run"})
        elif not should_submit:
            reason = "holiday" if not market_open else "after-hours"
            print(f"    [SKIP - {reason}] Market closed - monitoring only, no order submitted")
            orders_skipped.append((sig.symbol, f"market closed ({reason})"))
        else:
            result = client.submit_order(sig.symbol, qty, sig.action)
            if "error" in result:
                print(f"    [ERROR] {result['error']}")
                orders_skipped.append((sig.symbol, result["error"]))
            else:
                print(f"    Order {result['order_id']} submitted — status={result['status']}")
                orders_submitted.append(result)

    if orders_skipped:
        print(f"\nSkipped: {orders_skipped}")

    print(f"\n✓ {len(orders_submitted)} order(s) submitted, {len(orders_skipped)} skipped.")

    # ── 8. Log to Wiki/log.md ────────────────────────────────────────────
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

    Prune signals are prepended to sell_signals so they run before strategy exits
    and cannot be blocked by the buy-side cash guard.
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

    if not raw_positions:
        return []

    signals = []
    seen    = set()

    for p in raw_positions:
        symbol       = p["symbol"]
        qty          = float(p.get("qty", 0))
        market_value = float(p.get("market_value", 0))
        price        = market_value / qty if qty > 0 else 0.0

        if qty <= 0 or symbol in seen:
            continue

        reasons = []

        if neg_cash and settled_cash < 0:
            reasons.append(f"settled_cash=${settled_cash:,.2f} — margin debt detected on cash account")

        if portfolio_value > 0 and market_value / portfolio_value > oversized:
            reasons.append(
                f"position is {market_value / portfolio_value * 100:.1f}% of portfolio "
                f"(limit {oversized * 100:.0f}%)"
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
    """Prepend a one-line summary entry to Wiki/log.md."""
    if not _WIKI_LOG.exists():
        return
    date_str  = datetime.now().strftime("%Y-%m-%d")
    mode      = "dry-run" if dry_run else "live-paper"
    n_buy     = sum(1 for s in signals if s.action == "buy")
    n_sell    = sum(1 for s in signals if s.action == "sell")
    n_orders  = len(orders) if orders else 0
    entry = (
        f"\n## [{date_str}] Claude | executor | waldo-trader — "
        f"{mode} {phase} {strategy} {n_buy}B/{n_sell}S signals → {n_orders} orders submitted\n"
    )
    existing = _WIKI_LOG.read_text()
    _WIKI_LOG.write_text(entry + existing)


if __name__ == "__main__":
    sys.exit(main())
