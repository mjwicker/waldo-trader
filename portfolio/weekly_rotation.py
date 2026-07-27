#!/usr/bin/env python3
"""
Layer B — weekly portfolio rotation (prune 1, buy 2).

Separate from the 3×/day live_executor tactical path. Rank held names, prune the
weakest, open two new candidates from trend_finder output.

Intended cron (Monday open — market must be open for day-TIF paper orders):
  40 9 * * 1  cd .../WaldoTrader && venv/bin/python -m portfolio.weekly_rotation >> logs/rotation_$(date +\\%Y\\%m\\%d).log 2>&1

Usage:
    python -m portfolio.weekly_rotation --dry-run
    python -m portfolio.weekly_rotation
    python -m portfolio.weekly_rotation --force
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parent.parent
_LOG_DIR = _REPO / "logs"
_TREND_FILE = _REPO / "waldotrader_data" / "trend_candidates.json"
_CONFIG_FILE = _REPO / "config" / "strategies.json"

_LOG_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(_REPO))

from logging_utils import prepend_activity_log, emit_event, job_context  # noqa: E402


# ---------------------------------------------------------------------------
# Pure selection logic (unit-testable without Alpaca)
# ---------------------------------------------------------------------------

@dataclass
class RotationDecision:
    """Result of select_weekly_rotation."""

    prune: List[Dict[str, Any]] = field(default_factory=list)
    buys: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"prune": list(self.prune), "buys": list(self.buys)}


def _position_perf(pos: Mapping[str, Any]) -> float:
    """Recent performance proxy: unrealized P&L as fraction of market value."""
    mv = float(pos.get("market_value", 0) or 0)
    upl = float(pos.get("unrealized_pl", 0) or 0)
    if mv != 0:
        return upl / abs(mv)
    return upl


def _prune_rank_key(
    pos: Mapping[str, Any],
    trend_scores: Mapping[str, float],
    universe_symbols: Optional[Set[str]],
) -> tuple:
    """
    Rank held names for prune (lowest / weakest first when sorting ascending).

    v0 ranker:
      1. Orphans first (not in current market-data universe)
      2. Lowest trend score (missing score → -inf, preferred for prune)
      3. Worst unrealized performance
      4. Deterministic symbol tie-break
    """
    symbol = str(pos.get("symbol", ""))
    is_orphan = (
        universe_symbols is not None and symbol not in universe_symbols
    )
    score = float(trend_scores.get(symbol, float("-inf")))
    perf = _position_perf(pos)
    return (0 if is_orphan else 1, score, perf, symbol)


def select_weekly_rotation(
    positions: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    *,
    trend_scores: Optional[Mapping[str, float]] = None,
    universe_symbols: Optional[Set[str]] = None,
    family_symbols: Optional[Set[str]] = None,  # alias; prefer universe_symbols
    n_prune: int = 1,
    n_buy: int = 2,
) -> RotationDecision:
    """
    Select 1 prune victim and up to 2 new buy candidates (2:1 ratio, fixed for v0).

    positions: held rows with at least ``symbol``; optional ``qty``,
               ``market_value``, ``unrealized_pl``.
    candidates: trend_candidates entries with ``symbol`` and optional ``score``.
    universe_symbols: symbols with usable market data (v0 “in universe”).
      Held names outside this set are **orphans** and preferred for prune.
      Note: v0 orphan ≠ live_executor regime-family orphan; it means
      “outside downloadable/screened market-data universe.”
    family_symbols: deprecated alias for ``universe_symbols``.
    """
    if n_prune < 0 or n_buy < 0:
        raise ValueError("n_prune and n_buy must be non-negative")

    if universe_symbols is None and family_symbols is not None:
        universe_symbols = family_symbols

    scores: Dict[str, float] = dict(trend_scores or {})
    for c in candidates:
        sym = c.get("symbol")
        if sym and sym not in scores:
            try:
                scores[str(sym)] = float(c.get("score", 0.0))
            except (TypeError, ValueError):
                scores[str(sym)] = 0.0

    held = [p for p in positions if float(p.get("qty", 0) or 0) > 0]
    held_symbols = {str(p["symbol"]) for p in held if p.get("symbol")}

    prune_list: List[Dict[str, Any]] = []
    if held and n_prune > 0:
        ranked = sorted(
            held,
            key=lambda p: _prune_rank_key(p, scores, universe_symbols),
        )
        for pos in ranked[:n_prune]:
            symbol = str(pos["symbol"])
            is_orphan = (
                universe_symbols is not None and symbol not in universe_symbols
            )
            score = scores.get(symbol, float("-inf"))
            reasons = []
            if is_orphan:
                reasons.append("orphan (outside market-data universe)")
            if score == float("-inf"):
                reasons.append("no trend score")
            else:
                reasons.append(f"trend_score={score:.4f}")
            reasons.append(f"perf={_position_perf(pos):.4f}")
            prune_list.append({
                "symbol": symbol,
                "qty": float(pos.get("qty", 0) or 0),
                "market_value": float(pos.get("market_value", 0) or 0),
                "unrealized_pl": float(pos.get("unrealized_pl", 0) or 0),
                "is_orphan": is_orphan,
                "trend_score": None if score == float("-inf") else score,
                "reason": "weekly rotation prune — " + "; ".join(reasons),
            })

    prune_symbols = {p["symbol"] for p in prune_list}
    exclude = held_symbols | prune_symbols

    buy_pool: List[Dict[str, Any]] = []
    for c in candidates:
        sym = c.get("symbol")
        if not sym or str(sym) in exclude:
            continue
        try:
            sc = float(c.get("score", scores.get(str(sym), 0.0)))
        except (TypeError, ValueError):
            sc = 0.0
        buy_pool.append({
            "symbol": str(sym),
            "score": sc,
            "sector": c.get("sector"),
            "reason": f"weekly rotation buy — trend_score={sc:.4f}",
        })

    buy_pool.sort(key=lambda x: (-x["score"], x["symbol"]))
    buys = buy_pool[:n_buy] if n_buy > 0 else []

    return RotationDecision(prune=prune_list, buys=buys)


def build_universe_symbols(
    screened_symbols: Sequence[str],
    candidate_symbols: Optional[Sequence[str]] = None,
) -> Set[str]:
    """
    Build the market-data **universe** used for orphan detection.

    Membership is the screened/screener book (growth + stable tickers) plus
    optional trend candidates — **not** “has downloadable bars.”

    Held price downloads for orphan symbols must never expand this set; otherwise
    every listed orphan with bars stops ranking as an orphan.
    """
    universe: Set[str] = {str(s) for s in screened_symbols if s}
    if candidate_symbols:
        universe |= {str(s) for s in candidate_symbols if s}
    return universe


def load_rotation_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load portfolio_rotation section from strategies.json with defaults."""
    path = config_path or _CONFIG_FILE
    defaults = {
        "enabled": True,
        "prune_count": 1,
        "buy_count": 2,
    }
    try:
        with open(path) as fh:
            cfg = json.load(fh)
        section = cfg.get("portfolio_rotation", {})
        out = dict(defaults)
        out.update(section)
        return out
    except Exception:
        return defaults


def load_trend_candidates(path: Path | None = None) -> tuple[list[dict], dict[str, float]]:
    """Load candidates + score map from trend_candidates.json."""
    trend_path = path or _TREND_FILE
    if not trend_path.exists():
        return [], {}
    try:
        with trend_path.open() as fh:
            data = json.load(fh)
        candidates = list(data.get("candidates", []))
        scores: dict[str, float] = {}
        for c in candidates:
            try:
                scores[str(c["symbol"])] = float(c.get("score", 0.0))
            except (KeyError, TypeError, ValueError):
                continue
        return candidates, scores
    except Exception as e:
        print(f"[WARN] Could not load trend candidates: {e}")
        return [], {}


def credit_cash_after_sell(
    settled_cash: float,
    *,
    qty: float = 0.0,
    price: float = 0.0,
    market_value: Optional[float] = None,
) -> float:
    """
    Credit cash after a prune sell for subsequent buy sizing.

    Prefer position ``market_value`` (broker truth) over qty * reconstructed price.
    """
    if market_value is not None and market_value > 0:
        return settled_cash + float(market_value)
    if qty > 0 and price > 0:
        return settled_cash + float(qty) * float(price)
    return settled_cash


def plan_rotation_orders(
    decision: RotationDecision,
    *,
    prices: Mapping[str, float],
    held_qty: Mapping[str, float],
    settled_cash: float,
    compute_position_size: Any,
    is_fractionable: Optional[Any] = None,
) -> tuple[List[Dict[str, Any]], List[tuple], float]:
    """
    Pure-ish order planner for Layer B: sells first, cash credit, then multi-buy size.

    Returns (orders, skipped, cash_after_sells).
    Each order: {symbol, side, qty, price, reason, market_value?}.
    """
    orders: List[Dict[str, Any]] = []
    skipped: List[tuple] = []
    cash = float(settled_cash)

    for p in decision.prune:
        sym = p["symbol"]
        qty = float(held_qty.get(sym, p.get("qty", 0)) or 0)
        if qty <= 0:
            skipped.append((sym, "no position to sell"))
            continue
        price = float(prices.get(sym, 0) or 0)
        if price <= 0:
            # Still allow sell with market_value-derived price if available
            mv = float(p.get("market_value", 0) or 0)
            if mv > 0 and qty > 0:
                price = mv / qty
            else:
                skipped.append((sym, "no price data for prune"))
                continue
        orders.append({
            "symbol": sym,
            "side": "sell",
            "qty": qty,
            "price": price,
            "reason": p.get("reason", "weekly prune"),
            "market_value": float(p.get("market_value", 0) or 0),
        })
        cash = credit_cash_after_sell(
            cash,
            qty=qty,
            price=price,
            market_value=p.get("market_value"),
        )

    buy_ready: List[Dict[str, Any]] = []
    for b in decision.buys:
        sym = b["symbol"]
        price = float(prices.get(sym, 0) or 0)
        if price <= 0:
            skipped.append((sym, "no price data"))
            continue
        buy_ready.append({**b, "price": price})

    n_buys = len(buy_ready)
    for b in buy_ready:
        sym = b["symbol"]
        price = b["price"]
        frac = True
        if is_fractionable is not None:
            frac = bool(is_fractionable(sym))
        qty = compute_position_size(cash, n_buys, price, frac)
        if qty < 0.001:
            skipped.append((sym, "qty too small"))
            continue
        orders.append({
            "symbol": sym,
            "side": "buy",
            "qty": qty,
            "price": price,
            "reason": b.get("reason", "weekly buy"),
            "n_signals": n_buys,
        })

    return orders, skipped, cash


# ---------------------------------------------------------------------------
# CLI / paper submit path
# ---------------------------------------------------------------------------

def _append_wiki_log(
    *,
    dry_run: bool,
    n_prune: int,
    n_buy: int,
    n_orders: int,
    symbols: Sequence[str],
) -> None:
    """Prepend a one-line summary to the project activity log (not Wiki/log.md)."""
    date_str = datetime.now().strftime("%Y-%m-%d")
    mode = "dry-run" if dry_run else "live-paper"
    sym_str = ",".join(symbols) if symbols else "none"
    entry = (
        f"## [{date_str}] waldotrader | weekly-rotation | waldo-trader — "
        f"{mode} prune={n_prune} buy={n_buy} → {n_orders} orders "
        f"[{sym_str}]\n"
    )
    prepend_activity_log(entry)


def _last_price(raw_data: dict, symbol: str) -> float:
    df = raw_data.get(symbol)
    if df is None or getattr(df, "empty", True):
        return 0.0
    close_col = next((c for c in df.columns if c.lower() == "close"), None)
    if close_col is None:
        return 0.0
    series = df[close_col].dropna()
    if series.empty:
        return 0.0
    return float(series.iloc[-1])


def _should_submit(
    *,
    dry_run: bool,
    market_open: bool,
    force: bool,
    client_ready: bool = True,
) -> bool:
    """Submit gate: never in dry-run; only when market open or --force; need client."""
    if dry_run or not client_ready:
        return False
    return market_open or force


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WaldoTrader Layer B weekly rotation (prune 1 / buy 2)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute rotation and print; skip order submission "
             "(still loads Alpaca positions when available for realistic prune sizing)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Submit even if market is closed (paper only)",
    )
    parser.add_argument(
        "--positions-json",
        type=str,
        default=None,
        help="Offline positions fixture (forces dry-run; never submits). "
             "JSON list: [{symbol, qty, market_value, unrealized_pl}, ...]",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    with job_context("weekly_rotation") as ctx:
        return _run_rotation(args, ctx)


def _run_rotation(args: argparse.Namespace, ctx) -> int:
    # --positions-json is offline fixture only — never submit without a broker client
    dry_run = bool(args.dry_run)
    if args.positions_json and not dry_run:
        print(
            "[INFO] --positions-json forces dry-run "
            "(no Alpaca client; will not submit orders)."
        )
        dry_run = True

    print(f"\n{'=' * 60}")
    print(
        f"WaldoTrader Weekly Rotation — "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    mode_label = "DRY RUN" if dry_run else "LIVE PAPER"
    print(f"Mode: {mode_label}")
    print(f"corr_id: {ctx.corr_id}")
    print(f"{'=' * 60}\n")

    rot_cfg = load_rotation_config()
    if not rot_cfg.get("enabled", True):
        print("[INFO] portfolio_rotation.enabled is false — exiting.")
        return 0

    n_prune = int(rot_cfg.get("prune_count", 1))
    n_buy = int(rot_cfg.get("buy_count", 2))

    candidates, trend_scores = load_trend_candidates()
    if not candidates:
        print("[WARN] No trend candidates loaded — buys will be empty.")

    from prepare import download_data, load_screened_tickers
    from portfolio.manager import PortfolioManager

    print("Loading market data...")
    growth_tickers, stable_tickers = load_screened_tickers()
    candidate_syms = [c["symbol"] for c in candidates if c.get("symbol")]
    # Snapshot universe BEFORE any held-only price download so orphans stay orphans
    universe_symbols = build_universe_symbols(
        list(growth_tickers) + list(stable_tickers),
        candidate_syms,
    )
    print(
        f"  Universe (screened+candidates, for orphan detect): "
        f"{len(universe_symbols)} symbols"
    )

    raw_data: dict = {}
    raw_data.update(download_data(growth_tickers))
    raw_data.update(download_data(stable_tickers))

    # Positions + cash (dry-run still tries Alpaca / fixture for realistic prune)
    client = None
    settled_cash = 100_000.0
    positions: List[Dict[str, Any]] = []
    market_open = True

    if args.positions_json:
        try:
            with open(args.positions_json) as fh:
                positions = list(json.load(fh))
            print(f"Loaded {len(positions)} position(s) from {args.positions_json}")
        except Exception as e:
            print(f"[ERROR] Could not load --positions-json: {e}")
            return 1
    else:
        # Prefer live account snapshot for both live and dry-run (dry-run still skips submit)
        try:
            from alpaca_client import AlpacaPaperClient
            client = AlpacaPaperClient()
            if client.client is not None:
                market_open = client.is_market_open()
                account = client.get_account()
                if "error" not in account:
                    settled_cash = client.get_settled_cash()
                    ok, raw_positions = client.try_get_positions()
                    if ok:
                        positions = list(raw_positions)
                        print(
                            f"Alpaca: settled_cash=${settled_cash:,.2f}  "
                            f"positions={len(positions)}"
                            f"{'  [dry-run: no submit]' if dry_run else ''}\n"
                        )
                    elif not dry_run:
                        print("[ERROR] Could not fetch positions. Aborting.")
                        return 1
                elif not dry_run:
                    print(f"[ERROR] Could not fetch account: {account['error']}")
                    return 1
            elif not dry_run:
                print("[ERROR] Could not connect to Alpaca. Use --dry-run to test offline.")
                return 1
            else:
                print(
                    f"Dry-run offline: simulating ${settled_cash:,.0f} cash, "
                    f"no positions (pass --positions-json for prune smoke)\n"
                )
        except Exception as e:
            if not dry_run:
                print(f"[ERROR] Alpaca setup failed: {e}")
                return 1
            print(f"[WARN] Alpaca unavailable in dry-run: {e}")
            print(
                f"Dry-run offline: simulating ${settled_cash:,.0f} cash, "
                f"no positions\n"
            )

    if not dry_run and client is not None and not market_open and not args.force:
        print(
            "[INFO] Market closed. Computing rotation for monitoring; "
            "orders skipped (use --force to submit, or run Mon open cron)."
        )

    # Price download for candidates + held — does NOT expand universe_symbols
    extra_syms = list(dict.fromkeys(
        candidate_syms + [str(p["symbol"]) for p in positions if p.get("symbol")]
    ))
    missing = [s for s in extra_syms if s not in raw_data]
    if missing:
        print(f"  Fetching prices for {len(missing)} held/candidate symbol(s)...")
        raw_data.update(download_data(missing))
    print(f"  Loaded {len(raw_data)} price series (universe still {len(universe_symbols)})\n")

    decision = select_weekly_rotation(
        positions,
        candidates,
        trend_scores=trend_scores,
        universe_symbols=universe_symbols,
        n_prune=n_prune,
        n_buy=n_buy,
    )

    print(f"Rotation decision: prune={len(decision.prune)} buy={len(decision.buys)}")
    for p in decision.prune:
        print(f"  PRUNE  {p['symbol']:6s}  qty={p['qty']:.4f}  — {p['reason']}")
    for b in decision.buys:
        print(f"  BUY    {b['symbol']:6s}  score={b['score']:.4f}  — {b['reason']}")
    print()

    if not decision.prune and not decision.buys:
        print("Nothing to rotate this week.")
        emit_event(
            "EXEC_PHASE_SUMMARY",
            job="weekly_rotation",
            severity="INFO",
            message="nothing to rotate",
            corr_id=ctx.corr_id,
            metrics={
                "n_prune": 0,
                "n_buy": 0,
                "n_orders": 0,
                "cash_before": float(settled_cash),
                "cash_after": float(settled_cash),
                "dry_run": dry_run,
            },
        )
        _append_wiki_log(
            dry_run=dry_run,
            n_prune=0,
            n_buy=0,
            n_orders=0,
            symbols=[],
        )
        return 0

    prices = {
        sym: _last_price(raw_data, sym)
        for sym in {p["symbol"] for p in decision.prune}
        | {b["symbol"] for b in decision.buys}
    }
    held_map = {
        str(p["symbol"]): float(p.get("qty", 0) or 0) for p in positions
    }

    pm = PortfolioManager()
    client_ready = client is not None and getattr(client, "client", None) is not None

    def _is_frac(sym: str) -> bool:
        return client.is_fractionable(sym) if client_ready else True

    orders, plan_skipped, _cash_after = plan_rotation_orders(
        decision,
        prices=prices,
        held_qty=held_map,
        settled_cash=settled_cash,
        compute_position_size=pm.compute_position_size,
        is_fractionable=_is_frac if client_ready else None,
    )

    orders_submitted: list = []
    orders_skipped: list = list(plan_skipped)
    should_submit = _should_submit(
        dry_run=dry_run,
        market_open=market_open,
        force=args.force,
        client_ready=client_ready,
    )

    for order in orders:
        side = order["side"]
        qty = order["qty"]
        print(
            f"  {'[DRY RUN] ' if dry_run else ''}"
            f"{side.upper()} {qty:.4f} {order['symbol']} @ ~{order['price']:.2f}"
        )
        if dry_run:
            orders_submitted.append({
                "symbol": order["symbol"],
                "side": side,
                "qty": qty,
                "status": "dry_run",
            })
        elif not should_submit:
            reason = "no broker client" if not client_ready else "market closed"
            orders_skipped.append((order["symbol"], reason))
        else:
            result = client.submit_order(order["symbol"], qty, side)
            if "error" in result:
                print(f"    [ERROR] {result['error']}")
                orders_skipped.append((order["symbol"], result["error"]))
            else:
                print(f"    Order {result['order_id']} submitted — status={result['status']}")
                orders_submitted.append(result)
                try:
                    from trading.live_record import record_live_order
                    reason = order.get("reason") or "weekly_rotation"
                    record_live_order(
                        side=side,
                        symbol=order["symbol"],
                        qty=qty,
                        price=float(order.get("price") or 0),
                        reason=str(reason),
                        strategy="weekly_rotation",
                        order_id=str(result.get("order_id", "")),
                        job="weekly_rotation",
                        dry_run=False,
                    )
                except Exception as rec_exc:
                    print(f"    [WARN] live_record failed (non-fatal): {rec_exc}")

    if orders_skipped:
        print(f"\nSkipped: {orders_skipped}")
    print(f"\n✓ {len(orders_submitted)} order(s), {len(orders_skipped)} skipped.")

    all_syms = [p["symbol"] for p in decision.prune] + [b["symbol"] for b in decision.buys]
    cash_before = float(settled_cash)
    # Prefer planner's post-rotation cash; fall back to before if unavailable
    try:
        cash_after = float(_cash_after)
    except (TypeError, ValueError):
        cash_after = cash_before
    emit_event(
        "EXEC_PHASE_SUMMARY",
        job="weekly_rotation",
        severity="INFO",
        message=(
            f"prune={len(decision.prune)} buy={len(decision.buys)} "
            f"→ {len(orders_submitted)} orders"
        ),
        corr_id=ctx.corr_id,
        metrics={
            "n_prune": len(decision.prune),
            "n_buy": len(decision.buys),
            "n_orders": len(orders_submitted),
            "n_skipped": len(orders_skipped),
            "symbols": all_syms,
            "cash_before": cash_before,
            "cash_after": cash_after,
            "dry_run": dry_run,
        },
    )
    ctx.metrics.update({
        "n_prune": len(decision.prune),
        "n_buy": len(decision.buys),
        "n_orders": len(orders_submitted),
        "cash_before": cash_before,
        "cash_after": cash_after,
    })
    _append_wiki_log(
        dry_run=dry_run,
        n_prune=len(decision.prune),
        n_buy=len(decision.buys),
        n_orders=len(orders_submitted),
        symbols=all_syms,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
