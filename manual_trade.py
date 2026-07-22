#!/usr/bin/env python3
"""
WaldoTrader dual-book manual / conviction trading CLI (paper only).

See docs/dual-book.md and task TR-MANUAL-1.

Usage:
    python manual_trade.py buy  TSLA 5 --tag conviction_hold --reason "..." [--dry-run]
    python manual_trade.py sell TSLA ALL [--dry-run]
    python manual_trade.py hold TSLA --reason "..."
    python manual_trade.py release TSLA
    python manual_trade.py status [--book algo|manual|all]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO))

from trading.manual_book import (  # noqa: E402
    INTENT_TAGS,
    execute_manual_order,
    get_entry,
    load_books,
    parse_qty,
    release,
    set_hold,
    status_report,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="manual_trade",
        description=(
            "Dual-book manual / conviction trading (paper only). "
            "Algo book remains live_executor; this CLI manages the manual book "
            "and no_auto_exit holds. See docs/dual-book.md."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--dry-run",
            action="store_true",
            help="Preview only — no broker order and no state write",
        )
        sp.add_argument(
            "--reason",
            default="",
            help="Free-text reason (audit / status)",
        )

    buy = sub.add_parser("buy", help="Paper-buy into the manual book")
    buy.add_argument("symbol")
    buy.add_argument("qty", type=float)
    buy.add_argument(
        "--tag",
        default="discretionary",
        help=f"Intent tag: {sorted(INTENT_TAGS)}",
    )
    add_common(buy)

    sell = sub.add_parser("sell", help="Paper-sell from the manual book")
    sell.add_argument("symbol")
    sell.add_argument("qty", help="Quantity or ALL")
    sell.add_argument(
        "--tag",
        default="discretionary",
        help=f"Intent tag: {sorted(INTENT_TAGS)}",
    )
    add_common(sell)

    hold = sub.add_parser(
        "hold",
        help="Set conviction_hold / no_auto_exit (blocks prune + algo auto-exit)",
    )
    hold.add_argument("symbol")
    add_common(hold)

    rel = sub.add_parser(
        "release",
        help="Clear no_auto_exit so the algo may manage the symbol again",
    )
    rel.add_argument("symbol")
    rel.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview only — no state write",
    )

    st = sub.add_parser("status", help="Show dual-book status")
    st.add_argument(
        "--book",
        choices=("algo", "manual", "all"),
        default="all",
        help="Filter by book (default all)",
    )
    st.add_argument(
        "--no-broker",
        action="store_true",
        help="Skip Alpaca position fetch (state-only)",
    )

    return p


def _connect_client():
    from alpaca_client import AlpacaPaperClient

    client = AlpacaPaperClient()
    if client.client is None:
        return None, "Could not connect to Alpaca paper — configure config/alpaca.json"
    return client, None


def cmd_buy(args: argparse.Namespace) -> int:
    mode = "DRY-RUN" if args.dry_run else "PAPER"
    print(f"[{mode}] BUY {args.qty} {args.symbol.upper()} tag={args.tag}")
    if args.reason:
        print(f"  reason: {args.reason}")

    client = None
    if not args.dry_run:
        client, err = _connect_client()
        if err:
            print(f"[ERROR] {err}")
            return 1

    result = execute_manual_order(
        side="buy",
        symbol=args.symbol,
        qty=float(args.qty),
        tag=args.tag,
        reason=args.reason,
        dry_run=args.dry_run,
        client=client,
    )
    if not result["ok"]:
        print(f"[ERROR] {result.get('error')}")
        return 1
    print(f"  order: {result.get('order')}")
    print(f"  book entry: {result.get('entry')}")
    return 0


def cmd_sell(args: argparse.Namespace) -> int:
    client = None
    held = 0.0
    if not args.dry_run:
        client, err = _connect_client()
        if err:
            print(f"[ERROR] {err}")
            return 1
        positions = client.get_positions() or []
        for p in positions:
            if str(p.get("symbol", "")).upper() == args.symbol.upper():
                held = float(p.get("qty") or 0)
                break
    else:
        # Dry-run: allow ALL only if we can read positions; else require numeric
        if str(args.qty).strip().upper() == "ALL":
            client_try, err = _connect_client()
            if client_try is not None:
                for p in client_try.get_positions() or []:
                    if str(p.get("symbol", "")).upper() == args.symbol.upper():
                        held = float(p.get("qty") or 0)
                        break
            if held <= 0:
                # Fall back to stored manual_qty for dry-run preview
                entry = get_entry(args.symbol)
                held = float(entry.manual_qty or 0)

    try:
        qty = parse_qty(str(args.qty), held)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    mode = "DRY-RUN" if args.dry_run else "PAPER"
    print(f"[{mode}] SELL {qty} {args.symbol.upper()} tag={args.tag}")
    if args.reason:
        print(f"  reason: {args.reason}")

    result = execute_manual_order(
        side="sell",
        symbol=args.symbol,
        qty=qty,
        tag=args.tag,
        reason=args.reason,
        dry_run=args.dry_run,
        client=client,
    )
    if not result["ok"]:
        print(f"[ERROR] {result.get('error')}")
        return 1
    print(f"  order: {result.get('order')}")
    print(f"  book entry: {result.get('entry')}")
    return 0


def cmd_hold(args: argparse.Namespace) -> int:
    mode = "DRY-RUN" if args.dry_run else "WRITE"
    print(f"[{mode}] HOLD {args.symbol.upper()} (no_auto_exit + conviction_hold)")
    if args.reason:
        print(f"  reason: {args.reason}")
    entry = set_hold(
        args.symbol,
        reason=args.reason,
        dry_run=args.dry_run,
    )
    print(f"  book entry: {entry.to_dict()}")
    if args.dry_run:
        print("  (dry-run — state not written)")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    mode = "DRY-RUN" if args.dry_run else "WRITE"
    print(f"[{mode}] RELEASE {args.symbol.upper()} (clear no_auto_exit)")
    entry = release(args.symbol, dry_run=args.dry_run)
    print(f"  book entry: {entry.to_dict()}")
    if args.dry_run:
        print("  (dry-run — state not written)")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    positions: list = []
    if not args.no_broker:
        client, err = _connect_client()
        if err:
            print(f"[WARN] {err} — showing state only")
        else:
            positions = client.get_positions() or []
    rows = status_report(book_filter=args.book, positions=positions)
    if not rows:
        print(f"(no positions / book entries for filter={args.book})")
        return 0
    print(
        f"{'SYMBOL':8s} {'BOOK':7s} {'HOLD':5s} {'BRK_QTY':>10s} "
        f"{'MAN_QTY':>10s} {'MKT_VAL':>12s} TAGS  REASON"
    )
    for r in rows:
        hold = "YES" if r["no_auto_exit"] else "no"
        tags = ",".join(r["tags"]) if r["tags"] else "-"
        reason = (r["reason_last"] or "")[:40]
        print(
            f"{r['symbol']:8s} {r['book']:7s} {hold:5s} "
            f"{r['broker_qty']:10.4f} {r['manual_qty']:10.4f} "
            f"{r['market_value']:12.2f} {tags}  {reason}"
        )
    books = load_books()
    n_hold = sum(1 for b in books.values() if b.get("no_auto_exit"))
    print(f"\nbooks={len(books)}  no_auto_exit={n_hold}  filter={args.book}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cmd = args.command
    if cmd == "buy":
        return cmd_buy(args)
    if cmd == "sell":
        return cmd_sell(args)
    if cmd == "hold":
        return cmd_hold(args)
    if cmd == "release":
        return cmd_release(args)
    if cmd == "status":
        return cmd_status(args)
    parser.error(f"unknown command {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
