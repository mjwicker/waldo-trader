#!/usr/bin/env python3
"""Paper-only Waldo Trader console — public Windows .exe entry (TR-SHIP-EXE-1).

Stdlib only. Must never import live-order paths (live_executor, alpaca_client,
manual_trade, trading.live_record, portfolio.weekly_rotation) or read API keys.
The GitHub Actions windows-latest job packs this file via waldotrader_paper.spec.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

DISCLAIMER = """\
Waldo Trader — paper trading research only.

Algorithmic trading can help and can lose money. Nothing here
guarantees results. You are responsible for any use of these tools.
This is not a live broker product, not financial advice, and not
production trading software. Do not send live orders. Do not
advertise live. Never place API keys in this build.
"""

PAPER_BANNER = "PAPER ONLY — no broker connection, no order submission."

_LIVE_FLAGS = frozenset(
    {
        "--live",
        "--live-orders",
        "--real-money",
        "--live-money",
    }
)


def _print_disclaimer(stream=None) -> None:
    out = sys.stdout if stream is None else stream
    print(DISCLAIMER.rstrip(), file=out)
    print(PAPER_BANNER, file=out)


def _refuse_live(argv: Sequence[str]) -> str | None:
    for token in argv:
        key = token.split("=", 1)[0]
        if key in _LIVE_FLAGS:
            return key
    return None


def _demo_paper_status() -> str:
    """Hardcoded paper demo. No market data, no broker, no keys."""
    lines = [
        "Paper demo portfolio (simulated — not a broker account)",
        "  mode:            paper",
        "  simulated cash:  $10,000.00",
        "  open positions:  none",
        "  orders sent:     0 (this build cannot send orders)",
        "  broker:          not connected",
        "",
        "This executable is a paper-research console. Full research-loop",
        "and backtests still run from the source tree on your machine.",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="WaldoTrader-Paper",
        description="Paper-only Waldo Trader console. No live orders.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="status",
        choices=("status", "disclaimer"),
        help="status = paper demo snapshot; disclaimer = legal text only",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    live_flag = _refuse_live(args)
    if live_flag is not None:
        print(
            f"Refused: {live_flag} is not available in this paper-only build.",
            file=sys.stderr,
        )
        _print_disclaimer(sys.stderr)
        return 2

    parser = build_parser()
    parsed = parser.parse_args(args)
    _print_disclaimer()
    if parsed.command == "disclaimer":
        return 0
    print()
    print(_demo_paper_status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
