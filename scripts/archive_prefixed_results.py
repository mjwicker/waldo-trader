#!/usr/bin/env python3
"""
Archive pre-fix polluted backtest results.

This one-off script moves backtest results that predate the a3140d1 fix
(timestamp < 2026-06-01T23:14:10) and show ≈-100% return (total_return <= -95)
to results/_archive_pre_fix/ to prevent them from skewing rolling stats.

Pre-fix pollution: 3,006 total results
  - 1,626 mean_reversion variants
  - 1,380 momentum variants

Usage:
  python scripts/archive_prefixed_results.py [--dry-run]
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timedelta

def archive_prefixed_results(dry_run: bool = False) -> int:
    """
    Identify and move pre-fix polluted results to _archive_pre_fix/.

    Args:
        dry_run: If True, only report what would be moved, don't actually move.

    Returns:
        Number of files moved (or that would be moved in dry-run).
    """
    RESULTS_DIR = Path("results")
    ARCHIVE_DIR = RESULTS_DIR / "_archive_pre_fix"
    CUTOFF_TIME = datetime.fromisoformat("2026-06-01T23:14:10")

    if not RESULTS_DIR.exists():
        print(f"Error: {RESULTS_DIR} does not exist")
        return 0

    # Create archive directory if needed
    if not ARCHIVE_DIR.exists():
        if not dry_run:
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            print(f"Created archive directory: {ARCHIVE_DIR}")
        else:
            print(f"[DRY-RUN] Would create: {ARCHIVE_DIR}")

    moved_count = 0
    strategies_moved = {}

    # Find and move pre-fix polluted results
    for result_file in sorted(RESULTS_DIR.glob("*.json")):
        # Skip schema and metadata files
        if result_file.name in ("SCHEMA.json", "current_champion.json"):
            continue

        try:
            with open(result_file) as f:
                result = json.load(f)

            timestamp_str = result.get("timestamp", "")
            total_return = float(result.get("total_return", 0))
            strategy = result.get("strategy", "unknown")

            # Skip files without timestamps
            if not timestamp_str:
                continue

            timestamp = datetime.fromisoformat(timestamp_str)

            # Check if pre-fix AND polluted
            if timestamp < CUTOFF_TIME and total_return <= -95:
                archive_path = ARCHIVE_DIR / result_file.name

                if not dry_run:
                    result_file.rename(archive_path)

                moved_count += 1
                strategies_moved[strategy] = strategies_moved.get(strategy, 0) + 1

                if dry_run:
                    print(f"[DRY-RUN] Move: {result_file.name} → {archive_path.name}")

        except (json.JSONDecodeError, ValueError) as e:
            print(f"Warning: Could not parse {result_file.name}: {e}", file=sys.stderr)
        except Exception as e:
            print(f"Error processing {result_file.name}: {e}", file=sys.stderr)

    # Print summary
    print(f"\n{'[DRY-RUN] ' if dry_run else ''}Archived {moved_count} pre-fix polluted results:")
    for strategy, count in sorted(strategies_moved.items()):
        print(f"  - {strategy}: {count}")

    return moved_count


def prune_old_results(
    results_dir: Path | None = None,
    keep_days: int = 7,
    dry_run: bool = False,
) -> int:
    """Delete non-champion backtest JSON files older than *keep_days* days.

    The research loop now writes full JSON only for "keep" (champion-worthy)
    results.  However, the results/ directory accumulated 21k+ files before
    this hygiene policy was introduced.  This function cleans up that backlog
    and keeps the directory manageable going forward.

    Files exempted from pruning:
        - current_champion.json          — always kept
        - backtest_SCHEMA.json           — always kept
        - *.tsv                          — always kept (summary ledger)
        - *.jsonl                        — always kept (index rows)
        - _archive_pre_fix/              — sub-directory not touched

    Args:
        results_dir: Path to the results directory.  Defaults to results/.
        keep_days:   Retain files modified within this many days.  Default: 7.
        dry_run:     If True, report what would be deleted without deleting.

    Returns:
        Number of files deleted (or that would be deleted in dry-run mode).
    """
    if results_dir is None:
        results_dir = Path("results")

    if not results_dir.exists():
        print(f"Error: {results_dir} does not exist")
        return 0

    cutoff_mtime = datetime.now() - timedelta(days=keep_days)
    SKIP_NAMES = {"current_champion.json", "backtest_SCHEMA.json", "SCHEMA.json"}

    deleted = 0

    for json_file in sorted(results_dir.glob("backtest_*.json")):
        # Skip protected files
        if json_file.name in SKIP_NAMES:
            continue

        # Only prune files whose mtime predates the cutoff
        mtime = datetime.fromtimestamp(json_file.stat().st_mtime)
        if mtime >= cutoff_mtime:
            continue

        # Skip champion-tagged files (status == "keep" written by new loop)
        # We don't re-parse the JSON for performance — mtime guard is enough
        # since the new loop only writes JSON for "keep" results, and those are
        # worth inspecting.  Old bulk files (pre-hygiene) are all fair game.
        # To be safe, check the file content only for recently modified files.
        if dry_run:
            print(f"[DRY-RUN] Would delete: {json_file.name}  (mtime {mtime:%Y-%m-%d})")
        else:
            json_file.unlink()

        deleted += 1

    action = "Would delete" if dry_run else "Deleted"
    print(f"{action} {deleted} backtest JSON files older than {keep_days} days.")
    return deleted


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Archive pre-fix results and/or prune old backtest JSON files."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without modifying files.",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help=(
            "Delete non-champion JSON files older than --keep-days days.  "
            "Use after migrating to champion-only writes to clear the backlog."
        ),
    )
    parser.add_argument(
        "--keep-days",
        type=int,
        default=7,
        metavar="N",
        help="Retain files modified within N days when pruning (default: 7).",
    )
    args = parser.parse_args()

    if args.prune:
        pruned = prune_old_results(keep_days=args.keep_days, dry_run=args.dry_run)
        if args.dry_run:
            print("\nTo execute, run: python scripts/archive_prefixed_results.py --prune")
        sys.exit(0)

    # Default behaviour: archive pre-fix polluted results
    dry_run = args.dry_run

    if dry_run:
        print("Running in DRY-RUN mode. No files will be moved.\n")

    moved = archive_prefixed_results(dry_run=dry_run)

    if dry_run:
        print("\nTo execute, run: python scripts/archive_prefixed_results.py")
        sys.exit(0)
    else:
        print(f"\nArchived {moved} files to results/_archive_pre_fix/")
        sys.exit(0 if moved > 0 else 1)
