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
from datetime import datetime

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


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv

    if dry_run:
        print("Running in DRY-RUN mode. No files will be moved.\n")

    moved = archive_prefixed_results(dry_run=dry_run)

    if dry_run:
        print("\nTo execute, run: python scripts/archive_prefixed_results.py")
        sys.exit(0)
    else:
        print(f"\nArchived {moved} files to results/_archive_pre_fix/")
        sys.exit(0 if moved > 0 else 1)
