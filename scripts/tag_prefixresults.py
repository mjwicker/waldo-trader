#!/usr/bin/env python3
"""
Tag pre-fix results with "pre_fix": true

One-off script to add "pre_fix": true to all backtest result JSON files
timestamped before 2026-05-01 (when Sharpe clamping fix was implemented).

This allows downstream tools (e.g., auditor) to skip inflated historical results.

Usage:
    python scripts/tag_prefixresults.py [--dry-run]

    --dry-run: Show which files would be tagged, don't modify
"""

import json
from pathlib import Path
from datetime import datetime
import argparse
from typing import List


def parse_timestamp_from_filename(filename: str) -> datetime | None:
    """
    Extract ISO timestamp from filename.
    Expected format: backtest_YYYYMMDD_*.json
    """
    parts = filename.split('_')
    if len(parts) >= 2:
        date_str = parts[1]
        if len(date_str) == 8 and date_str.isdigit():
            try:
                return datetime.strptime(date_str, "%Y%m%d")
            except ValueError:
                pass
    return None


def should_tag_file(filepath: Path) -> bool:
    """
    Determine if a file should be tagged.
    Returns True if timestamp is before 2026-05-01.
    """
    filename = filepath.name
    ts = parse_timestamp_from_filename(filename)
    if ts is None:
        return False
    cutoff = datetime(2026, 5, 1)
    return ts < cutoff


def tag_result_file(filepath: Path, dry_run: bool = False) -> bool:
    """
    Add "pre_fix": true to a result file.
    Returns True if successful.
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)

        # Skip if already tagged
        if data.get("pre_fix") is True:
            return False

        # Add tag
        data["pre_fix"] = True

        if not dry_run:
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)

        return True
    except Exception as e:
        print(f"  Error processing {filepath.name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Tag pre-fix backtest results"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be tagged without modifying files"
    )
    args = parser.parse_args()

    results_dir = Path("results")
    if not results_dir.exists():
        print(f"Results directory not found: {results_dir}")
        return

    # Find all backtest result files
    backtest_files = sorted(results_dir.glob("backtest_*.json"))

    if not backtest_files:
        print("No backtest result files found")
        return

    # Filter to pre-fix results
    pre_fix_files: List[Path] = [f for f in backtest_files if should_tag_file(f)]

    if not pre_fix_files:
        print("No pre-fix results found (all files are after 2026-05-01)")
        return

    print(f"Found {len(pre_fix_files)} result files timestamped before 2026-05-01")

    if args.dry_run:
        print("\n[DRY RUN] Would tag the following files:")
        for f in pre_fix_files:
            print(f"  {f.name}")
        print(f"\nTotal: {len(pre_fix_files)} files")
        return

    # Tag each file
    tagged_count = 0
    already_tagged_count = 0

    print(f"\nTagging {len(pre_fix_files)} files...")
    for filepath in pre_fix_files:
        if tag_result_file(filepath, dry_run=False):
            tagged_count += 1
            print(f"  ✓ {filepath.name}")
        else:
            already_tagged_count += 1

    print("\n=== Summary ===")
    print(f"Tagged: {tagged_count}")
    print(f"Already tagged: {already_tagged_count}")
    print(f"Total processed: {tagged_count + already_tagged_count}")


if __name__ == "__main__":
    main()
