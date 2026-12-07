#!/usr/bin/env bash
# run_loop_cron.sh — Cron wrapper for the WaldoTrader autoresearch loop.
#
# Installed automatically by:
#   uv run python research_loop.py --install-cron
#
# Do NOT rename or move this file without re-running --install-cron.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS_DIR="$REPO_DIR/logs"
LOCK_FILE="/tmp/waldo_trader_loop.lock"
LOG_FILE="$LOGS_DIR/cron_loop_$(date +%Y%m%d).log"

mkdir -p "$LOGS_DIR"

# Prevent overlapping runs (prior run still in progress)
if [ -e "$LOCK_FILE" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP — lock file present ($LOCK_FILE). Prior run still running." >> "$LOG_FILE"
    exit 0
fi

# Acquire lock; release on exit
touch "$LOCK_FILE"
trap 'rm -f "$LOCK_FILE"' EXIT

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === WaldoTrader autoresearch loop START ===" >> "$LOG_FILE"

cd "$REPO_DIR"

# Find uv on PATH (cron has a minimal PATH), falling back to the default user install location.
UV_BIN="$(command -v uv || true)"
[ -n "$UV_BIN" ] || UV_BIN="$HOME/.local/bin/uv"

# uv run resolves the project venv automatically
"$UV_BIN" run python research_loop.py --per-candidate --runs 3 \
    >> "$LOG_FILE" 2>&1

EXIT_CODE=$?

if [ "$EXIT_CODE" -eq 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === DONE (exit 0) ===" >> "$LOG_FILE"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === FAILED (exit $EXIT_CODE) ===" >> "$LOG_FILE"
fi

exit "$EXIT_CODE"
