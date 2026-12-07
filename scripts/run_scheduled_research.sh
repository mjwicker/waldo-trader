#!/usr/bin/env bash
# Single entry point for the Sunday research run, called only by
# waldotrader-research.service. Same environment and command as the cron line it
# replaced:
#   0 18 * * 0 cd .../WaldoTrader && NUMBA_NUM_THREADS=1 venv/bin/python scheduled_research.py \
#       >> logs/scheduled_$(date +\%Y\%m\%d).log 2>&1
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
mkdir -p logs

export NUMBA_NUM_THREADS=1
exec venv/bin/python scheduled_research.py >> "logs/scheduled_$(date +%Y%m%d).log" 2>&1
