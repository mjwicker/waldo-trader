#!/usr/bin/env bash
# Switch the Sunday research service to the full universe via a systemd drop-in.
#
#   enable_full_universe.sh [--min-coverage 0.9]
#
# Refuses to run when fewer than the minimum fraction of the full universe
# (index_members_cache.json + blackrock_sector_cache.json) has a usable
# data/{SYMBOL}_5y.csv. Run scripts/backfill_5y.py first.
#
# User-level only: no sudo, nothing under /etc. Idempotent. Never starts the
# service. Reverse with disable_full_universe.sh.
#
# Test/override env: WALDOTRADER_UNIT_DIR (unit dir), WALDOTRADER_REPO_DIR (repo
# root holding data/ and waldotrader_data/), WALDOTRADER_FULL_MIN_COVERAGE,
# WALDOTRADER_SKIP_SYSTEMCTL=1 (skip daemon-reload and cat).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${WALDOTRADER_REPO_DIR:-$(dirname "$SCRIPT_DIR")}"
UNIT_DIR="${WALDOTRADER_UNIT_DIR:-$HOME/.config/systemd/user}"
DROPIN_DIR="$UNIT_DIR/waldotrader-research.service.d"
DROPIN="$DROPIN_DIR/fulluniverse.conf"
SOURCE_CONF="$SCRIPT_DIR/waldotrader-research-fulluniverse.conf"
MIN_COVERAGE="${WALDOTRADER_FULL_MIN_COVERAGE:-0.9}"

while [ $# -gt 0 ]; do
  case "$1" in
    --min-coverage) MIN_COVERAGE="${2:?--min-coverage needs a value}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

echo "== enable_full_universe =="
echo "Will: check 5y cache coverage >= $MIN_COVERAGE of the full universe in $REPO_DIR,"
echo "      copy $SOURCE_CONF to $DROPIN,"
echo "      run systemctl --user daemon-reload and show 'systemctl --user cat'."
echo "Will not: start the service, touch the timer, use sudo, or edit the crontab."

coverage_line="$(python3 - "$REPO_DIR" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
members = [r["symbol"] for r in json.loads((root / "waldotrader_data" / "index_members_cache.json").read_text())]
br = root / "waldotrader_data" / "blackrock_sector_cache.json"
extra = list(json.loads(br.read_text())) if br.exists() else []
syms = list(dict.fromkeys([*members, *extra]))
def usable(s):
    p = root / "data" / f"{s}_5y.csv"
    try:
        if not p.is_file() or p.stat().st_size == 0:
            return False
        with p.open() as fh:
            fh.readline()
            return bool(fh.readline().strip())
    except OSError:
        return False
cached = sum(1 for s in syms if usable(s))
print(f"{cached} {len(syms)}")
PY
)"
cached="${coverage_line% *}"
total="${coverage_line#* }"
echo "5y cache coverage: $cached of $total symbols"
if ! python3 -c "import sys; c,t,m=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); sys.exit(0 if t>0 and c/t>=m else 1)" "$cached" "$total" "$MIN_COVERAGE"; then
  echo "REFUSING: coverage is below $MIN_COVERAGE. Run scripts/backfill_5y.py first." >&2
  exit 1
fi

mkdir -p "$DROPIN_DIR"
if [ -f "$DROPIN" ] && cmp -s "$SOURCE_CONF" "$DROPIN"; then
  echo "drop-in already in place: $DROPIN (no change)"
else
  cp "$SOURCE_CONF" "$DROPIN"
  echo "drop-in written: $DROPIN"
fi

if [ "${WALDOTRADER_SKIP_SYSTEMCTL:-0}" != "1" ]; then
  systemctl --user daemon-reload
  systemctl --user cat waldotrader-research.service
fi
echo "Done. The service was not started; the next timer run uses WALDO_TRADER_UNIVERSE=full."
