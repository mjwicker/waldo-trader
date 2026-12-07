#!/usr/bin/env bash
# Remove the full-universe drop-in so the Sunday research service goes back to
# the capped list. Idempotent; user-level only; never starts the service.
#
# Test/override env: WALDOTRADER_UNIT_DIR, WALDOTRADER_SKIP_SYSTEMCTL=1.
set -euo pipefail

UNIT_DIR="${WALDOTRADER_UNIT_DIR:-$HOME/.config/systemd/user}"
DROPIN_DIR="$UNIT_DIR/waldotrader-research.service.d"
DROPIN="$DROPIN_DIR/fulluniverse.conf"

echo "== disable_full_universe =="
echo "Will: remove $DROPIN (and its directory if empty), run systemctl --user daemon-reload,"
echo "      show 'systemctl --user cat'. Will not start the service or touch the timer."

if [ -f "$DROPIN" ]; then
  rm "$DROPIN"
  echo "removed $DROPIN"
else
  echo "drop-in not present (nothing to remove)"
fi
rmdir "$DROPIN_DIR" 2>/dev/null || true

if [ "${WALDOTRADER_SKIP_SYSTEMCTL:-0}" != "1" ]; then
  systemctl --user daemon-reload
  systemctl --user cat waldotrader-research.service
fi
echo "Done. The next timer run uses the capped universe."
