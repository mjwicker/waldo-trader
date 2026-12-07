#!/usr/bin/env bash
# Undo install_research_timer.sh: disable and remove the timer and unit links,
# and put the Sunday 18:00 research line back into the crontab (taken from the
# newest saved backup) when none is present. Never leaves both schedules, or
# neither, active.
#
# A research run already in progress is not stopped; use
# `systemctl --user stop waldotrader-research.service` for that.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_DIR="${WALDOTRADER_UNIT_DIR:-$HOME/.config/systemd/user}"
STATE_DIR="${WALDOTRADER_STATE_DIR:-$HOME/.local/state/waldotrader}"
TIMER=waldotrader-research.timer
SERVICE=waldotrader-research.service

is_research_line() {
  awk '($0 ~ /^[[:space:]]*0[[:space:]]+18[[:space:]]+\*[[:space:]]+\*[[:space:]]+0[[:space:]]/ && $0 ~ /scheduled_research\.py/)'
}
current_crontab() { crontab -l 2>/dev/null || true; }

echo "== uninstall_research_timer =="
echo "Will: disable the timer, remove the unit links in $UNIT_DIR, restore the research cron line if absent."

NEWEST="$(ls -1t "$STATE_DIR"/crontab.before-research-timer.* 2>/dev/null | head -n1 || true)"
LINE=""
if [ -n "$NEWEST" ]; then
  LINE="$(is_research_line < "$NEWEST" | head -n1 || true)"
fi

HAVE_LINE="$(current_crontab | is_research_line | wc -l)"
if [ "$HAVE_LINE" = "0" ] && [ -z "$LINE" ]; then
  echo "ERROR: no research line in the crontab and none in a saved backup; refusing to remove the timer (would leave no schedule)." >&2
  exit 1
fi

# Restore the cron line first so the schedule is never absent.
if [ "$HAVE_LINE" = "0" ]; then
  SAVE="$(mktemp)"
  current_crontab > "$SAVE"
  { cat "$SAVE"; printf '%s\n' "$LINE"; } | crontab -
  rm -f "$SAVE"
  echo "Restored cron line (from $NEWEST):"
  echo "  $LINE"
else
  echo "Research cron line already present; crontab unchanged."
fi

systemctl --user disable --now "$TIMER" >/dev/null 2>&1 || true
for f in "$TIMER" "$SERVICE"; do
  dest="$UNIT_DIR/$f"
  if [ -L "$dest" ] && [ "$(readlink -f "$dest")" = "$(readlink -f "$SCRIPT_DIR/$f")" ]; then
    rm "$dest"
    echo "Removed $dest"
  fi
done
systemctl --user daemon-reload

COUNT="$(current_crontab | is_research_line | wc -l)"
ENABLED="$(systemctl --user is-enabled "$TIMER" 2>/dev/null || true)"
if [ "$COUNT" != "1" ] || [ "$ENABLED" = "enabled" ]; then
  echo "ERROR: verification failed (cron research lines: $COUNT, timer: ${ENABLED:-absent})" >&2
  exit 1
fi
echo "Done. Cron line active, timer removed."
exit 0
