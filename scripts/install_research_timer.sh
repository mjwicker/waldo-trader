#!/usr/bin/env bash
# Move the Sunday 18:00 research run from cron to a systemd user timer.
#
#   install_research_timer.sh                 do it (idempotent)
#   install_research_timer.sh --filter-crontab  stdin crontab -> stdout without the
#                                             Sunday 18:00 research line (no side
#                                             effects; used by the tests)
#
# User-level only: no sudo, nothing under /etc. Reverse with
# uninstall_research_timer.sh. The service itself is never started here, only the
# timer, so no research run begins now.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_DIR="${WALDOTRADER_UNIT_DIR:-$HOME/.config/systemd/user}"
STATE_DIR="${WALDOTRADER_STATE_DIR:-$HOME/.local/state/waldotrader}"
TIMER=waldotrader-research.timer
SERVICE=waldotrader-research.service

# Exact research line: an active Sunday 18:00 entry that runs scheduled_research.py.
# The Sunday 17:30 screener line, comments and every other line pass through.
filter_crontab() {
  awk '!($0 ~ /^[[:space:]]*0[[:space:]]+18[[:space:]]+\*[[:space:]]+\*[[:space:]]+0[[:space:]]/ && $0 ~ /scheduled_research\.py/)'
}

if [ "${1:-}" = "--filter-crontab" ]; then
  filter_crontab
  exit 0
fi

current_crontab() { crontab -l 2>/dev/null || true; }
cron_research_count() { current_crontab | filter_crontab_count; }
filter_crontab_count() {
  awk '($0 ~ /^[[:space:]]*0[[:space:]]+18[[:space:]]+\*[[:space:]]+\*[[:space:]]+0[[:space:]]/ && $0 ~ /scheduled_research\.py/) {n++} END {print n+0}'
}
timer_enabled() { [ "$(systemctl --user is-enabled "$TIMER" 2>/dev/null || true)" = "enabled" ]; }
timer_listed() { systemctl --user list-timers --all 2>/dev/null | grep -q "waldotrader-research"; }

echo "== install_research_timer =="
echo "Will: link $SERVICE and $TIMER into $UNIT_DIR, enable the timer (not the service),"
echo "      remove only the Sunday 18:00 research line from the crontab after saving a backup."

# Idempotent fast path.
if [ "$(cron_research_count)" = "0" ] && timer_enabled && timer_listed; then
  echo "Already installed: no research cron line, timer enabled. Nothing changed."
  exit 0
fi

for f in "$SERVICE" "$TIMER" run_scheduled_research.sh; do
  [ -e "$SCRIPT_DIR/$f" ] || { echo "ERROR: missing $SCRIPT_DIR/$f" >&2; exit 1; }
done

mkdir -p "$UNIT_DIR" "$STATE_DIR"

# 1. Link the units (refuse to clobber anything that is not already our link).
for f in "$SERVICE" "$TIMER"; do
  dest="$UNIT_DIR/$f"
  if [ -e "$dest" ] || [ -L "$dest" ]; then
    if [ "$(readlink -f "$dest")" != "$(readlink -f "$SCRIPT_DIR/$f")" ]; then
      echo "ERROR: $dest exists and is not our link; remove it first." >&2
      exit 1
    fi
  else
    ln -s "$SCRIPT_DIR/$f" "$dest"
    echo "Linked $dest"
  fi
done

# 2. Save the full crontab before touching it.
BACKUP=""
if [ "$(cron_research_count)" != "0" ]; then
  BACKUP="$STATE_DIR/crontab.before-research-timer.$(date +%Y%m%d-%H%M%S)"
  current_crontab > "$BACKUP"
  echo "Crontab saved: $BACKUP"
fi

rollback() {
  echo "ROLLBACK: restoring previous state" >&2
  systemctl --user disable --now "$TIMER" >/dev/null 2>&1 || true
  if [ -n "$BACKUP" ] && [ -s "$BACKUP" ]; then
    crontab "$BACKUP" || echo "ERROR: could not restore crontab from $BACKUP" >&2
  fi
}

# 3. Enable the timer first so the schedule is never absent, then drop the cron line.
systemctl --user daemon-reload
systemctl --user enable --now "$TIMER"
echo "Timer enabled."

if [ -n "$BACKUP" ]; then
  NEW="$(mktemp)"
  filter_crontab < "$BACKUP" > "$NEW"
  echo "Crontab diff (before -> after):"
  diff "$BACKUP" "$NEW" || true
  if ! crontab "$NEW"; then
    rm -f "$NEW"
    rollback
    exit 1
  fi
  rm -f "$NEW"
fi

# 4. Verify exactly one schedule is active.
if [ "$(cron_research_count)" != "0" ] || ! timer_enabled || ! timer_listed; then
  echo "ERROR: verification failed (cron lines: $(cron_research_count), enabled: $(timer_enabled && echo yes || echo no))" >&2
  rollback
  exit 1
fi

echo "Done. Research cron line removed; timer active:"
systemctl --user list-timers --all 2>/dev/null | grep -E "NEXT|waldotrader-research" || true
[ -n "$BACKUP" ] && echo "Undo with: bash $SCRIPT_DIR/uninstall_research_timer.sh (backup: $BACKUP)"
exit 0
