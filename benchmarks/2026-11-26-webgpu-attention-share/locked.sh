#!/bin/bash
# locked.sh CMD...: runs CMD holding the quiet lock exclusively and then the
# GPU lock, after asking for a quiet window with /tmp/intellect-quiet.wanted
# (.claude/skills/verify/SKILL.md, "Share the machine"). Waits while another
# timer's request is younger than 45 minutes.
W=/tmp/intellect-quiet.wanted
while :; do
  if [ -e "$W" ] && [ -z "$(find "$W" -mmin +45 2>/dev/null)" ]; then sleep 1; continue; fi
  [ -e "$W" ] && rm -f "$W"
  echo $$ > "$W.$$" && ln "$W.$$" "$W" 2>/dev/null && { rm -f "$W.$$"; break; }
  rm -f "$W.$$"; sleep 1
done
cleanup() { [ "$(cat "$W" 2>/dev/null)" = "$$" ] && rm -f "$W"; }
trap cleanup EXIT
trap 'exit 1' INT TERM
flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
  { date -u; uptime; nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } >&2
  "$@"' locked "$@"
