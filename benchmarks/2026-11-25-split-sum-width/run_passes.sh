#!/bin/sh
# run_passes.sh BASE NEW: ../2026-11-22-clang-defaults/split-sums/split_sums.cpp
# built with two intellects, the one before this change and the one with it,
# three one-thread passes each, taking turns, into base-passN.csv and
# new-passN.csv.
#
# Each program compiles once and warms its kernels holding the quiet lock
# shared, into a JIT cache of its own, so a timed pass starts no compiler.
# Each timed pass holds the lock exclusively and announces itself in
# /tmp/intellect-quiet.wanted, as .claude/skills/verify/SKILL.md asks.
# PASS_TIMEOUT (default 15m) stops a pass that hangs.
BASE=$(realpath -e "${1:?usage: run_passes.sh BASE_INTELLECT NEW_INTELLECT}") || exit 1
NEW=$(realpath -e "${2:?usage: run_passes.sh BASE_INTELLECT NEW_INTELLECT}") || exit 1
cd "$(dirname "$0")" || exit 1
SOURCE=../2026-11-22-clang-defaults/split-sums/split_sums.cpp
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
wait_for_timers() {
  while [ -n "$(find /tmp/intellect-quiet.wanted -mmin -45 2> /dev/null)" ]; do
    sleep 30
  done
}
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
for side in base new; do
  intellect=$BASE; [ $side = new ] && intellect=$NEW
  export XDG_CACHE_HOME="$CACHE/$side/xdg"
  wait_for_timers
  flock -s /tmp/intellect-quiet.lock "$intellect" --cache-dir "$CACHE/$side" "$SOURCE" --set none > compile.log 2>&1
  program=$(echo "$CACHE/$side"/*/program)
  [ -x "$program" ] || { cat compile.log; echo "expected one compiled program, found: $program"; exit 1; }
  rm -f compile.log
  wait_for_timers
  flock -s /tmp/intellect-quiet.lock "$program" --samples 0 --set all > warm.log 2>&1 || { cat warm.log; exit 1; }
  rm -f warm.log
done
failed=0
: > passes.log
for pass in 1 2 3; do
  for side in base new; do
    export XDG_CACHE_HOME="$CACHE/$side/xdg"
    program=$(echo "$CACHE/$side"/*/program)
    claim
    (
      trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
      trap 'exit 1' INT TERM
      flock -x /tmp/intellect-quiet.lock \
        timeout "${PASS_TIMEOUT:-15m}" "$program" --set all --out "$side-pass$pass.csv" > "$side-pass$pass.log" 2>&1
    )
    status=$?
    [ $status -eq 0 ] || failed=1
    echo "$side-pass$pass: exit $status rows $(tail -n +2 "$side-pass$pass.csv" 2> /dev/null | wc -l) load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)" >> passes.log
  done
done
exit $failed
