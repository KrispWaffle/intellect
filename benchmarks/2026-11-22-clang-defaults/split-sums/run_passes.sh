#!/bin/sh
# run_passes.sh: split_sums.cpp on clang-compiled C and LLVM kernels (#169),
# for how many partial sums Default gives a CPU row sum and from how many
# terms. Three one-thread passes, as ../../2026-11-14-cpu-split-sums ran.
#
# The program compiles once, holding the quiet lock shared, and every kernel
# compiles and passes its bit checks in a warm run that also holds it shared,
# into a JIT cache of the script's own, so the timed passes start no compiler.
# Each timed pass holds the lock exclusively and announces itself in
# /tmp/intellect-quiet.wanted while it waits for and holds the lock, as
# .claude/skills/verify/SKILL.md asks. The program takes no lock itself.
# INTELLECT names the release build's intellect when it is not on PATH;
# PASS_TIMEOUT (default 15m) stops a pass that hangs.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
# The kernels' cache: the shared one evicts the least recently used past
# 512 MiB, which other jobs could do between the warm runs and the passes.
export XDG_CACHE_HOME="$CACHE/xdg"
# A job that takes the lock shared waits while a timer's request is fresh.
wait_for_timers() {
  while [ -n "$(find /tmp/intellect-quiet.wanted -mmin -45 2> /dev/null)" ]; do
    sleep 30
  done
}
# Waits for another timer's request to go, deleting one older than 45 minutes,
# which a timer that died left behind, then makes this run's own.
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
wait_for_timers
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" split_sums.cpp --set none > compile.log 2>&1
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
warm() {
  wait_for_timers
  flock -s /tmp/intellect-quiet.lock "$PROGRAM" --samples 0 "$@" > warm.log 2>&1 || { cat warm.log; exit 1; }
  rm -f warm.log
}
warm --set all
failed=0
run() {
  name=$1
  shift
  claim
  (
    trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    flock -x /tmp/intellect-quiet.lock \
      timeout "${PASS_TIMEOUT:-15m}" "$PROGRAM" "$@" --out "$name.csv" > "$name.log" 2>&1
  )
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(tail -n +2 "$name.csv" 2> /dev/null | wc -l) load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)" >> passes.log
}
for pass in 1 2 3; do
  run "pass$pass" --set all
done
exit $failed
