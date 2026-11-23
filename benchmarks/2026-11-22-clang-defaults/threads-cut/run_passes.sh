#!/bin/sh
# run_passes.sh: two passes of threads_cut.cpp at the machine's thread count,
# 10 rounds each. Each pass holds the machine's quiet lock exclusively and
# announces itself in /tmp/intellect-quiet.wanted while it waits for and holds
# the lock, as .claude/skills/verify/SKILL.md asks. The program compiles once,
# holding the lock shared, into a cache of its own. INTELLECT names the
# release build's intellect when it is not on PATH. Writes pass1.csv,
# pass2.csv, their logs, passes.log and summary.txt.
#
# Estimated from a 1-round run on a loaded machine: a round takes about 5.5 s,
# so each pass holds the lock for about a minute.
INTELLECT=${INTELLECT:-intellect}
case $INTELLECT in */*) INTELLECT=$(realpath "$INTELLECT") ;; esac
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
# Another timer is waiting for the machine: compile only after it is done.
while [ -n "$(find /tmp/intellect-quiet.wanted -mmin -45 2> /dev/null)" ]; do sleep 30; done
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" threads_cut.cpp \
  --stage "exp 4096" --cuts none --rounds 1 --b2b 1 --idle 1 > /dev/null || exit 1
failed=0
# Waits for another timer's request to go, deleting one older than 45 minutes,
# which a timer that died left behind, then makes this run's own.
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
run() {
  name=$1
  shift
  claim
  (
    trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    timeout 600 flock -x /tmp/intellect-quiet.lock \
      "$INTELLECT" --cache-dir "$CACHE" threads_cut.cpp "$@" --out "$name.csv" > "$name.log" 2>&1
  )
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(wc -l < "$name.csv") load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)" >> passes.log
}
for pass in 1 2; do
  run "pass$pass" --rounds 10
done
python3 summarize.py pass1.csv pass2.csv > summary.txt || failed=1
exit $failed
