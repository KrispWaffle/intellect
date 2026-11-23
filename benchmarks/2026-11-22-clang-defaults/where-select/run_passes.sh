#!/bin/sh
# run_passes.sh OUT: times where_select.cpp's C kernels in texts A, N and B
# with this tree's clang JIT, two timed passes into OUT/pass1.csv and
# OUT/pass2.csv, as ../../2026-11-19-where-select timed two passes per side.
# Then: python3 analyze.py OUT > OUT/analysis.txt
#
# It compiles the program and checks that it refuses a wrong timed batch,
# then runs one untimed pass (OUT/warm.csv) that fills the JIT cache, all
# under the shared quiet lock. Each timed pass holds the quiet lock
# exclusively, announced in /tmp/intellect-quiet.wanted as
# .claude/skills/verify/SKILL.md asks. The original also waited for three
# quiet checks 30 s apart; the exclusive lock stands in for them here, and
# passes.log records the load before and after each pass.
#
# INTELLECT names the CLI (default: the worktree's build/release-new).
# QUIET_LOCK=-s times under the shared lock without announcing, and SAMPLES
# overrides the 9 samples per row, for a proof run only.
#
# Hold estimate: under a minute per pass, inferred from 48 rows of 9 samples
# of about 20 ms each plus loading the cached kernels.
OUT=${1:?usage: run_passes.sh OUT}
cd "$(dirname "$0")" || exit 1
INTELLECT=$(realpath "${INTELLECT:-../../../build/release-new/intellect}") || exit 1
QUIET_LOCK=${QUIET_LOCK:--x}
SAMPLES=${SAMPLES:-9}
mkdir -p "$OUT" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT

flock -s /tmp/intellect-quiet.lock timeout 15m "$INTELLECT" --cache-dir "$CACHE" where_select.cpp --none \
  > "$OUT/compile.log" 2>&1 || { cat "$OUT/compile.log"; exit 1; }
flock -s /tmp/intellect-quiet.lock timeout 10m "$INTELLECT" --cache-dir "$CACHE" where_select.cpp --reject C \
  > /dev/null 2> "$OUT/reject.log"
status=$?
grep -q "sigmoid on C, text N: a timed batch's output differs from its first output" "$OUT/reject.log" &&
  [ $status -eq 1 ] || { echo "the wrong batch was not refused (exit $status):"; cat "$OUT/reject.log"; exit 1; }
flock -s /tmp/intellect-quiet.lock timeout 15m "$INTELLECT" --cache-dir "$CACHE" where_select.cpp --samples 0 \
  > "$OUT/warm.csv" 2> "$OUT/warm.log" || { echo "the untimed pass failed:"; cat "$OUT/warm.log"; exit 1; }

# Waits for another timer's request to go, deleting one older than 45 minutes,
# which a timer that died left behind, then makes this run's own.
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
failed=0
for pass in 1 2; do
  [ "$QUIET_LOCK" = -x ] && claim
  before=$(cut -d' ' -f1-3 /proc/loadavg)
  (
    [ "$QUIET_LOCK" = -x ] && trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    flock "$QUIET_LOCK" /tmp/intellect-quiet.lock timeout 10m \
      "$INTELLECT" --cache-dir "$CACHE" where_select.cpp --samples "$SAMPLES" > "$OUT/pass$pass.csv" 2> "$OUT/pass$pass.log"
  )
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "pass$pass: exit $status rows $(tail -n +2 "$OUT/pass$pass.csv" | wc -l) samples $SAMPLES lock $QUIET_LOCK" \
    "load before $before after $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)" >> "$OUT/passes.log"
done
exit $failed
