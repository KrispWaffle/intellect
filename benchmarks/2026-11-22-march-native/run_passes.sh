#!/bin/sh
# run_passes.sh: two passes of march_sweep.cpp, each at 16 threads and at 1.
# Each run holds the machine's quiet lock exclusively, so no build, test or
# other benchmark overlaps it, and announces itself in
# /tmp/intellect-quiet.wanted while it waits for and holds the lock, as
# .claude/skills/verify/SKILL.md asks. The program compiles once, holding the
# lock shared, into a cache of its own. INTELLECT names the release build's intellect
# when it is not on PATH. Holding the lock, a run first waits up to 5 minutes for
# the one-minute load to fall below QUIET_LOAD (1.5), since a build that just
# released the lock still holds the average up, and passes.log records the
# load it started at.
#
# Estimated from --samples 1 runs of every case, plus 6 more batches per variant:
# a 16-thread run takes about 1.6 minutes and a 1-thread run about 2, so the
# four runs hold the lock for about 8 minutes. Compiling the transformer step's
# six variants takes about half of each run.
INTELLECT=${INTELLECT:-intellect}
QUIET_LOAD=${QUIET_LOAD:-1.5}
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" march_sweep.cpp --case none > /dev/null || exit 1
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
    flock -x /tmp/intellect-quiet.lock sh -c '
      waited=0
      while [ $waited -lt 300 ] && awk -v max="$1" "{ exit !(\$1 >= max) }" /proc/loadavg; do
        sleep 10
        waited=$((waited + 10))
      done
      echo "$2: start load $(cut -d" " -f1-3 /proc/loadavg) after $waited s" >> passes.log
      shift 2
      exec "$@"' sh "$QUIET_LOAD" "$name" \
      "$INTELLECT" --cache-dir "$CACHE" march_sweep.cpp "$@" --out "$name.csv" > "$name.log" 2>&1
  )
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(wc -l < "$name.csv") load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)" >> passes.log
}
# VARIANTS and PREFIX run another set of variants into files of their own,
# such as VARIANTS=native,native-nounroll PREFIX=unroll-.
for pass in 1 2; do
  run "${PREFIX:-}cpu16-pass$pass" --threads 16 ${VARIANTS:+--variants "$VARIANTS"}
  run "${PREFIX:-}cpu1-pass$pass" --threads 1 ${VARIANTS:+--variants "$VARIANTS"}
done
exit $failed
