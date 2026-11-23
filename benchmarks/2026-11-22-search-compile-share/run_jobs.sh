#!/bin/sh
# run_jobs.sh: jobs.cpp with one compile job and four, alternated, five runs
# each, into jobs.csv. Every run starts from an empty JIT cache and holds
# /tmp/intellect-quiet.lock exclusively, after announcing itself in
# /tmp/intellect-quiet.wanted. INTELLECT names a Release build's intellect
# that has ScheduleSearchOptions::compile_jobs. Do not wrap this script in a
# lock: it takes it itself.
set -u
INTELLECT=${INTELLECT:?set INTELLECT to a release intellect}
cd "$(dirname "$0")"
WORK=$(mktemp -d) || exit 1
OWN_WANTED=0
cleanup() { [ $OWN_WANTED = 1 ] && rm -f /tmp/intellect-quiet.wanted; rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 1' INT TERM
"$INTELLECT" --cache-dir "$WORK/program" jobs.cpp > "$WORK/compile.log" 2>&1
PROGRAM=$(echo "$WORK/program"/*/program)
[ -x "$PROGRAM" ] || { cat "$WORK/compile.log"; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
ROUNDS=${ROUNDS:-1 2 3 4 5}
BACKENDS=${BACKENDS:-c-gcc c-clang llvm}
CASES=${CASES:-matmul transformer}
OUT=${OUT:-jobs.csv}
[ -f "$OUT" ] || echo "round,backend,case,jobs,seconds,measured,rejected,load1" > "$OUT"

announce() {
  while :; do
    if [ -e /tmp/intellect-quiet.wanted ] && [ -z "$(find /tmp/intellect-quiet.wanted -mmin +45 2>/dev/null)" ]; then
      sleep 20
      continue
    fi
    [ -e /tmp/intellect-quiet.wanted ] && rm -f /tmp/intellect-quiet.wanted
    ( set -C; : > /tmp/intellect-quiet.wanted ) 2>/dev/null && break
  done
  OWN_WANTED=1
}

row() {
  round=$1 backend=$2 kind=$3 jobs=$4
  rm -rf "$WORK/jit"
  announce
  exec 9>/tmp/intellect-quiet.lock
  flock -x 9
  load=$(cut -d' ' -f1 /proc/loadavg)
  "$PROGRAM" "$backend" "$kind" "$jobs" "$WORK/jit" > "$WORK/out" 2> "$WORK/err" 9>&-
  status=$?
  exec 9>&-
  rm -f /tmp/intellect-quiet.wanted
  OWN_WANTED=0
  if [ $status -ne 0 ]; then
    echo "round $round $backend $kind $jobs: exit $status" >&2
    cat "$WORK/err" >&2
    return 1
  fi
  IFS=, read -r _ _ _ seconds measured rejected < "$WORK/out"
  echo "$round,$backend,$kind,$jobs,$seconds,$measured,$rejected,$load" >> "$OUT"
}

failed=0
for kind in $CASES; do
  for backend in $BACKENDS; do
    for round in $ROUNDS; do
      if [ $((round % 2)) = 1 ]; then order="1 4"; else order="4 1"; fi
      for jobs in $order; do
        row "$round" "$backend" "$kind" "$jobs" || failed=1
      done
    done
  done
done
exit $failed
