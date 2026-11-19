#!/bin/sh
# Usage: BASE=<main's intellect> NEW=<this branch's intellect> ./run_passes.sh COMPILER...
# Times each binary twice per compiler, 10 rounds each, alternating binaries,
# each run holding the machine's quiet lock exclusively.
set -eu
cd "$(dirname "$0")"
rounds=10
for compiler in "$@"; do
  name=$(basename "$compiler")
  for binary in "$BASE" "$NEW"; do
    # Builds the program for this binary, outside the timing lock.
    flock -s /tmp/intellect-quiet.lock "$binary" jit_latency.cpp --label warm --compiler "$compiler" \
      --rounds 1 --cache "cache-warm" > /dev/null
  done
  for pass in 1 2; do
    for label in base new; do
      if [ "$label" = base ]; then binary=$BASE; else binary=$NEW; fi
      flock /tmp/intellect-quiet.lock sh -c 'echo "$1 $(date -u +%FT%TZ) load $(cut -d" " -f1-3 /proc/loadavg)" >> passes.log
        exec "$2" jit_latency.cpp --label "$3" --compiler "$4" --rounds "$5" --cache "cache-$3"' \
        sh "pass $pass $label $name" "$binary" "$label" "$compiler" "$rounds" > "pass$pass-$name-$label.csv"
    done
  done
done
