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
      echo "pass $pass $label $name $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
      flock /tmp/intellect-quiet.lock "$binary" jit_latency.cpp --label "$label" --compiler "$compiler" \
        --rounds "$rounds" --cache "cache-$label" > "pass$pass-$name-$label.csv"
    done
  done
done
