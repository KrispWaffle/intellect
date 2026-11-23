#!/bin/sh
# Usage: BASE=<main's intellect> NEW=<this branch's intellect> ./jit_passes.sh
# Times benchmarks/2026-11-19-jit-in-memory/jit_latency.cpp: main with GCC,
# main with clang and this branch with clang, twice each, 10 rounds after one
# warm-up, the three alternating. Each run holds the quiet lock exclusively,
# after creating /tmp/intellect-quiet.wanted so shared holders drain first.
set -eu
cd "$(dirname "$0")"
program=../2026-11-19-jit-in-memory/jit_latency.cpp
rounds=10
for binary in "$BASE" "$NEW"; do
  flock -s /tmp/intellect-quiet.lock "$binary" "$program" --label warm --compiler /usr/bin/clang \
    --rounds 1 --cache "cache-warm" > /dev/null
done
run() {
  label=$1; binary=$2; compiler=$3; out=$4
  (
    while [ -e /tmp/intellect-quiet.wanted ] && find /tmp/intellect-quiet.wanted -mmin -45 | grep -q .; do sleep 10; done
    set -C; : > /tmp/intellect-quiet.wanted
    trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    flock /tmp/intellect-quiet.lock sh -c 'echo "$1 $(date -u +%FT%TZ) load $(cut -d" " -f1-3 /proc/loadavg)" >> jit-passes.log
      exec "$2" "$3" --label "$4" --compiler "$5" --rounds "$6" --cache "cache-$4"' \
      sh "$out" "$binary" "$program" "$label" "$compiler" "$rounds" > "$out"
  )
}
for pass in 1 2; do
  run main-gcc "$BASE" /usr/bin/gcc "jit-pass$pass-main-gcc.csv"
  run main-clang "$BASE" /usr/bin/clang "jit-pass$pass-main-clang.csv"
  run new-clang "$NEW" /usr/bin/clang "jit-pass$pass-new-clang.csv"
done
rm -rf cache-*
