#!/bin/sh
# Runs step_before and step_after alternately, 5 times each, into bench.out.
cd "$(dirname "$0")"
export INTELLECT_DAWN=$PWD/libupload_counter.so
uptime > bench.out
for i in 1 2 3 4 5; do
  for side in before after; do
    echo "== $side run $i" >> bench.out
    timeout 300 ./step_$side >> bench.out 2>&1 || echo "$side run $i failed: $?" >> bench.out
  done
done
uptime >> bench.out
