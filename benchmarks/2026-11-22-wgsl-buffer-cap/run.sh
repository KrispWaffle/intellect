#!/bin/sh
# run.sh CHECKOUT: CHECKOUT has cap.patch applied and a release build. Lists
# every plan with the browser's cap (7 reads) and the RTX 5070's own limit (15),
# writes their difference to results-sweep-diff.txt, then times each plan that
# differs on Dawn, 3 rounds alternating the caps, into results-plans.txt.
# Takes no lock; run it holding the quiet lock exclusively and the GPU lock.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$1"
for cap in 7 15; do
  INTELLECT_EXP_WGSL_READS=$cap build/release/intellect "$HERE/sweep.cpp" 2>/dev/null > "$HERE/plans-$cap.txt"
done
diff "$HERE/plans-7.txt" "$HERE/plans-15.txt" > "$HERE/results-sweep-diff.txt" || true
grep '^<' "$HERE/results-sweep-diff.txt" | cut -c3- | cut -f1 > "$HERE/changed.txt" || true
if [ ! -s "$HERE/changed.txt" ]; then
  echo "no plan differs between the caps: is cap.patch applied?" >&2
  exit 1
fi
: > "$HERE/results-plans.txt"
for round in 1 2 3; do
  for cap in 7 15; do
    tr '\n' '\0' < "$HERE/changed.txt" |
      INTELLECT_EXP_WGSL_READS=$cap xargs -0 build/release/intellect "$HERE/sweep.cpp" --time 2>/dev/null \
        > "$HERE/round.txt"
    sed "s/^/round=$round cap=$cap\t/" "$HERE/round.txt" >> "$HERE/results-plans.txt"
  done
done
rm "$HERE/plans-7.txt" "$HERE/plans-15.txt" "$HERE/changed.txt" "$HERE/round.txt"
