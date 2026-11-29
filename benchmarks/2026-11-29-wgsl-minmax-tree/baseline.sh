#!/bin/bash
# Times the scalar plan (Baseline) of the two large shapes with one build, to
# compare with the tree's lines in the same results file.
# Usage: baseline.sh INTELLECT RESULTS
set -u
BIN=$(realpath "${1:?usage: baseline.sh INTELLECT RESULTS}")
OUT=$(realpath "${2:?usage: baseline.sh INTELLECT RESULTS}")
cd "$(dirname "$0")"
wanted=/tmp/intellect-quiet.wanted
release_wanted() { [ "$(cat "$wanted" 2>/dev/null)" = "$$" ] && rm -f "$wanted"; }
trap release_wanted EXIT
trap 'exit 1' INT TERM
until echo $$ > "$wanted.$$" && ln "$wanted.$$" "$wanted" 2>/dev/null; do
  rm -f "$wanted.$$"
  echo "$(date +%T) waiting for timer $(cat "$wanted" 2>/dev/null) to finish"
  sleep 30
done
rm -f "$wanted.$$"
for shape in "256 4096" "1 1048576"; do
  key="baseline after min $shape"
  grep -q "^$key:" "$OUT" && continue
  echo "$(date +%T) waiting for the quiet and GPU locks: $key"
  result=$(timeout 600 flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock "$BIN" reduce.cpp min $shape 200 baseline 2>&1 | grep "^min \[")
  [ -n "$result" ] && echo "$key: $result" >> "$OUT" || { echo "$key failed"; exit 1; }
done
