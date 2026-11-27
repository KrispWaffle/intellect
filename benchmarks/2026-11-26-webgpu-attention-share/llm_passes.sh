#!/bin/bash
# llm_passes.sh MAIN_TREE HEAD_TREE OUT_DIR: the suite's llm program on WebGPU
# from two trees with release builds: one unrecorded run of each to warm the
# compile caches, then three passes, each holding the quiet lock exclusively
# and the GPU lock (locked.sh) for both sides, the side that runs first
# alternating. Writes OUT_DIR/{main,head}-PASS.txt and OUT_DIR/order.txt.
set -e
MAIN=$(realpath "$1") HEAD=$(realpath "$2") OUT=$(realpath -m "$3") HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
run() { (cd "$1" && build/release/intellect benchmarks/suite/llm.cpp --device webgpu 2>/dev/null | grep '^result'); }
"$HERE/locked.sh" bash -c "$(declare -f run); run '$MAIN' > /dev/null; run '$HEAD' > /dev/null"
: > "$OUT/order.txt"
for pass in 1 2 3; do
  if [ $((pass % 2)) = 1 ]; then order="main head"; else order="head main"; fi
  echo "pass $pass: $order" >> "$OUT/order.txt"
  "$HERE/locked.sh" bash -c "$(declare -f run); for side in $order; do
    if [ \$side = main ]; then tree='$MAIN'; else tree='$HEAD'; fi
    run \"\$tree\" > '$OUT'/\$side-$pass.txt; done"
done
cat "$OUT/order.txt"; head "$OUT"/main-*.txt "$OUT"/head-*.txt
