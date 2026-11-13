#!/bin/sh
# ablation.sh: times five ways to write the 64x64 register tile's copies and
# steps and writes ablation.csv, then two ways to store a transposed operand's
# tile and writes ablation-transposed.csv. register-tile-dealt-copies.cu is the kernel
# the lowering generated while it dealt every copy in a loop; the other
# variants are that source and today's with their unroll pragmas added or
# removed. INTELLECT names the release build's intellect when it is not on PATH.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
"$INTELLECT" ablation.cpp --print > "$WORK/own-unrolled.cu" || exit 1
grep -q '#pragma unroll 16' "$WORK/own-unrolled.cu" || { echo "the generated steps are not unrolled"; exit 1; }
sed '/#pragma unroll 16/d' "$WORK/own-unrolled.cu" > "$WORK/own-looped.cu"
sed '/#pragma unroll$/d' register-tile-dealt-copies.cu > "$WORK/plain-looped.cu"
sed 's/^\( *\)\(for (int i112 = 0; i112 < 16; i112++) {\)$/#pragma unroll 16\n\1\2/' \
  register-tile-dealt-copies.cu > "$WORK/dealt-unrolled.cu"
grep -q '#pragma unroll 16' "$WORK/dealt-unrolled.cu" || { echo "no step loop to unroll"; exit 1; }
echo "copies,steps,tile64_ms,variant_ms" > ablation.csv
run() {
  times=$(flock /tmp/intellect-gpu.lock "$INTELLECT" ablation.cpp "$3") || exit 1
  echo "$1,$2,$times" >> ablation.csv
}
run "plain loop" "loop" "$WORK/plain-looped.cu"
run "unrolled loop" "loop" register-tile-dealt-copies.cu
run "unrolled loop" "unrolled" "$WORK/dealt-unrolled.cu"
run "own instructions" "loop" "$WORK/own-looped.cu"
run "own instructions" "unrolled" "$WORK/own-unrolled.cu"
cat ablation.csv
# The same matmul with its right operand read in place through transpose:
# transposed-tile-operand-order.cu is the kernel the lowering generated while
# it stored that operand's tile in the operand's order.
echo "tile_storage,tile64_ms,variant_ms" > ablation-transposed.csv
view() {
  times=$(flock /tmp/intellect-gpu.lock "$INTELLECT" ablation.cpp --transposed $2) || exit 1
  echo "$1,$times" >> ablation-transposed.csv
}
view "operand order" transposed-tile-operand-order.cu
view "column innermost and turned by the step"
cat ablation-transposed.csv
