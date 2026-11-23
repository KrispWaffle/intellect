#!/bin/sh
# Counts packed (mulps) and scalar (mulss) multiplies and stack accesses in
# epilogue.cpp's matmul stage, fused and split, as GCC and clang compile it
# with the JIT's C flags. INTELLECT names a Release intellect built with
# knobs.patch.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
FLAGS="-std=c11 -O2 -fno-fast-math -ffp-contract=off -fno-math-errno -fPIC"
for form in fused split; do
  if [ $form = split ]; then export INTELLECT_FUSE_OFF=matmul-epilogue; fi
  "$INTELLECT" emit epilogue.cpp 1 2>/dev/null | sed -n '/^void kernel_stage_0/,/^}/p' > "$WORK/$form.c"
  [ -s "$WORK/$form.c" ] || { echo "emit wrote no kernel_stage_0"; exit 1; }
  for cc in gcc clang "clang -march=native" "gcc -march=native"; do
    $cc $FLAGS -S -o "$WORK/$form.s" "$WORK/$form.c" || exit 1
    echo "$form, $cc: mulps $(grep -c mulps "$WORK/$form.s"), mulss $(grep -c mulss "$WORK/$form.s"), stack $(grep -c 'rsp)' "$WORK/$form.s")"
  done
done
