#!/bin/sh
# run.sh: expert_rows.c with the JIT's C flags, with and without the old
# e4m3 decode and -mllvm -slp-vectorize-hor=false, each timed on CPU 2.
# It fails unless all four give the same outputs. Run it under the machine's
# quiet lock.
cd "$(dirname "$0")" || exit 1
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
FLAGS="-std=c11 -O2 -fno-fast-math -ffp-contract=off -fno-math-errno -march=native -fno-unroll-loops -fPIC"
for decode in old new; do
  for flag in without with; do
    extra=
    [ $decode = old ] && extra="-include old_e4m3.h"
    [ $flag = with ] && extra="$extra -mllvm -slp-vectorize-hor=false"
    clang $FLAGS $extra -c -o "$WORK/kernel.o" expert_rows.c || exit 1
    clang -O2 -o "$WORK/harness" harness.c "$WORK/kernel.o" || exit 1
    line=$(taskset -c 2 "$WORK/harness") || exit 1
    echo "$decode decode, $flag the flag: $line"
    hash=${line##* }
    [ "${first:=$hash}" = "$hash" ] || { echo "the outputs differ from the first variant's" >&2; exit 1; }
  done
done
