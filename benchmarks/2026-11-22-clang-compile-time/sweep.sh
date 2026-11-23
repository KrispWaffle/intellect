#!/bin/sh
# Usage: sweep.sh SOURCES ROUNDS > sweep.csv
# SOURCES holds layer/, kernel/ and train/ from keep_sources.cpp. Each round
# runs every configuration once, so drift affects all alike. Run it under
# the quiet lock held exclusively; it takes no lock itself.
set -eu
src=$1; rounds=$2
here=$(dirname "$0")
layer=$(ls "$src"/layer/*/program.c); kernel=$(ls "$src"/kernel/*/kernel.c); train=$(ls "$src"/train/*/program.c)
empty=$(mktemp --suffix=.c); echo 'void f(void) {}' > "$empty"
run() { python3 "$here/split_compile.py" "$@" | sed "s/^/$r,/"; }
echo "sweep_round,label,compiler,flags,parts,round,wall_ms,cpu_ms"
echo "# $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >&2
r=1
while [ $r -le "$rounds" ]; do
  for cc in clang gcc; do run empty "$empty" /usr/bin/$cc 1 1; done
  for p in 1 2 3 6; do run layer "$layer" /usr/bin/clang $p 1; done
  for p in 1 6; do run layer "$layer" /usr/bin/gcc $p 1; done
  for p in 1 2 4 8 16; do run train "$train" /usr/bin/clang $p 1; done
  for p in 1 8 16; do run train "$train" /usr/bin/gcc $p 1; done
  for p in 1 8 16; do run kernel "$kernel" /usr/bin/gcc $p 1; done
  for p in 2 4 8 16; do run kernel "$kernel" /usr/bin/clang $p 1; done
  for f in "" -fno-unroll-loops -fno-vectorize -fno-slp-vectorize -O1 -march=native; do
    run kernel "$kernel" /usr/bin/clang 1 1 $f
  done
  run kernel "$kernel" /usr/bin/clang 1 1 -march=native -mprefer-vector-width=256
  r=$((r + 1))
done
echo "# $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >&2
rm -f "$empty"
