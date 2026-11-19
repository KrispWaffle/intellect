#!/bin/sh
# Usage: steps.sh KERNEL_DIR PROGRAM_DIR OUT_DIR COMPILER
# Times each step of a shared-library build and an object build, 5 runs each,
# printing compiler,step,microseconds.
set -eu
K=$1; P=$2; out=$3; cc=$4
F="-std=c11 -O2 -fno-fast-math -ffp-contract=off -fno-math-errno -fPIC"
t() { name=$1; shift; for i in 1 2 3 4 5; do s=$(date +%s%N); "$@" >/dev/null 2>&1; e=$(date +%s%N); echo "$cc,$name,$(( (e - s) / 1000 ))"; done; }
cd $out
t kernel_compile $cc $F -c $K/kernel.c -o k.o
t entry_compile $cc $F -c $K/entry.c -o e.o
t kernel_link $cc $F -shared -Wl,-Bsymbolic k.o e.o -o k.so -lm
t kernel_old $cc $F -shared -Wl,-Bsymbolic $K/kernel.c $K/entry.c -o k2.so -lm
t program_compile $cc $F -c $P/program.c -o p.o
t program_link $cc $F -shared -Wl,-Bsymbolic p.o -o p.so -lm
