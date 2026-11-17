#!/bin/bash
# asm_diff.sh DIR: for each kernel lane_vectorizer.cpp --dump wrote to DIR,
# whether the attribute changes GCC's assembly at the JIT's flags, as
# "same" or "lines/stack accesses without -> with", for every compiler named
# in GCCS (default gcc). A compiler the guard leaves out must see one source:
# PREPROCESS names those, and a kernel whose two sources preprocess
# differently there prints DIFFERS.
#   GCCS="gcc $HOME/gcc14/bin/gcc" PREPROCESS="clang-18 gcc-15" ./asm_diff.sh dump
F="-O2 -fno-fast-math -ffp-contract=off -fno-math-errno -fPIC"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for w in "$1"/*.with.c; do
  n=$(basename "$w" .with.c); o="$1/$n.without.c"; line="$n"
  for cc in ${GCCS:-gcc}; do
    $cc $F -S "$w" -o "$T/w.s" && $cc $F -S "$o" -o "$T/o.s" || exit 1
    v=$($cc -dumpfullversion)
    if diff -q <(grep -v '^\s*\.file' "$T/w.s") <(grep -v '^\s*\.file' "$T/o.s") > /dev/null; then
      line="$line gcc$v:same"
    else
      line="$line gcc$v:$(wc -l < "$T/o.s")/$(grep -c '(%rsp)' "$T/o.s")->$(wc -l < "$T/w.s")/$(grep -c '(%rsp)' "$T/w.s")"
    fi
  done
  for cc in $PREPROCESS; do
    if cmp -s <($cc -E -P "$w") <($cc -E -P "$o"); then line="$line $(basename $cc):one-source"
    else line="$line $(basename $cc):DIFFERS"; fi
  done
  echo "$line"
done
