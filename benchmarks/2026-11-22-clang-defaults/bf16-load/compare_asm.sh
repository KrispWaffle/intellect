#!/bin/sh
# compare_asm.sh: whether clang emits different code for the halves and shift
# forms of bf16_load.cpp's four kernels. Captures each pair's source with
# `intellect emit`, compiles both to assembly with the JIT's C flags
# (src/runtime/jit.cpp, common_args), with and without its host flags, and
# prints how many assembly lines differ, ignoring the .file line. Exits 1 if
# any pair differs. Holds the quiet lock shared; CLANG and INTELLECT override
# /usr/bin/clang and intellect on PATH.
INTELLECT=${INTELLECT:-intellect}
case $INTELLECT in */*) INTELLECT=$(realpath "$INTELLECT") ;; esac
CLANG=${CLANG:-/usr/bin/clang}
cd "$(dirname "$0")" || exit 1
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
while [ -n "$(find /tmp/intellect-quiet.wanted -mmin -45 2> /dev/null)" ]; do sleep 30; done
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$WORK/cache" emit bf16_load.cpp \
  --layers 2 --samples 1 > "$WORK/emit.txt" 2> "$WORK/log.txt" || { cat "$WORK/log.txt"; exit 1; }
awk -v dir="$WORK" '/^\/\/ Captured kernel/ { n++; f = sprintf("%s/k%d.c", dir, n) } n { print > f }' "$WORK/emit.txt"
cases=$(grep '^# ' "$WORK/log.txt" | sed 's/^# //; s/: .*//')
[ "$(ls "$WORK"/k*.c | wc -l)" -eq 8 ] && [ "$(echo "$cases" | wc -l)" -eq 4 ] ||
  { echo "compare_asm: expected 4 cases of 2 kernels, got: $cases"; ls "$WORK"; exit 1; }
"$CLANG" --version | head -1
status=0
for flags in "" "-march=native -fno-unroll-loops"; do
  echo "flags: -std=c11 -O2 -fno-fast-math -ffp-contract=off -fno-math-errno $flags -fPIC"
  i=1
  echo "$cases" | while read -r name; do
    for k in $i $((i + 1)); do
      grep -q '<< 16' "$WORK/k$k.c"
      [ $? -eq $((k - i == 1 ? 0 : 1)) ] || { echo "compare_asm: kernel $k is not the expected form"; exit 1; }
      # shellcheck disable=SC2086
      "$CLANG" -std=c11 -O2 -fno-fast-math -ffp-contract=off -fno-math-errno $flags -fPIC -S \
        -o "$WORK/k$k.s" "$WORK/k$k.c" || exit 1
    done
    lines=$(diff "$WORK/k$i.s" "$WORK/k$((i + 1)).s" | grep '^[<>]' | grep -vc '\.file')
    echo "  $name: $lines assembly lines differ"
    [ "$lines" -eq 0 ] || exit 1
    i=$((i + 2))
  done || status=1
done
exit $status
