#!/bin/sh
# For each plan TIMES (compare_times.py's output) marks DIFFER, prints the
# outputs of both builds through bits.cpp and the elements that differ:
# compare_bits.sh TIMES BEFORE_INTELLECT AFTER_INTELLECT
TIMES=$(realpath "${1:?usage: compare_bits.sh TIMES BEFORE AFTER}")
BEFORE=$(realpath "${2:?}")
AFTER=$(realpath "${3:?}")
cd "$(dirname "$0")"
grep "bits DIFFER" "$TIMES" | cut -f1-3 | while IFS="$(printf '\t')" read -r key backend mode; do
  gpu=""; case $backend in CUDA|WGSL) gpu="flock /tmp/intellect-gpu.lock" ;; esac
  flock -s /tmp/intellect-quiet.lock $gpu "$BEFORE" bits.cpp "$key" "$backend" "$mode" > before.bits 2>&1
  flock -s /tmp/intellect-quiet.lock $gpu "$AFTER" bits.cpp "$key" "$backend" "$mode" > after.bits 2>&1
  python3 - "$key $backend $mode" before.bits after.bits <<'PY'
import struct, sys
def read(p):
    return [line.split() for line in open(p) if line[:1].isdigit()]
b, a = read(sys.argv[2]), read(sys.argv[3])
def ordered(h):
    u = int(h, 16)
    return u if u < 0x80000000 else 0x80000000 - u
nan = lambda h: (int(h, 16) & 0x7f800000) == 0x7f800000 and int(h, 16) & 0x7fffff
diff = [(x, y) for x, y in zip(b, a) if x[1] != y[1]]
nans = sum(1 for x, y in diff if nan(x[1]) and nan(y[1]))
ulps = [abs(ordered(x[1]) - ordered(y[1])) for x, y in diff if not (nan(x[1]) and nan(y[1]))]
print(f"{sys.argv[1]}: {len(diff)} of {len(b)} elements differ, {nans} only in a NaN's bits, "
      f"largest other difference {max(ulps) if ulps else 0} ulp")
PY
done
rm -f before.bits after.bits
