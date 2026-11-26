#!/bin/bash
# Checks that compare.py fails on every input that compares nothing or less
# than it should, built from a good run's files: no runs, no Nerve run, a Nerve
# path with no CUDA run, a file with a position missing, a logit Nerve wrote
# differently from CUDA, a NaN logit, and a run that decoded other tokens.
#   rejects.sh <model dir> <dir with cuda-cached, nerve-cached logits>
set -u
here=$(cd "$(dirname "$0")" && pwd)
model=$1 runs=$(realpath "$2")
prompt_tokens=21 decoded_tokens=40
positions=$((prompt_tokens + decoded_tokens))
python=${TORCH_PYTHON:-/home/user1/.cache/intellect-test-prereqs/torch-venv/bin/python}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$python" -I - "$runs/nerve-cached.logits" "$work" <<'PY' || exit 1
import struct, sys
from pathlib import Path
data = bytearray(Path(sys.argv[1]).read_bytes())
out = Path(sys.argv[2])
positions, vocab = struct.unpack_from("<ii", data)
rows = 8 + 4 * positions
short = bytearray(struct.pack("<ii", positions - 1, vocab)) + data[8:8 + 4 * (positions - 1)] + data[rows:rows + 4 * vocab * (positions - 1)]
(out / "short.logits").write_bytes(short)
flipped = bytearray(data)
flipped[rows + 4 * 1234] ^= 1
(out / "flipped.logits").write_bytes(flipped)
nan = bytearray(data)
nan[rows + 4 * 99:rows + 4 * 100] = struct.pack("<f", float("nan"))
(out / "nan.logits").write_bytes(nan)
other = bytearray(data)
struct.pack_into("<i", other, 8 + 4 * (positions - 1), struct.unpack_from("<i", other, 8 + 4 * (positions - 1))[0] + 1)
(out / "other-tokens.logits").write_bytes(other)
PY
cuda=cuda:cached:$runs/cuda-cached.logits nerve=nerve:cached:$runs/nerve-cached.logits
failed=0
expect_failure() {
  local what=$1
  shift
  if "$python" -I "$here/compare.py" "$model" "$positions" "$@" > "$work/out.txt" 2>&1; then
    echo "NOT REJECTED: $what"
    failed=1
  else
    echo "rejected $what: $(grep -E 'Error|SystemExit|usage' "$work/out.txt" | tail -1)"
  fi
}
expect_failure "no runs"
expect_failure "no Nerve run" "$cuda"
expect_failure "a Nerve path with no CUDA run" "$nerve"
expect_failure "a file with a position missing" "$cuda" nerve:cached:"$work/short.logits"
expect_failure "one Nerve logit off by one bit" "$cuda" nerve:cached:"$work/flipped.logits"
expect_failure "a NaN logit" "$cuda" nerve:cached:"$work/nan.logits"
expect_failure "a run that decoded another token" "$cuda" nerve:cached:"$work/other-tokens.logits"
if "$python" -I "$here/compare.py" "$model" "$positions" "$cuda" "$nerve" > "$work/out.txt" 2>&1; then
  echo "accepted the good pair: $(tail -1 "$work/out.txt")"
else
  echo "REJECTED the good pair"; cat "$work/out.txt"; failed=1
fi
exit $failed
