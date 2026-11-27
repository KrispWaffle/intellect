#!/bin/bash
# handback2.sh OUT: reruns, with the builds handback.sh left in OUT, the
# attentions that decide the split-keys rule (kernels.sh) and the suite's llm
# program stage by stage, with the branch's plans and with every attention
# stored (decode.sh). Two passes, each under locked.sh. Writes OUT/kernels-2/
# and OUT/decode/. Needs INTELLECT_DAWN exported; no model files, no builds.
set -e
OUT=$(realpath "$1") HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/kernels-2" "$OUT/decode"
NAMES="gpt2-256 clip-77 smollm2-360m-512 smollm2-360m-decode smollm2-1b7-decode decode-4096 queries-1-1024
  queries-1-2048 queries-3 queries-3-2048 queries-4 queries-4-512 queries-6-512 queries-8 queries-16"
for pass in 1 2; do
  "$HERE/locked.sh" "$HERE/kernels.sh" "$OUT/scalar/build/release/intellect" "$OUT/vec4/build/release/intellect" \
    "$OUT/kernels-2" $pass $NAMES
  "$HERE/locked.sh" "$HERE/decode.sh" "$OUT/scalar/build/release/intellect" "$OUT/decode" $pass
done
python3 "$HERE/compare.py" "$OUT/kernels-2"
head "$OUT"/decode/*.txt
