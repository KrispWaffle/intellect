#!/bin/sh
# row_sums.sh BASE NEW: row_sums.cpp on CUDA at five shapes with two
# intellects, three processes a side, taking turns, into row_sums.txt. Run it
# holding the machine's quiet lock exclusively and the GPU lock.
BASE=$(realpath -e "${1:?usage: row_sums.sh BASE_INTELLECT NEW_INTELLECT}") || exit 1
NEW=$(realpath -e "${2:?usage: row_sums.sh BASE_INTELLECT NEW_INTELLECT}") || exit 1
cd "$(dirname "$0")" || exit 1
{
  echo "# row_sums.cpp: microseconds per call, 3 processes a side, taking turns. base: $BASE. fused: $NEW."
  for shape in "4096 32" "65536 32" "8192 16" "16384 64" "4096 256"; do
    # Compiles, and fills the driver's cache, before a timed process starts.
    "$BASE" row_sums.cpp $shape > /dev/null || exit 1
    "$NEW" row_sums.cpp $shape > /dev/null || exit 1
    for round in 1 2 3; do
      line=$("$BASE" row_sums.cpp $shape) || exit 1
      echo "base  $line"
      line=$("$NEW" row_sums.cpp $shape) || exit 1
      echo "fused $line"
    done
  done
} > row_sums.txt
grep -c "checked" row_sums.txt | grep -qx 30
