#!/bin/sh
# run.sh BASE NEW: experts.cpp on the CPU and CUDA, for each table format, with
# two intellects, three processes a side, taking turns, into results.txt.
# Each process holds the machine's quiet lock exclusively and the GPU lock,
# and announces itself in /tmp/intellect-quiet.wanted while it waits and runs,
# as .claude/skills/verify/SKILL.md asks.
BASE=$(realpath -e "${1:?usage: run.sh BASE_INTELLECT NEW_INTELLECT}") || exit 1
NEW=$(realpath -e "${2:?usage: run.sh BASE_INTELLECT NEW_INTELLECT}") || exit 1
cd "$(dirname "$0")" || exit 1
status=0
quiet() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 20
  done
  (
    trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock timeout 600 "$@"
  )
}
: > runs.txt
for round in 1 2 3; do
  for side in base fused; do
    intellect=$BASE; [ $side = fused ] && intellect=$NEW
    for device in cpu cuda; do
      for format in nvfp4 mxfp8 bf16 f32; do
        line=$(quiet "$intellect" experts.cpp --$device --format $format 2>&1 | tail -n 1)
        case $line in
          *" ms per call, median of 5 rounds of 20 ("*) ;;
          *) status=1 ;;
        esac
        echo "$device $format $side: $line" >> runs.txt
      done
    done
  done
done
{
  echo "# experts.cpp, median ms per call of each process (range of its 5 rounds of 20 calls), 3 processes a side,"
  echo "# taking turns under the quiet and GPU locks. base: $BASE. fused: $NEW."
  for device in cpu cuda; do
    for format in nvfp4 mxfp8 bf16 f32; do
      for side in base fused; do
        printf '%s %s %s:' $device $format $side
        grep "^$device $format $side: " runs.txt |
          sed 's/.*: \([0-9.]*\) ms per call, median of 5 rounds of 20 \(([0-9.]* to [0-9.]*)\)$/ \1 \2/' | tr -d '\n'
        echo
      done
    done
  done
} > results.txt
rm -f runs.txt
exit $status
