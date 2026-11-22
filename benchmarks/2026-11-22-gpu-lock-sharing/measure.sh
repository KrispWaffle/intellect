#!/bin/sh
# measure.sh MODE OUT TREE_A TREE_B: runs the full suite of two build trees at
# once, from the root of the checkout they were built from. MODE whole wraps
# each run in the whole-run GPU lock; MODE per-test takes only the quiet lock,
# for trees built with per-test-lock.patch. STAGGER=N starts TREE_B N seconds
# after TREE_A. OUT must not exist; the script writes OUT/summary, OUT/A.log,
# OUT/B.log and OUT/samples (sample.py), and exits 1 if either run fails. It
# exits 75 without running if /tmp/intellect-quiet.wanted is less than 45
# minutes old. Run it with nothing else building, testing or on the GPU.
#   sh measure.sh whole out/whole build/a build/b
mode=${1:?whole or per-test}; out=${2:?out dir}; a=${3:?first tree}; b=${4:?second tree}
case $mode in
  whole) gpu="flock /tmp/intellect-gpu.lock" ;;
  per-test) gpu="" ;;
  *) echo "MODE is whole or per-test"; exit 2 ;;
esac
[ -e "$out" ] && { echo "$out exists; give each sitting a new directory"; exit 2; }
[ -n "$(find /tmp/intellect-quiet.wanted -mmin -45 2>/dev/null)" ] && { echo "the quiet request is fresh; not starting"; exit 75; }
mkdir -p "$out" || exit 1
python3 "$(dirname "$0")/sample.py" "$out/samples" "$a" "$b" &
sampler=$!
start=$(date +%s)
echo "$mode stagger ${STAGGER:-0} s, started $(date +%T), load $(cut -d' ' -f1-3 /proc/loadavg), commit $(git rev-parse --short HEAD) with $(git status --porcelain --untracked-files=all | wc -l) files changed or added" > "$out/summary"
for run in A B; do
  (
    if [ $run = A ]; then tree=$a; else tree=$b; sleep "${STAGGER:-0}"; fi
    t0=$(date +%s)
    timeout 7200 flock -s /tmp/intellect-quiet.lock $gpu \
      ctest --test-dir "$tree" --parallel 4 --output-on-failure > "$out/$run.log" 2>&1
    status=$?
    echo "$run ($tree) exit $status wall $(($(date +%s) - t0)) s, ended $(($(date +%s) - start)) s after the start" >> "$out/summary"
    exit $status
  ) &
  runs="$runs $!"
done
failed=0
for run in $runs; do wait $run || failed=1; done
touch "$out/samples.stop"
wait $sampler || failed=1
echo "both done in $(($(date +%s) - start)) s, load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out/summary"
cat "$out/summary"
exit $failed
