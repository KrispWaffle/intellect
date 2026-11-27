#!/bin/bash
# Runs logits.cpp on CUDA and Nerve, both paths, and on the CPU's cached path,
# then compare.py over every file, under the exclusive quiet lock and the GPU
# lock so the decode times are taken on a quiet machine. Two passes; the
# second pass's files are compared, and both passes' times are kept.
#   run.sh <release build dir> <model dir> <output dir>
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(realpath "$1") model=$(realpath "$2") out=$(realpath -m "$3")
python=${TORCH_PYTHON:-/home/user1/.cache/intellect-test-prereqs/torch-venv/bin/python}
mkdir -p "$out"
prompt_tokens=21 decoded_tokens=40
positions=$((prompt_tokens + decoded_tokens))

wanted=/tmp/intellect-quiet.wanted
until (set -C; echo $$ > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 0.2
done
trap 'rm -f "$wanted"' EXIT
trap 'exit 1' INT TERM

: > "$out/runs.txt"
for pass in 1 2; do
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    build=$1 model=$2 out=$3 here=$4 pass=$5
    echo "start pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
    if [ -n "$others" ]; then echo "FAILED: the GPU runs $others"; exit 1; fi
    for device in cuda nerve; do
      for path in cached kernel; do
        flag=; [ $path = kernel ] && flag=--kernel
        timeout 900 "$build/intellect" "$here/logits.cpp" "$model" "$out/$device-$path.logits" --$device $flag || echo "FAILED: $device $path exit $?"
      done
    done
    echo "end pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  ' run "$build" "$model" "$out" "$here" $pass >> "$out/runs.txt" 2>&1 || echo "FAILED: pass $pass" >> "$out/runs.txt"
done
rm -f "$wanted"
flock -s /tmp/intellect-quiet.lock timeout 1800 "$build/intellect" "$here/logits.cpp" "$model" "$out/cpu-cached.logits" --cpu >> "$out/runs.txt" 2>&1 ||
  echo "FAILED: cpu cached" >> "$out/runs.txt"
if grep -q FAILED "$out/runs.txt"; then echo "a run failed; see $out/runs.txt"; exit 1; fi
"$python" -I "$here/compare.py" "$model" $positions cpu:cached:"$out/cpu-cached.logits" \
  cuda:cached:"$out/cuda-cached.logits" cuda:kernel:"$out/cuda-kernel.logits" \
  nerve:cached:"$out/nerve-cached.logits" nerve:kernel:"$out/nerve-kernel.logits" | tee "$out/compare.txt"
