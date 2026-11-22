#!/bin/bash
# Builds bench.cpp against a Release build of intellect_core, then runs three
# passes of every case, each under the exclusive quiet lock and the GPU lock.
# Writes the raw output and one CSV row per result.
#   run_passes.sh <release build dir> <tinygrad python> <output dir>
# The tinygrad Python needs tinygrad 0.14.0 and numpy. Its NV rows run where
# tinygrad's NV backend opens the GPU; elsewhere they record its SKIP line.
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=$(realpath "$1") python=$2 out=$(realpath -m "$3")
mkdir -p "$out"
bench=$out/bench
c++ -O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I"$root/src" \
  "$here/bench.cpp" "$build/libintellect_core.a" -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread -o "$bench" || exit 1
for c in "add 1" "add 64" "mean 64"; do "$bench" dump $c "$out/dump-${c// /}" || exit 1; done

wanted=/tmp/intellect-quiet.wanted
until (set -C; : > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 0.2
done
trap 'rm -f "$wanted"' EXIT
trap 'exit 1' INT TERM

: > "$out/passes.txt"
for pass in 1 2 3; do
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    bench=$1 python=$2 out=$3 here=$4 pass=$5
    echo "start pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
    for c in "chain add 1" "chain add 64" "chain mean 64" "step"; do
      echo "pass $pass $c"
      timeout 300 "$bench" $c || echo "FAILED: exit $?"
    done
    for c in add1 add64 mean64; do
      for device in CUDA NV; do
        echo "pass $pass tinygrad $device $c"
        timeout 300 "$python" -I "$here/tinygrad_chain.py" "$out/dump-$c" $device > "$out/tinygrad.log" 2>&1 ||
          echo "FAILED: exit $?"
        tail -n 12 "$out/tinygrad.log"
      done
    done
    echo "end pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  ' run_passes "$bench" "$python" "$out" "$here" $pass >> "$out/passes.txt" 2>&1 || echo "FAILED: pass $pass" >> "$out/passes.txt"
done

awk 'BEGIN { print "pass,case,path,median_us,min_us,max_us" }
  /^pass / { pass = $2; what = $3; for (i = 4; i <= NF; i++) what = what " " $i; next }
  / median / {
    path = $0; sub(/ +median.*/, "", path)
    match($0, /median +[0-9.]+/); median = substr($0, RSTART + 7, RLENGTH - 7); gsub(/ /, "", median)
    match($0, /min [0-9.]+/); low = substr($0, RSTART + 4, RLENGTH - 4)
    match($0, /max [0-9.]+/); high = substr($0, RSTART + 4, RLENGTH - 4)
    printf "%s,\"%s\",\"%s\",%s,%s,%s\n", pass, what, path, median, low, high
  }' "$out/passes.txt" > "$out/passes.csv"
awk 'BEGIN {
    split("chain add 1|chain add 64|chain mean 64|step|tinygrad CUDA add1|tinygrad CUDA add64|tinygrad CUDA mean64|" \
          "tinygrad NV add1|tinygrad NV add64|tinygrad NV mean64", cases, "|")
    for (p = 1; p <= 3; p++) for (c in cases) {
      name = "pass " p " " cases[c]
      want[name] = cases[c] ~ /^chain/ ? 8 : cases[c] == "step" ? 9 : cases[c] ~ /CUDA/ ? 2 : 4
    }
  }
  /^pass / { what = $0; seen[what] = 1; next }
  / median / { got[what]++ }
  /^SKIP: tinygrad NV / && what ~ / tinygrad NV / { skipped[what] = 1 }
  END {
    for (name in want)
      if (!seen[name]) { print "missing: " name; bad = 1 }
      else if (got[name] != want[name] && !(skipped[name] && !got[name])) {
        print "missing results: " name " gave " got[name] + 0 " of " want[name]; bad = 1
      }
    exit bad
  }' "$out/passes.txt" || exit 1
if grep -q FAILED "$out/passes.txt"; then echo "a run failed; see $out/passes.txt"; exit 1; fi
echo "wrote $out/passes.txt and $out/passes.csv"
