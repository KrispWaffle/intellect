#!/bin/bash
# Times the launch benchmark's cases at this tree and at a base commit's Nerve
# launches, three passes of each under the exclusive quiet lock and the GPU
# lock, and prints each row's median of the pass medians to summary.txt.
#   passes.sh <release build dir> <base commit> <output dir>
# "head" links bench.cpp against the build's libintellect_core.a. "base" links
# the base commit's src/backends/nerve/jit.cpp ahead of the same archive, which
# is the base's Nerve as long as only jit.cpp and the headers it reads differ.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=$(realpath "$1") base=$2 out=$(realpath -m "$3")
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bench=$root/benchmarks/2026-11-22-nerve-launches-and-step/bench.cpp
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I$root/src"
libs="$build/libintellect_core.a -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread"
git -C "$root" show "$base:src/backends/nerve/jit.cpp" > "$work/jit-base.cpp" || exit 1
command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/jit.cpp"): print(e["command"].split(" -o ")[0])
' "$build")
(cd "$build" && $command -o "$work/jit-base.o" -c "$work/jit-base.cpp") || exit 1
c++ $flags "$bench" $libs -o "$work/bench-head" || exit 1
c++ $flags "$bench" "$work/jit-base.o" $libs -o "$work/bench-base" || exit 1

wanted=/tmp/intellect-quiet.wanted
until (set -C; : > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 1
done
trap 'rm -f "$wanted"; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM

: > "$out/passes.txt"
for pass in 1 2 3; do
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    work=$1 pass=$2
    echo "start pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
    for build in base head; do
      for c in "chain add 1" "chain add 64" "chain mean 64" "step"; do
        echo "pass $pass $build $c"
        timeout 300 "$work/bench-$build" $c || echo "FAILED: exit $?"
      done
    done
    echo "end pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  ' passes "$work" $pass >> "$out/passes.txt" 2>&1
done

if grep -q FAILED "$out/passes.txt"; then echo "a run failed; see $out/passes.txt"; exit 1; fi
python3 - "$out/passes.txt" <<'EOF' | tee "$out/summary.txt"
import re, statistics, sys
want = {"chain": 8, "step": 9}
counts, rows, section = {}, {}, None
for line in open(sys.argv[1]):
    m = re.match(r"pass (\d) (base|head) (.*)", line.strip())
    if m:
        section = m.groups()
        counts[section] = 0
        continue
    m = re.match(r"(.*?)\s+median\s+([0-9.]+) us", line)
    if m and section:
        counts[section] += 1
        rows.setdefault(section[1:] + (m.group(1).strip(),), []).append(float(m.group(2)))
short = [s for s, n in counts.items() if n != want[s[2].split()[0]]]
if len(counts) != 24 or short:
    sys.exit(f"missing results: {len(counts)} of 24 sections; short: {short}")
for (build, what, path), values in sorted(rows.items(), key=lambda r: (r[0][1], r[0][2], r[0][0])):
    print(f"{what:14s} {path:38s} {build:4s} median of passes {statistics.median(values):8.2f} us  passes {' '.join(f'{v:.2f}' for v in values)}")
EOF
