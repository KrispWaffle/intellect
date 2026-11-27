#!/bin/bash
# Times one launch and the Adam step of bench.cpp at each given commit's Nerve
# sources, in two passes under the exclusive quiet lock and the GPU lock. A
# commit's build compiles its src/backends/nerve, with its own headers ahead of
# this tree's, and links those objects ahead of this tree's archive, which is
# that commit's Nerve as long as only src/backends/nerve differs.
#   commits.sh <this tree's release build> <output dir> <commit>...
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
head=$(realpath "$1") out=$(realpath -m "$2")
shift 2
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bench=$root/benchmarks/2026-11-22-nerve-launches-and-step/bench.cpp
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I$root/src"
for commit in "$@"; do
  shadow=$work/$commit/backends/nerve
  mkdir -p "$shadow"
  for f in $(git -C "$root" ls-tree --name-only "$commit" src/backends/nerve/); do
    git -C "$root" show "$commit:$f" > "$shadow/$(basename "$f")" || exit 1
  done
  objects=""
  for f in device jit program cubin; do
    command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/" + sys.argv[2] + ".cpp"): print(e["command"].split(" -o ")[0])
' "$head" "$f")
    [ -n "$command" ] || exit 1
    (cd "$head" && $command -iquote "$work/$commit" -o "$work/$commit-$f.o" -c "$shadow/$f.cpp") || exit 1
    objects="$objects $work/$commit-$f.o"
  done
  c++ $flags -iquote "$work/$commit" "$bench" $objects "$head/libintellect_core.a" -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread \
    -o "$work/bench-$commit" || exit 1
done

wanted=/tmp/intellect-quiet.wanted
until (set -C; echo $$ > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 0.2
done
trap 'rm -f "$wanted"; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM

: > "$out/commits.txt"
for pass in 1 2; do
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    work=$1 pass=$2
    shift 2
    echo "start pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,driver_version,utilization.gpu --format=csv,noheader
    others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
    if [ -n "$others" ]; then echo "FAILED: the GPU runs $others"; exit 1; fi
    for commit in "$@"; do
      echo "pass $pass $commit chain add 1"
      timeout 300 "$work/bench-$commit" chain add 1 "nerve, waits" "nerve, queued" "libcuda graph, waits" || echo "FAILED: exit $?"
      echo "pass $pass $commit step"
      timeout 300 "$work/bench-$commit" step || echo "FAILED: exit $?"
    done
    echo "end pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  ' commits "$work" $pass "$@" >> "$out/commits.txt" 2>&1 || echo "FAILED: pass $pass" >> "$out/commits.txt"
done

if grep -q FAILED "$out/commits.txt"; then echo "a run failed; see $out/commits.txt"; exit 1; fi
python3 - "$out/commits.txt" $# <<'PY' | tee "$out/commits-summary.txt"
import re, statistics, sys
want = {"chain": 3, "step": 9}
counts, rows, section = {}, {}, None
for line in open(sys.argv[1]):
    m = re.match(r"pass (\d) (\S+) (chain .*|step)$", line.strip())
    if m:
        section = m.groups()
        counts[section] = 0
        continue
    m = re.match(r"(.*?) +median +([0-9.]+) us", line)
    if m and section:
        counts[section] += 1
        rows.setdefault((section[2], m.group(1).strip(), section[1]), []).append(float(m.group(2)))
expected = 2 * 2 * int(sys.argv[2])
short = [s for s, n in counts.items() if n != want[s[2].split()[0]]]
if len(counts) != expected or short:
    sys.exit(f"missing results: {len(counts)} of {expected} sections; short: {short}")
for (what, path, commit), values in rows.items():
    print(f"{what:12s} {path:42s} {commit:10s} median of passes {statistics.median(values):8.2f} us  passes {' '.join(f'{v:.2f}' for v in values)}")
PY
