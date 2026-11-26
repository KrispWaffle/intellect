#!/bin/bash
# Times Nerve at main, at this tree, and at this tree with each change of
# knobs.py, in two passes, each under the exclusive quiet lock and the GPU
# lock, and prints each row's median of the pass medians to summary.txt.
#   passes.sh <this tree's release build> <main's release build> <output dir>
# bench.cpp is benchmarks/2026-11-22-nerve-launches-and-step's: its chains on
# the Nerve paths and a libcuda graph, and its Adam step. waits.cpp times a
# download behind queued launches. A knob's build links knobs.py's copy of
# device.cpp, jit.cpp and program.cpp ahead of this tree's archive.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
head=$(realpath "$1") base=$(realpath "$2") out=$(realpath -m "$3")
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bench=$root/benchmarks/2026-11-22-nerve-launches-and-step/bench.cpp
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I$root/src"
libs() { echo "$1/libintellect_core.a -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread"; }
c++ $flags "$bench" $(libs "$base") -o "$work/bench-main" || exit 1
c++ $flags "$bench" $(libs "$head") -o "$work/bench-head" || exit 1
c++ $flags "$here/waits.cpp" $(libs "$head") -o "$work/waits-head" || exit 1
for knob in no-finished-stages program-queued download-no-drain; do
  python3 "$here/knobs.py" "$root" "$work/$knob" "$knob" || exit 1
  objects=""
  for f in device jit program; do
    command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/" + sys.argv[2] + ".cpp"): print(e["command"].split(" -o ")[0])
' "$head" "$f")
    [ -n "$command" ] || exit 1
    (cd "$head" && $command -o "$work/$knob-$f.o" -c "$work/$knob/$f.cpp") || exit 1
    objects="$objects $work/$knob-$f.o"
  done
  program=$bench target=bench
  [ "$knob" = download-no-drain ] && program=$here/waits.cpp target=waits
  c++ $flags "$program" $objects $(libs "$head") -o "$work/$target-$knob" || exit 1
done

wanted=/tmp/intellect-quiet.wanted
until (set -C; echo $$ > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 0.2
done
trap 'rm -f "$wanted"; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM

: > "$out/passes.txt"
for pass in 1 2; do
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    work=$1 pass=$2
    echo "start pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,driver_version,utilization.gpu --format=csv,noheader
    others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
    if [ -n "$others" ]; then echo "FAILED: the GPU runs $others"; exit 1; fi
    for build in main head no-finished-stages program-queued; do
      for c in "add 1" "add 64" "mean 64"; do
        echo "pass $pass $build chain $c"
        timeout 300 "$work/bench-$build" chain $c "nerve, waits" "nerve, queued" "libcuda graph, waits" || echo "FAILED: exit $?"
      done
      echo "pass $pass $build step"
      timeout 300 "$work/bench-$build" step || echo "FAILED: exit $?"
    done
    for build in head download-no-drain; do
      echo "pass $pass $build waits"
      timeout 300 "$work/waits-$build" || echo "FAILED: exit $?"
    done
    echo "end pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  ' passes "$work" $pass >> "$out/passes.txt" 2>&1 || echo "FAILED: pass $pass" >> "$out/passes.txt"
done

if grep -q FAILED "$out/passes.txt"; then echo "a run failed; see $out/passes.txt"; exit 1; fi
python3 - "$out/passes.txt" <<'PY' | tee "$out/summary.txt"
import re, statistics, sys
# Result lines each section must print: three chain paths; the step's three
# paths with their call and run() rows; waits.cpp's three timings.
want = {"chain": 3, "step": 9, "waits": 3}
counts, rows, section = {}, {}, None
for line in open(sys.argv[1]):
    m = re.match(r"pass (\d) (\S+) (chain .*|step|waits)$", line.strip())
    if m:
        section = m.groups()
        counts[section] = 0
        continue
    m = re.match(r"(.*?):? +median +([0-9.]+) us", line)
    if m and section:
        counts[section] += 1
        rows.setdefault((section[2], section[1], m.group(1).strip()), []).append(float(m.group(2)))
expected = 2 * (4 * 4 + 2)
short = [s for s, n in counts.items() if n != want[s[2].split()[0]]]
if len(counts) != expected or short:
    sys.exit(f"missing results: {len(counts)} of {expected} sections; short: {short}")
for (what, build, path), values in sorted(rows.items()):
    print(f"{what:14s} {build:18s} {path:58s} median of passes {statistics.median(values):8.2f} us  passes {' '.join(f'{v:.2f}' for v in values)}")
PY
