#!/bin/bash
# One stress sitting for #188: run a webgpu.pages script ROUNDS x COPIES
# times, each with a fresh profile, while GPU fuzzers and the examples load the
# machine. LOAD 0 adds no load; 1 also evicts Chromium's files from the page
# cache before each round and writes 2 GB with fsync in a loop; 2 adds the
# fuzzers and examples alone. Each round runs COPIES copies at once. The
# sitting stops after 13 minutes, or when a timer is waiting.
# Run it from a configured build/debug, under the quiet lock (shared) and the
# GPU lock, with CHROMIUM set:
#   flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
#       benchmarks/2026-11-24-pages-worker-load/sitting.sh NAME ROUNDS LOAD TEST COPIES
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
name=$1 rounds=$2 load=$3 test=$4 copies=$5
out=$PWD/build/pages-stress/$name
mkdir -p "$out"
loaders=()
stop() { for pid in "${loaders[@]}"; do kill -- -"$pid" 2>/dev/null; done; rm -f "$out/disk.bin"; }
trap stop EXIT
trap 'exit 1' INT TERM
if [ "$load" != 0 ]; then
    setsid bash -c 'while :; do ctest --preset debug --parallel 3 -R "^(codegen\.fuzz\.cuda|codegen\.fuzz\.nerve|webgpu\.loader)$" >/dev/null 2>&1; done' & loaders+=($!)
    setsid bash -c 'while :; do ctest --preset debug --parallel 2 -L "^examples$" >/dev/null 2>&1; done' & loaders+=($!)
    if [ "$load" = 1 ]; then
        setsid bash -c "while :; do dd if=/dev/zero of='$out/disk.bin' bs=1M count=2048 conv=fsync status=none; done" & loaders+=($!)
    fi
    sleep 20
fi
[ "$load" = 1 ] && python3 "$here/evict.py" /usr/lib/x86_64-linux-gnu >/dev/null
start=$SECONDS failed=0 ran=0
for i in $(seq 1 "$rounds"); do
    if find /tmp/intellect-quiet.wanted -mmin -45 2>/dev/null | grep -q .; then echo "stopped: a timer is waiting"; break; fi
    if [ $((SECONDS - start)) -gt 780 ]; then echo "stopped: 13 minutes"; break; fi
    [ "$load" = 1 ] && python3 "$here/evict.py" "$(dirname "$CHROMIUM")" >/dev/null
    t0=$(date +%s.%N)
    pids=()
    for c in $(seq 1 "$copies"); do
        timeout 300 python3 "$test" --examples examples/webgpu --runtime src/backends/webgpu/intellect-webgpu.js \
            --scratch "$out/scratch-$c" --chromium "$here/chromium-logged.sh" --require > "$out/last-$c.txt" 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"
    for c in $(seq 1 "$copies"); do
        ran=$((ran + 1))
        if ! grep -q "reported their errors" "$out/last-$c.txt"; then
            failed=$((failed + 1))
            mkdir -p "$out/fail-$i-$c"
            cp -r "$out/last-$c.txt" "$out/scratch-$c/chromium.log" "$out/scratch-$c/profile.netlog.json" "$out/fail-$i-$c/" 2>/dev/null
            cat "$out/last-$c.txt"
        fi
    done
    printf '%d %d %.1f %s\n' "$i" "$failed" "$(echo "$(date +%s.%N) - $t0" | bc)" "$(uptime | sed 's/.*average: //')" >> "$out/attempts.txt"
done
echo "$name: $ran attempts, $failed failed, $((SECONDS - start)) s"
