#!/bin/sh
BEFORE=$(realpath "${1:?usage: sd.sh BEFORE_INTELLECT AFTER_INTELLECT MODEL_DIR}")
AFTER=$(realpath "${2:?usage: sd.sh BEFORE_INTELLECT AFTER_INTELLECT MODEL_DIR}")
MODEL=$(realpath "${3:?usage: sd.sh BEFORE_INTELLECT AFTER_INTELLECT MODEL_DIR}")
cd "$(dirname "$0")"
failed=0
EXAMPLE=../../examples/webgpu/stable_diffusion.cpp
OUT=results-sd.txt
IMAGES=$(mktemp -d)
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
for run in 1 2; do
  for side in before after; do
    bin=$BEFORE; [ $side = after ] && bin=$AFTER
    for weights in f16 f32; do
      flag=""; [ $weights = f32 ] && flag=--f32
      echo "== $side $weights run $run" >> "$OUT"
      timeout 900 flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock "$bin" "$EXAMPLE" "$MODEL" \
        "a lighthouse on a cliff at sunset" --steps 20 --webgpu $flag -o "$IMAGES/$side-$weights-$run.png" \
        > "$IMAGES/log" 2>&1
      status=$?
      grep -v Warning "$IMAGES/log" >> "$OUT"
      [ $status = 0 ] && [ -s "$IMAGES/$side-$weights-$run.png" ] || { echo "$side $weights run $run failed: $status" >> "$OUT"; failed=1; }
    done
  done
done
md5sum "$IMAGES"/*.png | sed "s|$IMAGES/||" >> "$OUT"
rm -r "$IMAGES"
uptime >> "$OUT"
awk '/ failed: /{failed[$1" "$2" "$4] = 1} /^== /{name=$2" "$3" "$5; n=0} /^step /{if ($2 !~ /^1\//) t[name, ++n] = $(NF-1); c[name] = n}
     /^decoded/{d[name] = $3} END{for (k in c) {if (k in failed) continue; m = c[k]; split("", v); for (i = 1; i <= m; i++) v[i] = t[k, i];
     asort(v); printf "%s: median step %.3f s, decode %s s\n", k, v[int((m + 1) / 2)], d[k]}}' "$OUT" | sort
exit $failed
