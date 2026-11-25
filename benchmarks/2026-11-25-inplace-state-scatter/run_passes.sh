#!/bin/sh
# run_passes.sh: two Release builds, main's and this change's, on each device,
# two passes, the second in reverse order, each row in its own process:
#  - decode: decode_step.cpp without and with the attention, at the program's
#    defaults: 5 warm-up calls, then 50 timed ones. On CUDA and Nerve, whose
#    default keeps the copy, the change's build also runs with --in-place 1;
#  - suite: ../suite/llm.cpp, whose smollm2-360m-decode workload is a whole
#    decode of SmolLM2-360M's shape at context 512, in tokens per second;
#  - stages: the GPU time of each kind of stage of the CUDA step with the
#    attention, copying and in place, into stages.txt.
# Each run announces itself in /tmp/intellect-quiet.wanted, holds
# /tmp/intellect-quiet.lock exclusively and then /tmp/intellect-gpu.lock, and
# waits up to 5 minutes for the one-minute load to fall below QUIET_LOAD (1.5),
# failing unmeasured (exit 75) if it has not; passes.log records the load.
#   INTELLECT_DAWN=path/to/libwebgpu_dawn.so ROWS="decode suite stages" ./run_passes.sh \
#       BEFORE/build/release/intellect AFTER/build/release/intellect [devices]
BEFORE=${1:?pass the Release intellect of the commit before the change}
AFTER=${2:?pass the Release intellect of the change}
DEVICES=${3:-cpu cuda nerve webgpu}
ROWS=${ROWS:-decode suite stages}
QUIET_LOAD=${QUIET_LOAD:-1.5}
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
for bin in "$BEFORE" "$AFTER"; do
  flock -s /tmp/intellect-quiet.lock "$bin" --cache-dir "$CACHE" decode_step.cpp \
    --device cpu --context 16 --calls 1 > /dev/null || exit 1
done
failed=0
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
run() {
  name="pass$1 $2 $3 $4"
  [ "$2" = before ] && bin=$BEFORE || bin=$AFTER
  shift 4
  claim
  (
    trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    flock -x /tmp/intellect-quiet.lock sh -c '
      waited=0
      while awk -v max="$1" "{ exit !(\$1 >= max) }" /proc/loadavg; do
        if [ $waited -ge 300 ]; then
          echo "$2: load $(cut -d" " -f1-3 /proc/loadavg) still at or above $1 after $waited s, not measured" >> passes.log
          exit 75
        fi
        sleep 10
        waited=$((waited + 10))
      done
      echo "$2: start load $(cut -d" " -f1-3 /proc/loadavg) after $waited s" >> passes.log
      shift 2
      exec flock -x /tmp/intellect-gpu.lock "$@"' sh "$QUIET_LOAD" "$name" \
      "$bin" --cache-dir "$CACHE" "$@" > row.txt 2> row.err
  )
  status=$?
  if [ $status -eq 0 ]; then
    echo "$name $(grep -E '^(device=|result )' row.txt | tr '\n' ' ')" >> results.txt
    grep '^stage ' row.txt | sed "s/^/$name /" >> stages.txt
  else
    failed=1
    echo "$name FAILED exit $status: $(tail -n 3 row.err | tr '\n' ' ')" >> results.txt
  fi
  rm -f row.txt row.err
  echo "$name: exit $status $(date -u +%FT%TZ)" >> passes.log
}
rows() {
  case " $ROWS " in *" decode "*)
    for attention in $3; do
      run "$1" "$2" "$4" attention=$attention decode_step.cpp --device "$4" --attention $attention
      case "$2 $4" in "after cuda" | "after nerve")
        run "$1" "$2" "$4" attention=$attention,in-place decode_step.cpp --device "$4" \
          --attention $attention --in-place 1 ;;
      esac
    done ;;
  esac
  case " $ROWS " in *" suite "*) run "$1" "$2" "$4" suite ../suite/llm.cpp --device "$4" ;; esac
}
for device in $DEVICES; do
  rows 1 before "0 1" "$device"
  rows 1 after "0 1" "$device"
done
for device in $DEVICES; do
  rows 2 after "1 0" "$device"
  rows 2 before "1 0" "$device"
done
case " $ROWS " in *" stages "*)
  run 1 before cuda stages decode_step.cpp --device cuda --attention 1 --stages 1
  run 1 after cuda stages,in-place decode_step.cpp --device cuda --attention 1 --stages 1 --in-place 1 ;;
esac
exit $failed
