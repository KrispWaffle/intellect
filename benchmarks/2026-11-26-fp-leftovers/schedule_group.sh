#!/bin/bash
# What the `schedule.` kernel groups cost and how many of their kernels differ
# from the Baseline groups'. Runs the Baseline groups (unit, c, llvm,
# asm-sysv, asm-windows) and the same groups under Default (schedule.*) in one
# ctest run of the debug preset, then compares the generated kernel files.
# Usage: schedule_group.sh OUT_DIR   (repository root; holds the shared quiet lock)
set -u
out=$1; mkdir -p "$out"
flock -s /tmp/intellect-quiet.lock ctest --preset debug --parallel 4 \
  -R '^(schedule\.)?(unit|c|llvm|asm-sysv|asm-windows)$' > "$out/ctest.log" 2>&1
status=$?
echo "ctest exit $status"
grep -E "Test +#|tests passed|Total Test time" "$out/ctest.log"
[ $status -eq 0 ] || exit $status
python3 - "$out" <<'EOF'
import hashlib, pathlib, sys
root = pathlib.Path("build/debug")
base, default = root / "test-artifacts/Debug", root / "schedule-test-artifacts/Debug"
if not base.exists():
    base, default = root / "test-artifacts", root / "schedule-test-artifacts"
rows = []
for group, ext in (("c", ".c"), ("llvm", ".ll"), ("asm-sysv", ".s"), ("asm-windows", ".s")):
    # driver.c is the group's test driver, not a kernel.
    b = {p.name: p.read_bytes() for p in (base / group).glob("*" + ext) if p.name != "driver.c"}
    d = {p.name: p.read_bytes() for p in (default / group).glob("*" + ext) if p.name != "driver.c"}
    same = sum(1 for n in d if n in b and b[n] == d[n])
    rows.append((group, len(b), len(d), same, len(set(d) - set(b))))
lines = ["| group | Baseline kernels | Default kernels | Default kernels byte-identical to Baseline's | Default kernels with no Baseline file |",
         "|---|---:|---:|---:|---:|"]
lines += [f"| {g} | {nb} | {nd} | {s} | {o} |" for g, nb, nd, s, o in rows]
text = "\n".join(lines)
print(text)
(pathlib.Path(sys.argv[1]) / "kernels.md").write_text(text + "\n")
EOF
