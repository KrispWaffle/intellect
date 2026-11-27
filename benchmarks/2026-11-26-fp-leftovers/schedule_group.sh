#!/bin/bash
# What the `schedule.` kernel groups cost and how many of their kernels differ
# from the Baseline groups'.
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
import pathlib, sys
sys.path.insert(0, "tools")
from run_tests import kernels
root = pathlib.Path("build/debug")
base, default = root / "test-artifacts/Debug", root / "schedule-test-artifacts/Debug"
if not base.exists():
    base, default = root / "test-artifacts", root / "schedule-test-artifacts"
rows = []
for group, ext in (("c", ".c"), ("llvm", ".ll"), ("asm-sysv", ".s"), ("asm-windows", ".s")):
    b = {n: (base / group / n).read_bytes() for n in kernels(base / group, ext)}
    d = {n: (default / group / n).read_bytes() for n in kernels(default / group, ext)}
    same = sum(1 for n in d if n in b and b[n] == d[n])
    rows.append((group, len(b), len(d), same, len(set(d) - set(b))))
lines = ["| group | Baseline kernels | Default kernels | Default kernels byte-identical to Baseline's | Default kernels with no Baseline file |",
         "|---|---:|---:|---:|---:|"]
lines += [f"| {g} | {nb} | {nd} | {s} | {o} |" for g, nb, nd, s, o in rows]
text = "\n".join(lines)
print(text)
(pathlib.Path(sys.argv[1]) / "kernels.md").write_text(text + "\n")
EOF
