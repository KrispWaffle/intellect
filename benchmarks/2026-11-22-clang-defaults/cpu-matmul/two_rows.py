"""Score Default's two rows on a C matmul's lanes (#95) on this sweep.

    python3 two_rows.py pass1.csv pass2.csv pass3.csv

Rows count as in ../../2026-11-13-default-recipe/cpu_matmul_rule.py: other
processes kept at most QUIET (0.5) CPUs busy, a shape needs two counted rows,
and a variant's time is the median of its counted rows. L is the widest of 32,
16 and 8 that divides N. Default takes col2, flatL then 2 lanes along the
rows, on C where L is 8 or more and below N and 2 divides M. Per backend the
report gives col2 / flatL on those shapes, the table of
../../2026-11-14-cpu-matmul-lanes/README.md, and on the shapes where L equals
N, which the rule leaves out, col2 and narrow2 against flatL.
"""
import csv
import math
import os
import statistics
import sys
from collections import defaultdict

QUIET = float(os.environ.get("QUIET", "0.5"))
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["other_cpus"]) > QUIET:
                continue
            key = (r["backend"], r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            rows[key].append({k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")})
cases = {k: v for k, v in rows.items() if len(v) >= 2}
print(f"{len(cases)} shapes with two or more counted rows; {len(rows) - len(cases)} unmeasured")


def lanes(n):
    return 32 if n % 32 == 0 else 16 if n % 16 == 0 else 8 if n % 8 == 0 else 4


def time(key, variant):
    values = [r[variant] for r in cases[key] if not math.isnan(r.get(variant, math.nan))]
    return statistics.median(values) if len(values) >= 2 else math.nan


def name(key):
    return f"{key[1]} b{key[2]} {key[3]}x{key[4]}x{key[5]}"


def report(label, keys, variant):
    ratios = [(time(k, variant) / time(k, f"flat{lanes(k[5])}"), k) for k in keys]
    ratios = sorted((r, k) for r, k in ratios if not math.isnan(r))
    if not ratios:
        print(f"  {label}: no shapes")
        return
    slower = sum(r > 1.03 for r, _ in ratios)
    print(f"  {label}: {len(ratios)} shapes, {ratios[0][0]:.2f} at {name(ratios[0][1])} to "
          f"{ratios[-1][0]:.2f} at {name(ratios[-1][1])}, median {statistics.median(r for r, _ in ratios):.2f}, "
          f"geometric mean {statistics.geometric_mean(r for r, _ in ratios):.3f}, more than 3% slower {slower}")


for backend in ("c", "llvm"):
    even = [k for k in sorted(cases) if k[0] == backend and k[3] % 2 == 0 and lanes(k[5]) >= 8]
    below = [k for k in even if lanes(k[5]) < k[5]]
    whole = [k for k in even if lanes(k[5]) == k[5]]
    print(f"\n{backend}")
    report("L below N, col2 / flatL (Default's two rows)", below, "col2")
    report("L equals N, col2 / flatL", whole, "col2")
    report("L equals N, narrow2 / flatL", whole, "narrow2")

print("\nEvery shape where L is 8 or more and 2 divides M (ms; ratio to flatL):")
for key in sorted(cases):
    if key[3] % 2 or lanes(key[5]) < 8:
        continue
    flat = time(key, f"flat{lanes(key[5])}")
    cells = " | ".join(f"{v} {time(key, v):.5f} ({time(key, v) / flat:.2f})"
                       for v in (f"flat{lanes(key[5])}", "col2", "narrow2") if not math.isnan(time(key, v)))
    print(f"{key[0]:4s} {name(key)} {'L=N' if lanes(key[5]) == key[5] else 'L<N'} | {cells}")
