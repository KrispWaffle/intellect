"""Score rules for when a C or LLVM matmul takes lanes, on the recorded sweep.

    python cpu_matmul_rule.py ../2026-11-12-cpu-matmul-lanes/pass[1-4].csv
    python cpu_matmul_rule.py ../2026-11-12-cpu-matmul-lanes/threads16-pass[12].csv
    QUIET=1.5 python cpu_matmul_rule.py ../2026-11-14-cpu-matmul-lanes/pass[1-3].csv

Rows and medians are read as that directory's analyze.py reads them: a row
counts where other processes kept at most 0.5 CPUs busy (QUIET in the
environment changes that, for a machine that idles busier), a shape needs two
such rows, and its time for a variant is the median of its counted rows. Only
ratios within a row are used.

A matmul that takes lanes takes the widest of 32, 16 and 8 that divides N,
else 4 (flatN in the sweep). A rule says which matmuls take them; the others
keep the scalar stage. For each rule the report gives, per backend, the shapes
where it picks the slower of the two and the largest such loss, and against
the tables the shapes it decides differently and the most its choice is
slower than theirs.
"""
import csv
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
print(f"{len(cases)} shapes with two or more quiet rows; {len(rows) - len(cases)} unmeasured")


def lanes(key):
    n = key[5]
    return 32 if n % 32 == 0 else 16 if n % 16 == 0 else 8 if n % 8 == 0 else 4


def times(key):
    """(scalar, lanes) medians, and the same per counted row."""
    variant = f"flat{lanes(key)}"
    return (statistics.median(s["scalar"] for s in cases[key]),
            statistics.median(s[variant] for s in cases[key]),
            [(s["scalar"], s[variant]) for s in cases[key]])


# The tables of src/compiler/schedule.cpp at 02ca0f5: C blocks from M >= 8,
# K >= 64, N >= 8; LLVM from M >= 8, K >= 64, N >= 8 with 8 dividing N, or
# M >= 8, K >= 8, N >= 16. Family "2d" is rank 2; every other family has a
# batch axis, where both need K >= 32.
def tables(key):
    backend, family, _, m, k, n = key
    if family != "2d" and k < 32:
        return False
    if backend == "c":
        return m >= 8 and k >= 64 and n >= 8
    return m >= 8 and ((k >= 64 and n >= 8 and n % 8 == 0) or (k >= 8 and n >= 16))


# Card #89's suggestion: the LLVM row of minimum K 8 starts at 32.
def tables_89(key):
    backend, family, _, m, k, n = key
    if backend == "c":
        return tables(key)
    return m >= 8 and ((k >= 64 and n >= 8 and n % 8 == 0) or (k >= 32 and n >= 16))


RULES = {
    "the tables": tables,
    "the tables with #89's K >= 32 on the LLVM row": tables_89,
    "always lanes": lambda key: True,
    "lanes along a row (8 divides N), or 4 lanes where K >= 32": lambda key: lanes(key) >= 8 or key[4] >= 32,
    "lanes along a row (8 divides N), or 4 lanes where K >= 16": lambda key: lanes(key) >= 8 or key[4] >= 16,
    "lanes along a row only (8 divides N)": lambda key: lanes(key) >= 8,
    "lanes where K >= 32": lambda key: key[4] >= 32,
}


def name(key):
    return f"{key[1]} b{key[2]} {key[3]}x{key[4]}x{key[5]}"


def pick(rule, key):
    scalar, laned, _ = times(key)
    return laned if rule(key) else scalar


for label, rule in RULES.items():
    print(f"\n{label}")
    for backend in ("c", "llvm"):
        keys = [k for k in sorted(cases) if k[0] == backend]
        laned = sum(rule(k) for k in keys)
        slower = []
        for k in keys:
            scalar, lane, _ = times(k)
            loss = pick(rule, k) / min(scalar, lane)
            if loss > 1.0:
                slower.append((loss, k))
        worst = max(slower, default=(1.0, None))
        over5 = [s for s in slower if s[0] > 1.05]
        against = max((pick(rule, k) / pick(tables, k), k) for k in keys)
        differs = sum(rule(k) != tables(k) for k in keys)
        print(f"  {backend}: {len(keys)} shapes, {laned} take lanes; picks the slower on {len(slower)} "
              f"({len(over5)} by more than 5%), largest loss {worst[0]:.2f}"
              + (f" at {name(worst[1])}" if worst[1] else ""))
        print(f"    against the tables: {differs} shapes differ, worst {against[0]:.2f} at {name(against[1])}")

chosen = RULES["lanes along a row (8 divides N), or 4 lanes where K >= 32"]
print("\nEvery shape the chosen rule decides differently from the tables (ms; * marks the faster):")
print("backend family batch MxKxN lanes | tables -> rule | scalar | lanes | rule/tables | rows where the rule is slower")
for key in sorted(cases):
    if chosen(key) == tables(key):
        continue
    scalar, lane, per_row = times(key)
    was, now = ("lanes", "scalar") if tables(key) else ("scalar", "lanes")
    worse = sum((l > s) if chosen(key) else (s > l) for s, l in per_row)
    ratio = pick(chosen, key) / pick(tables, key)
    print(f"{key[0]:4s} {key[1]:9s} {key[2]:2d} {key[3]}x{key[4]}x{key[5]} {lanes(key)} | {was} -> {now} | "
          f"{scalar:.5f}{'*' if scalar < lane else ''} | {lane:.5f}{'*' if lane < scalar else ''} | "
          f"{ratio:.2f} | {worse} of {len(per_row)}")
