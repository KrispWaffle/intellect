"""Score batched CPU block rules against sweep runs.

A rule picks scalar, block4 or block8 from a case's backend and per-matrix
M, K and N. A blocked choice is slower in a run when it takes more than 1/0.95
of scalar's time. The report counts cases slower in any run and in every run,
since one disturbed run can invent a loss and requiring all runs can hide
one, and lists the cases a rule keeps scalar that a block runs 1.2x faster in
every run. Times are per-variant medians across runs.
"""
import csv
import statistics
import sys
from collections import defaultdict

runs = sys.argv[1:]
rows = defaultdict(list)
for path in runs:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["backend"], r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            rows[key].append({v: float(r[f"{v}_ms"]) for v in ("scalar", "block4", "block8")})

cases = {k: v for k, v in rows.items() if len(v) == len(runs)}
print(f"{len(cases)} cases present in all {len(runs)} runs")

# The 2D tables in src/compiler/schedule.cpp: width, min M, K, N, N multiple.
TABLES = {
    "c": [(8, 32, 256, 512, 8), (4, 8, 64, 8, 1)],
    "llvm": [(8, 8, 64, 8, 8), (4, 8, 8, 16, 1)],
}


def tables(backend, m, k, n):
    for width, mm, mk, mn, mult in TABLES[backend]:
        if m >= mm and k >= mk and n >= mn and n % mult == 0:
            return f"block{width}"
    return "scalar"


def tables_k32(backend, m, k, n):
    return tables(backend, m, k, n) if k >= 32 else "scalar"


RULES = {"2D tables per matrix": tables, "2D tables per matrix, K >= 32": tables_k32}


def evaluate(name, rule):
    slower_any, slower_every, faster, missed = [], 0, 0, []
    before = after = 0.0
    for key, samples in sorted(cases.items()):
        backend, _, b, m, k, n = key
        choice = rule(backend, m, k, n)
        base = statistics.median(s["scalar"] for s in samples)
        before += base
        after += statistics.median(s[choice] for s in samples)
        if choice == "scalar":
            best = max(("block4", "block8"), key=lambda v: statistics.median(s["scalar"] / s[v] for s in samples))
            if all(s["scalar"] / s[best] > 1.2 for s in samples):
                missed.append((key, best, [round(s["scalar"] / s[best], 2) for s in samples]))
            continue
        ratios = [s["scalar"] / s[choice] for s in samples]
        if any(r < 0.95 for r in ratios):
            slower_any.append((key, choice, [round(r, 2) for r in ratios]))
            slower_every += all(r < 0.95 for r in ratios)
        elif all(r > 1.05 for r in ratios):
            faster += 1
    print(f"\n{name}: total {before:.1f} ms -> {after:.1f} ms ({before / after:.2f}x)")
    print(f"  blocked cases faster by 5% in every run: {faster}")
    print(f"  blocked cases slower by 5% in any run: {len(slower_any)}, in every run: {slower_every}")
    for key, choice, ratios in slower_any:
        print(f"    {key} {choice} speedups {ratios}")
    print(f"  scalar cases a block runs 1.2x faster in every run: {len(missed)}")
    for key, best, ratios in missed:
        print(f"    {key} {best} speedups {ratios}")


for name, rule in RULES.items():
    evaluate(name, rule)
