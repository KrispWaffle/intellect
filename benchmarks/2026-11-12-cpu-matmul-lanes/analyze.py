"""Score recipes against the CPU block kernels across sweep passes.

A row counts where other processes kept at most 0.5 CPUs busy while it was
timed (other_cpus); a shape needs two such rows, or it is unmeasured. A
shape's time for a variant is the median of its counted rows.

For each rule, which maps a shape the block tables select to a recipe, the
report gives the ratio recipe / block kernel over those shapes: its median and
range, the shapes where the recipe is more than 5% slower in the medians, and
those where it is slower in every counted pass.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

QUIET = 0.5
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["other_cpus"]) > QUIET:
                continue
            key = (r["backend"], r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            rows[key].append({k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")})

total = len(rows)
cases = {k: v for k, v in rows.items() if len(v) >= 2}
print(f"{len(cases)} shapes with two or more quiet rows; {total - len(cases)} unmeasured")

# The tables in src/compiler/schedule.cpp before this change: width, minimum
# M, K and N, N multiple; batched and broadcast matmuls need K >= 32.
TABLES = {
    "c": [(8, 32, 256, 512, 8), (4, 8, 64, 8, 1)],
    "llvm": [(8, 8, 64, 8, 8), (4, 8, 8, 16, 1)],
}


def table(key):
    backend, family, b, m, k, n = key
    if family != "2d" and k < 32:
        return 0
    for width, mm, mk, mn, mult in TABLES[backend]:
        if m >= mm and k >= mk and n >= mn and n % mult == 0:
            return width
    return 0


def med(key, variant):
    return statistics.median(s[variant] for s in cases[key])


def same_width(key):
    return f"flat{table(key)}"


def c8_llvm_same(key):
    return "flat8" if key[0] == "c" else same_width(key)


def widest(key):
    n = key[5]
    return "flat32" if n % 32 == 0 else "flat16" if n % 16 == 0 else "flat8"


def widest_in_row(key):
    n = key[5]
    return "flat32" if n % 32 == 0 else "flat16" if n % 16 == 0 else "flat8" if n % 8 == 0 else "flat4"


RULES = {
    "widest of 32, 16 and 8 flat lanes dividing N, else 4": widest_in_row,
    "flat lanes of the table's width": same_width,
    "C: 8 flat lanes; LLVM: the table's width": c8_llvm_same,
    "widest of 32, 16 and 8 flat lanes dividing N": widest,
    "4x8 tile where it divides, else the table's width":
        lambda key: "t4x8" if not math.isnan(med(key, "t4x8")) else same_width(key),
}

for name, rule in RULES.items():
    print(f"\n{name}")
    for backend in ("c", "llvm"):
        ratios, slower, always = [], [], []
        before = after = 0.0
        for key in sorted(cases):
            width = table(key)
            if key[0] != backend or not width:
                continue
            block, recipe = f"block{width}", rule(key)
            ratio = med(key, recipe) / med(key, block)
            ratios.append(ratio)
            before += med(key, block)
            after += med(key, recipe)
            per_pass = [s[recipe] / s[block] for s in cases[key]]
            label = f"{key[1]} b{key[2]} {key[3]}x{key[4]}x{key[5]} ({block} -> {recipe}) {ratio:.2f}"
            if ratio > 1.05:
                slower.append(label)
            if all(r > 1.05 for r in per_pass):
                always.append(label)
        q = statistics.quantiles(ratios, n=10)
        print(f"  {backend}: {len(ratios)} shapes, ratio median {statistics.median(ratios):.3f}, "
              f"min {min(ratios):.3f}, 90% {q[-1]:.3f}, max {max(ratios):.3f}; "
              f"summed time {before:.1f} -> {after:.1f} ms")
        print(f"    more than 5% slower in the medians: {len(slower)}; in every counted pass: {len(always)}")
        for label in slower:
            print(f"      {label}{' *' if label in always else ''}")
