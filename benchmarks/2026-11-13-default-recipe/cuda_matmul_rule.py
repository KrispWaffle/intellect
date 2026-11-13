"""Score rules for which CUDA matmuls take a tile, on the recorded sweeps.

    python cuda_matmul_rule.py ../2026-11-13-cuda-ragged-tiles/ragged-pass[12].csv
    python cuda_matmul_rule.py ../2026-11-12-cuda-shared-tiles/shared-pass[12].csv

A shape's time for a variant is the mean of its passes, as those directories'
analysis scripts take it. The variants are the scalar stage and shared_tile
with 1 lane (the 16x16 tile, shared16) and with 4 (the 64x64 register tile,
shared64). The shared-tiles sweep timed a recipe only where its tile divides
M and N; a rule that picks an untimed variant on a shape is not scored there,
and the report counts those shapes.

A rule maps a shape to one of the three. For each rule the report gives the
shapes where its pick is not the fastest timed variant and the largest such
loss, and against the rule of src/compiler/schedule.cpp at 02ca0f5 the shapes
it decides differently and the most its pick is slower than that rule's.
Operands are stored: no sweep here times a tile against a copy of a view.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

VARIANTS = ("scalar", "shared16", "shared64")
rows = defaultdict(dict)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            # Family "...2d" multiplies rank 2 operands; every other has a batch axis.
            key = (r["family"].endswith("2d"), int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            rows[key][path] = {v: float(r[v + "_ms"]) for v in VARIANTS}
cases = {k: {v: statistics.mean(p[v] for p in passes.values()) for v in VARIANTS}
         for k, passes in rows.items() if len(passes) == len(sys.argv) - 1}
print(f"{len(cases)} shapes in all {len(sys.argv) - 1} passes")


def blocks(key):
    _, b, m, _, n = key
    return b * ((m + 63) // 64) * ((n + 63) // 64)


def products(key):
    _, b, m, k, n = key
    return b * m * n * k


def tile(key, min_blocks=32):
    return "shared64" if blocks(key) >= min_blocks else "shared16"


# 02ca0f5: a 2D matmul tiles from K >= 128 and M N K >= 2^27, a batched one
# from batches M N K >= 2^24, both with M, N >= 16; a tiled matmul takes the
# 64x64 tile from 32 of its blocks.
def current(key):
    flat, _, m, k, n = key
    if m < 16 or n < 16:
        return "scalar"
    if flat and (k < 128 or products(key) < 2 ** 27):
        return "scalar"
    if not flat and products(key) < 2 ** 24:
        return "scalar"
    return tile(key)


def by_blocks(min_blocks, min_products):
    """The 64x64 tile from min_blocks of its blocks; below, the 16x16 tile
    from min_products of batches M N K, or scalar when it is None."""
    def rule(key):
        _, _, m, _, n = key
        if m < 16 or n < 16:
            return "scalar"
        if blocks(key) >= min_blocks:
            return "shared64"
        if min_products is not None and products(key) >= min_products:
            return "shared16"
        return "scalar"
    return rule


def by_products(min_products):
    """One size threshold for 2D and batched matmuls."""
    def rule(key):
        _, _, m, _, n = key
        if m < 16 or n < 16 or products(key) < min_products:
            return "scalar"
        return tile(key)
    return rule


RULES = {"the rule at 02ca0f5": current}
for p in (20, 22, 24):
    RULES[f"one threshold: batches M N K >= 2^{p}"] = by_products(2 ** p)
for b in (16, 24, 32):
    RULES[f"64x64 tile from {b} blocks, else scalar"] = by_blocks(b, None)
    for p in (22, 23, 24):
        RULES[f"64x64 tile from {b} blocks, else 16x16 tile from batches M N K >= 2^{p}"] = by_blocks(b, 2 ** p)


def name(key):
    flat, b, m, k, n = key
    return f"{m}x{k}x{n}" if flat else f"{b}x{m}x{k}x{n}"


def best(key):
    return min(t for t in cases[key].values() if not math.isnan(t))


for label, rule in RULES.items():
    scored = [k for k in cases if not math.isnan(cases[k][rule(k)]) and not math.isnan(cases[k][current(k)])]
    losses = sorted(((cases[k][rule(k)] / best(k), k) for k in scored), reverse=True)
    slower = [l for l in losses if l[0] > 1.0]
    over5 = [l for l in losses if l[0] > 1.05]
    against = max((cases[k][rule(k)] / cases[k][current(k)], k) for k in scored)
    differs = sum(rule(k) != current(k) for k in scored)
    print(f"\n{label}")
    print(f"  {len(scored)} shapes scored, {len(cases) - len(scored)} not timed on its pick; "
          f"not the fastest on {len(slower)} ({len(over5)} by more than 5%), "
          f"largest loss {losses[0][0]:.2f} at {name(losses[0][1])}")
    print(f"  against 02ca0f5: {differs} shapes differ, worst {against[0]:.2f} at {name(against[1])}")

def listing(label):
    rule = RULES[label]
    print(f"\nEvery shape that \"{label}\" decides differently (ms; * marks the fastest timed):")
    print("shape | 64x64 blocks | 02ca0f5 -> rule | scalar | shared16 | shared64 | rule/02ca0f5")
    for key in sorted(cases, key=lambda k: (not k[0], products(k))):
        if rule(key) == current(key):
            continue
        t = cases[key]
        cells = " | ".join("untimed" if math.isnan(t[v]) else f"{t[v]:.5f}{'*' if t[v] == best(key) else ''}"
                           for v in VARIANTS)
        ratio = t[rule(key)] / t[current(key)]
        print(f"{name(key)} | {blocks(key)} | {current(key)} -> {rule(key)} | {cells} | "
              + ("untimed" if math.isnan(ratio) else f"{ratio:.2f}"))


# The rule the recipe takes, then the one that would also tile small batches.
listing("one threshold: batches M N K >= 2^24")
listing("64x64 tile from 32 blocks, else 16x16 tile from batches M N K >= 2^24")
