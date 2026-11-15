"""Score the tile rule card #95 selected against the rule before it, on one
sweep of matmuls.cpp.

    python3 selected_rule.py rtx5070-pass1-plain.csv rtx5070-pass2-plain.csv

Unlike tile_rule.py this scores the 32x32 tile too. A shape's time for a
variant is the mean of the passes. The report gives every shape whose pick
changes, as the new pick's time over the old pick's.
"""
import csv
import math
import statistics
import sys

VARIANTS = ("scalar", "shared16", "shared32", "shared64")


def load(paths):
    rows = {}
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
                rows.setdefault(key, []).append({v: float(r[v + "_ms"]) for v in VARIANTS})
    return {k: {v: statistics.mean(p[v] for p in passes) for v in VARIANTS}
            for k, passes in rows.items() if len(passes) == len(paths)}


def blocks(b, m, n):
    return b * ((m + 63) // 64) * ((n + 63) // 64)


def before(b, m, k, n):
    if m < 16 or n < 16 or b * m * n * k < 2 ** 24:
        return "scalar"
    return "shared64" if blocks(b, m, n) >= 32 else "shared16"


def selected(b, m, k, n):
    register_tile = blocks(b, m, n) >= 24
    if m < 16 or n < 16 or (b * m * n * k < 2 ** 24 and not register_tile):
        return "scalar"
    if register_tile:
        return "shared64"
    return "shared32" if m >= 32 and n >= 32 else "shared16"


def geomean(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


times = load(sys.argv[1:])
changed = []
for (family, b, m, k, n), t in times.items():
    old, new = before(b, m, k, n), selected(b, m, k, n)
    if old != new and not math.isnan(t[old]) and not math.isnan(t[new]):
        changed.append((t[new] / t[old], f"{b}x{m}x{k}x{n}", old, new))
changed.sort()
ratios = [c[0] for c in changed]
print(f"{len(times)} shapes in all {len(sys.argv) - 1} passes; {len(changed)} change their pick")
print(f"selected / before: geometric mean {geomean(ratios):.3f}, {min(ratios):.2f} to {max(ratios):.2f}, "
      f"more than 3% slower on {sum(r > 1.03 for r in ratios)}")
kinds = {}
for ratio, _, old, new in changed:
    kinds.setdefault((old, new), []).append(ratio)
for (old, new), rs in sorted(kinds.items()):
    print(f"  {old} -> {new}: {len(rs)} shapes, geometric mean {geomean(rs):.3f}, at most {max(rs):.2f}")
print()
for ratio, shape, old, new in changed:
    print(f"{ratio:.2f} {shape} {old} -> {new}")
