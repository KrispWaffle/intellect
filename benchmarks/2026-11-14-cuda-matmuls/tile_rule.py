"""Score which CUDA matmuls take a tile against today's rule, on this sweep
and on the RTX 5070's.

    python3 tile_rule.py pass1-plain.csv pass2-plain.csv \
        --rtx5070 ../2026-11-13-cuda-ragged-tiles/ragged-pass1.csv ../2026-11-13-cuda-ragged-tiles/ragged-pass2.csv \
        --rtx5070 ../2026-11-12-cuda-shared-tiles/shared-pass1.csv ../2026-11-12-cuda-shared-tiles/shared-pass2.csv

Each group of CSVs after its flag is one sweep; a shape's time for a variant
is the mean of that sweep's passes, as ../2026-11-13-default-recipe/
cuda_matmul_rule.py takes it. The variants are the scalar stage, the 16x16
tile (shared16) and the 64x64 register tile (shared64). The RTX 5070's
shared sweep timed a tile only where it divides M and N; a rule whose pick
is untimed on a shape is not scored there. For each rule and sweep the
report gives the shapes it decides differently from today's rule, the most
its pick is slower and faster than today's there, and the shapes where its
pick is not the fastest timed variant.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

VARIANTS = ("scalar", "shared16", "shared64")


def load(paths):
    rows = defaultdict(dict)
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["family"].endswith("2d"), int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
                rows[key][path] = {v: float(r[v + "_ms"]) for v in VARIANTS}
    return {k: {v: statistics.mean(p[v] for p in passes.values()) for v in VARIANTS}
            for k, passes in rows.items() if len(passes) == len(paths)}


sweeps, label = {}, "RTX 3060 Ti"
groups = [[]]
names = [label]
for arg in sys.argv[1:]:
    if arg == "--rtx5070":
        groups.append([])
        names.append(f"RTX 5070 sweep {len(names)}")
        continue
    groups[-1].append(arg)
for name, paths in zip(names, groups):
    sweeps[name] = load(paths)
    print(f"{name}: {len(sweeps[name])} shapes in all {len(paths)} passes")


def blocks(key):
    _, b, m, _, n = key
    return b * ((m + 63) // 64) * ((n + 63) // 64)


def products(key):
    _, b, m, k, n = key
    return b * m * n * k


def by_blocks(min_blocks, small_blocks=None):
    """Today's rule is by_blocks(32): from 2^24 products a tile, the 64x64
    one from min_blocks of its blocks. small_blocks also tiles a matmul below
    2^24 products with the 64x64 tile from that many blocks."""
    def rule(key):
        _, _, m, _, n = key
        if m < 16 or n < 16:
            return "scalar"
        if products(key) >= 2 ** 24:
            return "shared64" if blocks(key) >= min_blocks else "shared16"
        if small_blocks is not None and blocks(key) >= small_blocks:
            return "shared64"
        return "scalar"
    return rule


today = by_blocks(32)
RULES = {
    "today: a tile from 2^24, the 64x64 tile from 32 blocks": today,
    "and below 2^24 the 64x64 tile from 32 blocks (#95's wider rule)": by_blocks(32, 32),
    "and below 2^24 the 64x64 tile from 24 blocks": by_blocks(32, 24),
    "the 64x64 tile from 24 blocks at any size": by_blocks(24, 24),
    "the 64x64 tile from 16 blocks at any size": by_blocks(16, 16),
}


def name(key):
    flat, b, m, k, n = key
    return f"{m}x{k}x{n}" if flat else f"{b}x{m}x{k}x{n}"


for label, rule in RULES.items():
    print(f"\n{label}")
    for sweep, cases in sweeps.items():
        scored = [k for k in cases if not math.isnan(cases[k][rule(k)]) and not math.isnan(cases[k][today(k)])]
        best = {k: min(t for t in cases[k].values() if not math.isnan(t)) for k in scored}
        slower = [k for k in scored if cases[k][rule(k)] > 1.05 * best[k]]
        changed = [k for k in scored if rule(k) != today(k)]
        ratios = sorted((cases[k][rule(k)] / cases[k][today(k)], k) for k in changed)
        span = (f"{ratios[0][0]:.2f} at {name(ratios[0][1])} to {ratios[-1][0]:.2f} at {name(ratios[-1][1])}"
                if ratios else "-")
        print(f"  {sweep}: {len(scored)} scored, {len(cases) - len(scored)} untimed; not within 5% of the "
              f"fastest on {len(slower)}; {len(changed)} differ from today, rule/today {span}")


def listing(label):
    rule = RULES[label]
    print(f"\nEvery shape \"{label}\" decides differently from today (ms, mean of passes; rule/today):")
    keys = sorted(set().union(*(cases.keys() for cases in sweeps.values())), key=lambda k: (products(k), name(k)))
    for key in keys:
        if rule(key) == today(key):
            continue
        cells = []
        for sweep, cases in sweeps.items():
            t = cases.get(key)
            if not t:
                continue
            r = t[rule(key)] / t[today(key)]
            cells.append(f"{sweep}: " + " ".join(f"{v} {t[v]:.5f}" for v in VARIANTS) + f" -> {r:.2f}")
        print(f"{name(key)} ({blocks(key)} blocks, 2^{math.log2(products(key)):.1f}) {today(key)} -> {rule(key)} | "
              + " | ".join(cells))


listing("and below 2^24 the 64x64 tile from 24 blocks")
listing("the 64x64 tile from 24 blocks at any size")


def wide_tiles(path_groups):
    """The 32x32 tile (shared32) against the 16x16 tile where the selected
    rule takes the 16x16 one with M and N of 32 or more, on the sweeps that
    timed shared32."""
    print("\nThe 32x32 tile where the selected rule takes the 16x16 one, M and N of 32 or more (shared32 / shared16):")
    rule = RULES["the 64x64 tile from 24 blocks at any size"]
    for sweep, paths in path_groups:
        rows = defaultdict(list)
        for path in paths:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    if "shared32_ms" in r:
                        rows[(r["family"].endswith("2d"), int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))].append(r)
        ratios = []
        for key, rs in rows.items():
            if len(rs) != len(paths) or rule(key) != "shared16" or key[2] < 32 or key[4] < 32:
                continue
            wide = statistics.mean(float(r["shared32_ms"]) for r in rs)
            narrow = statistics.mean(float(r["shared16_ms"]) for r in rs)
            if not math.isnan(wide) and not math.isnan(narrow):
                ratios.append((wide / narrow, key))
        ratios.sort()
        if ratios:
            print(f"  {sweep}: {len(ratios)} shapes, {ratios[0][0]:.2f} at {name(ratios[0][1])} to "
                  f"{ratios[-1][0]:.2f} at {name(ratios[-1][1])}, median {statistics.median(r for r, _ in ratios):.2f}")


wide_tiles([(n, p) for n, p in zip(names, groups)])
