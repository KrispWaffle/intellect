#!/usr/bin/env python3
"""analyze.py PASS.csv...: each kernel's time over the ballot kernel's.

Times are the mean of the passes. A family's entry is its fastest member on
that shape, so `walk` and `fill+walk` are given their best row count and block
size per shape.
"""
import csv
import statistics
import sys

FAMILIES = ["lanes select", "walk", "fill+walk", "lanes if", "lanes shared-if", "walkif",
            "fill+walkif"]
GROUPS = [
    ("IR instructions, one launch", ["lanes select", "walk"]),
    ("and a stage of two launches", ["lanes select", "walk", "fill+walk"]),
    ("and a conditional region", FAMILIES),
]


def family(variant):
    return next((name for name in FAMILIES if variant == name or variant.startswith(name + " ")),
                variant)


def selected(width, ids):
    return width >= 8 or (2 <= width <= 7 and width * ids >= 256)


def main(paths):
    passes = []
    for path in paths:
        with open(path, newline="") as f:
            passes.append({(int(r["rows"]), int(r["width"]), int(r["ids"]), r["variant"]): float(r["ms"])
                           for r in csv.DictReader(f)})
    keys = list(passes[0])
    if any(set(p) != set(keys) for p in passes):
        sys.exit("the passes hold different rows")
    mean = {k: statistics.fmean(p[k] for p in passes) for k in keys}
    spread = sorted(max(p[k] for p in passes) / min(p[k] for p in passes) for k in keys)
    print(f"{len(keys)} rows in each of {len(passes)} passes. Largest pass-to-pass ratio "
          f"{spread[-1]:.3f}; {sum(s <= 1.05 for s in spread)} rows within 5%.\n")

    shapes = list(dict.fromkeys(k[:3] for k in keys))
    best = {}
    print("| Table, ids | Rule | ballot, us | " + " | ".join(FAMILIES) + " |")
    print("|---|---|---:|" + "---:|" * len(FAMILIES))
    for shape in shapes:
        rows, width, ids = shape
        ballot = mean[shape + ("ballot",)]
        cells = []
        for name in FAMILIES:
            members = {k[3]: mean[k] for k in keys if k[:3] == shape and family(k[3]) == name}
            if not members:
                cells.append("not run")
                continue
            variant = min(members, key=members.get)
            best[shape, name] = members[variant] / ballot
            detail = variant[len(name):].strip()
            cells.append(f"{members[variant] / ballot:.2f}" + (f" ({detail})" if detail else ""))
        rule = "ballot" if selected(width, ids) else "scalar"
        print(f"| {rows}x{width}, {ids} | {rule} | {ballot * 1000:.1f} | " + " | ".join(cells) + " |")

    chosen = [s for s in shapes if selected(s[1], s[2])]
    print(f"\nOver the {len(chosen)} shapes the selection rule gives the ballot kernel, the fastest "
          "kernel of each group, as its time over the ballot kernel's:\n")
    print("| Kernels | Median | Range | Shapes more than 3% slower | Shapes more than 2x slower |")
    print("|---|---:|---|---:|---:|")
    for label, names in GROUPS:
        ratios = [min(best[s, n] for n in names if (s, n) in best) for s in chosen]
        print(f"| {label} | {statistics.median(ratios):.2f} | {min(ratios):.2f} to {max(ratios):.2f} | "
              f"{sum(r > 1.03 for r in ratios)} | {sum(r > 2 for r in ratios)} |")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
