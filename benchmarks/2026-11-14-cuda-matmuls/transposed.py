"""A 2D CUDA matmul that reads a transposed operand: the tile over the view in
place against copying the view first.

    python3 transposed.py pass1-transposed.csv pass2-transposed.csv

A row's time for a variant is the mean of its passes. inplace_tile is nan
where Default copies the view, so those rows compare only the copies. The
report gives, per view (left: transpose(a) @ b, right: a @ transpose(b)), the
range and median of inplace_tile over copy_tile, then every row.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

VARIANTS = ("copy_scalar", "copy_tile", "inplace_tile")
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["view"], int(r["m"]), int(r["k"]), int(r["n"]))].append(r)
cases = {k: {v: statistics.mean(float(r[v + "_ms"]) for r in rs) for v in VARIANTS}
         for k, rs in rows.items() if len(rs) == len(sys.argv) - 1}
print(f"{len(cases)} shapes in all {len(sys.argv) - 1} passes")
for view in ("right", "left"):
    for label, keep in (("M and N of 32 or more", lambda m, n: m >= 32 and n >= 32),
                        ("M or N of 16 to 31", lambda m, n: min(m, n) < 32)):
        ratios = sorted(t["inplace_tile"] / t["copy_tile"] for (v, m, k, n), t in cases.items()
                        if v == view and keep(m, n) and not math.isnan(t["inplace_tile"]))
        if ratios:
            print(f"{view}, {label}: {len(ratios)} tiled in place; in place / copy and tile "
                  f"{ratios[0]:.2f} to {ratios[-1]:.2f}, median {statistics.median(ratios):.2f}")
print("\nview MxKxN | copy_scalar | copy_tile | inplace_tile | in place / copy and tile (ms)")
for (view, m, k, n), t in sorted(cases.items()):
    ratio = t["inplace_tile"] / t["copy_tile"]
    print(f"{view} {m}x{k}x{n} | " + " | ".join(f"{t[v]:.5f}" for v in VARIANTS)
          + ("" if math.isnan(ratio) else f" | {ratio:.2f}"))
