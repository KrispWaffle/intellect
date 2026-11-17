"""A 2D CUDA matmul that reads a transposed operand: the tile over the view in
place against copying the view first.

    python3 transposed.py pass1-transposed.csv pass2-transposed.csv

A row's time for a variant is the mean of its passes. inplace_tile is nan
where Default copies the view and leaves the copy scalar, so those rows
compare only the copies. default is Default's plan where it copies a left view
and tiles the copy (card #107), and nan elsewhere and in passes before it.
copy_wide is the copy on the 32x32 tile where M and N are 32 or more, nan in
passes before #107. The report gives, per view (left: transpose(a) @ b, right:
a @ transpose(b)), the range and median of inplace_tile over copy_tile and of
default over inplace_tile, then of copy_wide over copy_tile by the 32x32
tile's block count, then every row.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

VARIANTS = ("copy_scalar", "copy_tile", "copy_wide", "inplace_tile", "default")
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["view"], int(r["m"]), int(r["k"]), int(r["n"]))].append(r)
cases = {k: {v: statistics.mean(float(r.get(v + "_ms", "nan")) for r in rs) for v in VARIANTS}
         for k, rs in rows.items() if len(rs) == len(sys.argv) - 1}
print(f"{len(cases)} shapes in all {len(sys.argv) - 1} passes")
for view in ("right", "left"):
    for label, keep in (("M and N of 32 or more", lambda m, n: m >= 32 and n >= 32),
                        ("M or N of 16 to 31", lambda m, n: min(m, n) < 32)):
        for count, what, num, den in (
                ("tiled in place", "in place / copy and tile", "inplace_tile", "copy_tile"),
                ("copied by Default", "Default / in place", "default", "inplace_tile")):
            ratios = sorted(t[num] / t[den] for (v, m, k, n), t in cases.items()
                            if v == view and keep(m, n) and not math.isnan(t[num] / t[den]))
            if ratios:
                print(f"{view}, {label}: {len(ratios)} {count}; {what} "
                      f"{ratios[0]:.2f} to {ratios[-1]:.2f}, median {statistics.median(ratios):.2f}")
for label, keep in (("16 or fewer", lambda blocks: blocks <= 16), ("32 or more", lambda blocks: blocks >= 32)):
    ratios = sorted(t["copy_wide"] / t["copy_tile"] for (v, m, k, n), t in cases.items()
                    if keep(((m + 31) // 32) * ((n + 31) // 32)) and not math.isnan(t["copy_wide"]))
    if ratios:
        print(f"both views, {label} blocks of 32x32: {len(ratios)} shapes; 32x32 / 16x16 over the copy "
              f"{ratios[0]:.2f} to {ratios[-1]:.2f}, median {statistics.median(ratios):.2f}")
print("\nview MxKxN | copy_scalar | copy_tile | copy_wide | inplace_tile | default | in place / copy and tile"
      " | Default / in place (ms)")
for (view, m, k, n), t in sorted(cases.items()):
    ratios = (t["inplace_tile"] / t["copy_tile"], t["default"] / t["inplace_tile"])
    print(f"{view} {m}x{k}x{n} | " + " | ".join(f"{t[v]:.5f}" for v in VARIANTS)
          + "".join("" if math.isnan(r) else f" | {r:.2f}" for r in ratios))
