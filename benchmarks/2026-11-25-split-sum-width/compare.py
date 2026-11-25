"""Compare split_sums.cpp passes of two builds, case by case.

    python3 compare.py base-pass1.csv base-pass2.csv base-pass3.csv \
                       new-pass1.csv new-pass2.csv new-pass3.csv

A file's side is the part of its name before the first "-". A row counts
where other processes kept at most 0.5 CPUs busy while it was timed, a case
needs two counted rows on both sides, and a variant's time is the median of
its counted rows. For each backend it prints every case's time for the
sequential sum and for 4 to 64 partial sums as new / base, then the geometric
mean of each column and how many cases ran.
"""
import csv
import math
import os
import statistics
import sys
from collections import defaultdict

if not __debug__:
    raise SystemExit("run this script without python -O")

VARIANTS = ("scalar", "p4", "p8", "p16", "p32", "p64")
rows = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    side = os.path.basename(path).split("-")[0]
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["other_cpus"]) > 0.5:
                continue
            key = (r["backend"], r["op"], int(r["r"]), int(r["t"]))
            rows[key][side].append({v: float(r[v + "_ms"]) for v in VARIANTS})
sides = sorted({side for case in rows.values() for side in case})
assert sides == ["base", "new"], f"expected base-*.csv and new-*.csv, found sides {sides}"


def median_of(values):
    values = [v for v in values if not math.isnan(v)]
    return statistics.median(values) if values else math.nan


cases = {}
for key, case in rows.items():
    if all(len(case[side]) >= 2 for side in sides):
        cases[key] = {side: {v: median_of(row[v] for row in case[side]) for v in VARIANTS} for side in sides}
print(f"{len(cases)} cases with two or more counted rows on both sides; {len(rows) - len(cases)} not counted")
assert cases, "no case was counted"
for backend in sorted({key[0] for key in cases}):
    print(f"\n{backend}: new / base")
    print(f"{'case':>22} " + " ".join(f"{v:>7}" for v in VARIANTS))
    ratios = defaultdict(list)
    for key in sorted(k for k in cases if k[0] == backend):
        line = []
        for v in VARIANTS:
            base, new = cases[key]["base"][v], cases[key]["new"][v]
            ratio = new / base if base > 0 else math.nan
            if not math.isnan(ratio):
                ratios[v].append(ratio)
            line.append("    nan" if math.isnan(ratio) else f"{ratio:7.2f}")
        print(f"{key[1]:>8} {key[2]:>7}x{key[3]:<5} " + " ".join(line))
    print(f"{'geometric mean':>22} " + " ".join(
        f"{math.exp(statistics.fmean(map(math.log, ratios[v]))):7.2f}" if ratios[v] else "    nan" for v in VARIANTS))
