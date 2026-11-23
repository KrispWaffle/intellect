"""Score two rows of C matmul lanes by one matrix's K x N (#169).

    python3 two_rows_by_size.py i7-12700/pass*.csv

On the shapes two_rows.py scores (L, the widest of 32, 16 and 8 dividing N,
is 8 or more and below N, and 2 divides M; rows where other processes kept
more than QUIET CPUs busy are dropped, and a variant's time is the median of
two or more counted rows), the time of "two rows from K x N >= T, else one
row" summed over the shapes, against the faster of the two plans per shape,
with how many shapes it leaves more than 3% slower than that and the worst.
"""
import csv
import math
import os
import statistics
import sys
from collections import defaultdict

QUIET = float(os.environ.get("QUIET", "0.5"))
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["backend"] != "c" or float(r["other_cpus"]) > QUIET:
                continue
            key = (r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            rows[key].append({k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")})


def lanes(n):
    return 32 if n % 32 == 0 else 16 if n % 16 == 0 else 8 if n % 8 == 0 else 4


def time(samples, variant):
    values = [s[variant] for s in samples if not math.isnan(s.get(variant, math.nan))]
    return statistics.median(values) if len(values) >= 2 else math.nan


shapes = []
for (family, b, m, k, n), samples in rows.items():
    if m % 2 or lanes(n) < 8 or lanes(n) >= n:
        continue
    one, two = time(samples, f"flat{lanes(n)}"), time(samples, "col2")
    if not (math.isnan(one) or math.isnan(two)):
        shapes.append((k * n, one, two))
best = sum(min(one, two) for _, one, two in shapes)
print(f"{len(shapes)} shapes; the faster plan per shape totals {best:.2f} ms")
for label, lo, hi in (("below 16,384", 0, 16384), ("16,384 to 262,143", 16384, 262144), ("262,144 and up", 262144, math.inf)):
    r = [two / one for kn, one, two in shapes if lo <= kn < hi]
    if r:
        print(f"K x N {label}: {len(r)} shapes, two rows over one {min(r):.2f} to {max(r):.2f}, median {statistics.median(r):.2f}")
for threshold in (0, 4096, 8192, 16384, 32768, 65536, 131072, 262144, math.inf):
    times = [(two if kn >= threshold else one, min(one, two)) for kn, one, two in shapes]
    total = sum(t for t, _ in times)
    slower = sum(t > 1.03 * b for t, b in times)
    worst = max(t / b for t, b in times)
    name = "never" if threshold == math.inf else f"{threshold:,}"
    print(f"two rows from K x N {name:>9}: {total / best:.3f} of the faster plan's total, "
          f"{slower} shapes more than 3% slower, worst {worst:.2f}")
