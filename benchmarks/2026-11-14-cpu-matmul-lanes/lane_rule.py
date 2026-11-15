"""Score rules for a C or LLVM matmul's lanes on this sweep.

    python3 lane_rule.py pass1.csv pass2.csv pass3.csv

A row counts where other processes kept at most QUIET CPUs busy while it was
timed; this machine idles at 0.5 to 1 busy CPU with nothing built or tested,
so QUIET is 1.5 where the Ryzen sweeps used 0.5. A variant's time for a shape
is the median of its counted rows that timed it, given two or more of them
(narrow2 was added from pass 2). L is the widest of 32, 16 and 8 that divides
N, else 4: the lanes of today's rule, which takes them where 8 divides N or K
is 32 or more and leaves the matmul scalar otherwise (#141).

Each rule picks a variant per shape. The report gives, per rule and backend,
the shapes it decides differently from today's rule, the range and geometric
mean of its pick's time over today's there, and the shapes where its pick is
more than 5% slower than the fastest of the timed variants.
"""
import csv
import math
import os
import statistics
import sys
from collections import defaultdict

QUIET = float(os.environ.get("QUIET", "1.5"))
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["other_cpus"]) > QUIET:
                continue
            key = (r["backend"], r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            rows[key].append({k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")})


def median_of(samples):
    values = [v for v in samples if not math.isnan(v)]
    return statistics.median(values) if len(values) >= 2 else math.nan


cases = {}
for key, rs in rows.items():
    variants = set().union(*(r.keys() for r in rs))
    cases[key] = {v: median_of(r.get(v, math.nan) for r in rs) for v in variants}
print(f"{len(cases)} shapes; counted rows per shape: "
      f"{min(len(r) for r in rows.values())} to {max(len(r) for r in rows.values())}")


def lanes(n):
    return 32 if n % 32 == 0 else 16 if n % 16 == 0 else 8 if n % 8 == 0 else 4


def today(key):
    _, _, _, _, k, n = key
    return f"flat{lanes(n)}" if lanes(n) >= 8 or k >= 32 else "scalar"


def below_n(key):
    """Lanes stop below N: where L equals N, L / 2 lanes."""
    pick = today(key)
    n = key[5]
    if pick != "scalar" and lanes(n) == n:
        return f"flat{n // 2}"
    return pick


def below_n_rows2(key):
    """below_n, then 2 lanes along the rows where they are timed."""
    pick = below_n(key)
    if pick == "scalar":
        return pick
    n = key[5]
    variant = "narrow2" if lanes(n) == n else "col2"
    return variant if not math.isnan(cases[key].get(variant, math.nan)) else pick


def rows2(key):
    """Today's lanes, then 2 lanes along the rows where they are timed."""
    pick = today(key)
    if pick == "scalar" or math.isnan(cases[key].get("col2", math.nan)):
        return pick
    return "col2"


def rows2_below_n(key):
    """On C, today's lanes in two rows where L is 8 or more and below N and
    2 divides M (Default's rule from #95); elsewhere today's lanes."""
    pick = today(key)
    _, _, _, m, _, n = key
    if key[0] == "c" and 8 <= lanes(n) < n and m % 2 == 0 and pick != "scalar":
        return "col2"
    return pick


RULES = {
    "C: two rows where L is 8 or more and below N (selected)": rows2_below_n,
    "lanes stop below N": below_n,
    "lanes stop below N, then 2 along the rows": below_n_rows2,
    "today's lanes, then 2 along the rows": rows2,
}


def name(key):
    return f"{key[1]} b{key[2]} {key[3]}x{key[4]}x{key[5]}"


def best(key):
    return min(t for t in cases[key].values() if not math.isnan(t))


for label, rule in [("today (#141)", today)] + list(RULES.items()):
    print(f"\n{label}")
    for backend in ("c", "llvm"):
        keys = [k for k in sorted(cases) if k[0] == backend and not math.isnan(cases[k][rule(k)])]
        changed = [k for k in keys if rule(k) != today(k)]
        ratios = sorted((cases[k][rule(k)] / cases[k][today(k)], k) for k in changed)
        slower = [k for k in keys if cases[k][rule(k)] > 1.05 * best(k)]
        worst = max(((cases[k][rule(k)] / best(k), k) for k in keys), default=(1.0, None))
        span = (f"{ratios[0][0]:.2f} at {name(ratios[0][1])} to {ratios[-1][0]:.2f} at {name(ratios[-1][1])}, "
                f"geometric mean {statistics.geometric_mean(r for r, _ in ratios):.3f}" if ratios else "-")
        print(f"  {backend}: {len(keys)} shapes; {len(changed)} differ from today: {span}; "
              f"more than 5% slower than the fastest on {len(slower)}, largest {worst[0]:.2f}"
              + (f" at {name(worst[1])}" if worst[1] else ""))

print("\nEvery C shape whose lanes equal N (ms; ratios to today's pick):")
for key in sorted(cases):
    if key[0] != "c" or today(key) == "scalar" or lanes(key[5]) != key[5]:
        continue
    t = cases[key]
    cells = " | ".join(f"{v} {t[v]:.5f} ({t[v] / t[today(key)]:.2f})"
                       for v in ("scalar", "flat4", "flat8", "flat16", "flat32", "narrow2")
                       if not math.isnan(t.get(v, math.nan)))
    print(f"{name(key)} | {cells}")
