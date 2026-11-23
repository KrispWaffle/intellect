"""Score rules for whether and how many partial sums a C or LLVM row sum takes.

    python3 analyze.py pass1.csv pass2.csv pass3.csv

../2026-11-14-cpu-split-sums/analyze.py with the 32-term threshold scored too.
A row counts where other processes kept at most QUIET CPUs busy while it was
timed (0.5, as the Ryzen sweeps used; QUIET in the environment changes it). A
case needs two counted rows, and its time for a variant is the median of its
counted rows. A rule maps a case's term count to 0 (the sequential sum) or a
number of partials; for each rule and backend the report gives the cases
where its pick is more than 3% slower than the fastest of the sequential sum
and 4 to 64 partials, the largest such loss, and the most its pick is slower
than today's rule's.
"""
import csv
import math
import os
import statistics
import sys
from collections import defaultdict

QUIET = float(os.environ.get("QUIET", "0.5"))
VARIANTS = ("scalar", "p4", "p8", "p16", "p32", "p64")
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["other_cpus"]) > QUIET:
                continue
            key = (r["backend"], r["op"], int(r["r"]), int(r["t"]))
            rows[key].append({k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")})


def median_of(values):
    values = [v for v in values if not math.isnan(v)]
    return statistics.median(values) if values else math.nan


cases = {k: {v: median_of(row[v] for row in rs) for v in VARIANTS}
         for k, rs in rows.items() if len(rs) >= 2}
print(f"{len(cases)} cases with two or more counted rows; {len(rows) - len(cases)} not counted")


def stepped(min_terms, *steps):
    """Sequential below min_terms; else 8 partials, or the last of the
    (min_terms, partials) steps that applies."""
    def rule(terms):
        if terms < min_terms:
            return 0
        partials = 8
        for at, p in steps:
            if terms >= at:
                partials = p
        return partials
    return rule


TODAY = "from 32 terms: 8, 16 from 128, 32 from 1024 (today)"
RULES = {
    TODAY: stepped(32, (128, 16), (1024, 32)),
    "from 16 terms: 8, 16 from 128, 32 from 1024": stepped(16, (128, 16), (1024, 32)),
    "from 24 terms: 8, 16 from 128, 32 from 1024": stepped(24, (128, 16), (1024, 32)),
    "from 48 terms: 8, 16 from 128, 32 from 1024": stepped(48, (128, 16), (1024, 32)),
    "from 32 terms: 8 only": stepped(32),
    "from 32 terms: 4, 8 from 128, 16 from 1024": stepped(32, (0, 4), (128, 8), (1024, 16)),
    "from 32 terms: 4, 16 from 128, 32 from 1024": stepped(32, (0, 4), (128, 16), (1024, 32)),
    "from 32 terms: 8, 16 from 128": stepped(32, (128, 16)),
    "from 32 terms: 8, 16 from 96, 32 from 1024": stepped(32, (96, 16), (1024, 32)),
    "from 32 terms: 8, 16 from 256, 32 from 1024": stepped(32, (256, 16), (1024, 32)),
    "from 32 terms: 8, 16 from 128, 32 from 512": stepped(32, (128, 16), (512, 32)),
    "from 32 terms: 8, 32 from 128": stepped(32, (128, 32)),
    "from 16 terms: 8, 16 from 128": stepped(16, (128, 16)),
    "from 24 terms: 8, 16 from 128": stepped(24, (128, 16)),
}


def variant(partials):
    return f"p{partials}" if partials else "scalar"


def name(key):
    return f"{key[1]} {key[2]}x{key[3]}"


def best(t):
    return min(v for v in t.values() if not math.isnan(v))


for label, rule in RULES.items():
    print(f"\n{label}")
    for backend in ("c", "llvm"):
        keys = sorted(k for k in cases if k[0] == backend and not math.isnan(cases[k][variant(rule(k[3]))]))
        if not keys:
            continue
        losses, against = [], []
        for k in keys:
            t = cases[k]
            pick = t[variant(rule(k[3]))]
            losses.append((pick / best(t), k))
            against.append((pick / t[variant(RULES[TODAY](k[3]))], k))
        slower = [l for l in losses if l[0] > 1.03]
        worst = max(losses)
        worst_against = max(against)
        total = statistics.geometric_mean(a for a, _ in against)
        print(f"  {backend}: {len(keys)} cases; more than 3% slower than the best on {len(slower)}, "
              f"largest {worst[0]:.2f} at {name(worst[1])}; against today: worst {worst_against[0]:.2f} "
              f"at {name(worst_against[1])}, geometric mean {total:.3f}")

print("\nEvery case (ms, median of counted rows; ratios to 8 partials; * marks today's pick):")
print("backend case | rows | " + " | ".join(VARIANTS))
for k in sorted(cases, key=lambda k: (k[0], k[3], k[2], k[1])):
    t = cases[k]
    pick = variant(RULES[TODAY](k[3]))
    print(f"{k[0]:4s} {name(k)} | {len(rows[k])} | "
          + " | ".join(f"{t[v]:.5f} ({t[v] / t['p8']:.2f}){'*' if v == pick else ''}" for v in VARIANTS))
