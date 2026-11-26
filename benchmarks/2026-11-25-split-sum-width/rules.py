"""Score rules for how many partial sums a C row sum takes, on one build's passes.

    python3 rules.py new-pass1.csv new-pass2.csv new-pass3.csv

Like ../2026-11-22-clang-defaults/split-sums/analyze.py, for rules that start
at 16 terms: a row counts where other processes kept at most 0.5 CPUs busy, a
case needs two counted rows, and a variant's time is the median of its counted
rows. It prints every C case's time for each variant over its fastest
variant's, then for each rule the cases where its pick is more than 3% slower
than the fastest, the largest such loss, and its picks against today's rule's.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

if not __debug__:
    raise SystemExit("run this script without python -O")

VARIANTS = ("scalar", "p4", "p8", "p16", "p32", "p64")


def stepped(*steps):
    """Sequential below the first step's terms; else the partials of the last step that applies."""
    def rule(terms):
        partials = 0
        for at, p in steps:
            if terms >= at:
                partials = p
        return partials
    return rule


TODAY = "8 from 16 terms, 16 from 128 (today)"
RULES = {
    TODAY: stepped((16, 8), (128, 16)),
    "8 from 16 terms, 16 from 128, 32 from 1024": stepped((16, 8), (128, 16), (1024, 32)),
    "8 from 16 terms, 16 from 128, 32 from 256": stepped((16, 8), (128, 16), (256, 32)),
    "8 from 16 terms, 32 from 128": stepped((16, 8), (128, 32)),
    "8 from 16 terms, 16 from 64, 32 from 128": stepped((16, 8), (64, 16), (128, 32)),
    "8 from 16 terms, 32 from 96": stepped((16, 8), (96, 32)),
    "8 from 16 terms, 32 from 64": stepped((16, 8), (64, 32)),
    "4 from 16 terms, 8 from 32, 32 from 128": stepped((16, 4), (32, 8), (128, 32)),
}

rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["backend"] == "c" and float(r["other_cpus"]) <= 0.5:
                rows[(r["op"], int(r["t"]), int(r["r"]))].append({v: float(r[v + "_ms"]) for v in VARIANTS})
cases = {k: {v: statistics.median(row[v] for row in rs) for v in VARIANTS} for k, rs in rows.items() if len(rs) >= 2}
print(f"{len(cases)} C cases with two or more counted rows; {len(rows) - len(cases)} not counted")
assert cases, "no case was counted"


def pick(case, rule, terms):
    partials = rule(terms)
    return case[f"p{partials}" if partials else "scalar"]


print(f"\n{'case':>22} " + " ".join(f"{v:>7}" for v in VARIANTS) + "   time / the case's fastest")
for key in sorted(cases, key=lambda k: (k[1], k[2], k[0])):
    best = min(cases[key].values())
    print(f"{key[0]:>8} {key[2]:>7}x{key[1]:<5} " + " ".join(f"{cases[key][v] / best:7.2f}" for v in VARIANTS))
print()
for name, rule in RULES.items():
    losses = [pick(case, rule, key[1]) / min(case.values()) for key, case in cases.items()]
    against = [pick(case, rule, key[1]) / pick(case, RULES[TODAY], key[1]) for key, case in cases.items()]
    print(f"{name}: more than 3% slower than the fastest on {sum(loss > 1.03 for loss in losses)} of "
          f"{len(cases)}, largest {max(losses):.2f}; against today: geometric mean "
          f"{math.exp(statistics.fmean(map(math.log, against))):.3f}, worst {max(against):.2f}")
