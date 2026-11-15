"""Score rules for how many partial sums a C or LLVM row sum takes.

    python3 analyze.py pass1.csv pass2.csv pass3.csv

A row counts where other processes kept at most QUIET CPUs busy while it was
timed; this machine idles at 0.5 to 1 busy CPU with nothing built or tested,
so QUIET is 1.5 where the Ryzen sweeps used 0.5. A case needs two counted
rows, and its time for a variant is the median of its counted rows. A rule
maps a case's term count to a number of partials; for each rule and backend
the report gives the cases where its pick is more than 3% slower than the
fastest of 4 to 64 partials, the largest such loss, and the most its pick is
slower than today's 8 partials.
"""
import csv
import statistics
import sys
from collections import defaultdict

QUIET = 1.5
PARTIALS = (4, 8, 16, 32, 64)
rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["other_cpus"]) > QUIET:
                continue
            key = (r["backend"], r["op"], int(r["r"]), int(r["t"]))
            rows[key].append({k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")})
cases = {k: {v: statistics.median(row[v] for row in rs) for v in rs[0]}
         for k, rs in rows.items() if len(rs) >= 2}
print(f"{len(cases)} cases with two or more counted rows; {len(rows) - len(cases)} not counted")


def stepped(*steps):
    """Partials from a list of (min_terms, partials), the last that applies."""
    def rule(terms):
        partials = 8
        for min_terms, p in steps:
            if terms >= min_terms:
                partials = p
        return partials
    return rule


RULES = {
    "8 partials (today)": stepped(),
    "16 from 128 terms": stepped((128, 16)),
    "16 from 96 terms": stepped((96, 16)),
    "16 from 256 terms": stepped((256, 16)),
    "16 from 128 terms, 32 from 1024": stepped((128, 16), (1024, 32)),
    "16 from 128 terms, 32 from 512": stepped((128, 16), (512, 32)),
    "16 from 256 terms, 32 from 1024": stepped((256, 16), (1024, 32)),
    "32 from 128 terms": stepped((128, 32)),
}


def name(key):
    return f"{key[1]} {key[2]}x{key[3]}"


for label, rule in RULES.items():
    print(f"\n{label}")
    for backend in ("c", "llvm"):
        keys = sorted(k for k in cases if k[0] == backend)
        losses, against = [], []
        for k in keys:
            t = cases[k]
            pick = t[f"p{rule(k[3])}"]
            losses.append((pick / min(t[f"p{p}"] for p in PARTIALS), k))
            against.append((pick / t["p8"], k))
        slower = [l for l in losses if l[0] > 1.03]
        worst = max(losses)
        worst_against = max(against)
        total = statistics.geometric_mean(a for a, _ in against)
        print(f"  {backend}: {len(keys)} cases; more than 3% slower than the best on {len(slower)}, "
              f"largest {worst[0]:.2f} at {name(worst[1])}; against 8 partials: worst {worst_against[0]:.2f} "
              f"at {name(worst_against[1])}, geometric mean {total:.3f}")

print("\nEvery case (ms, median of counted rows; ratios to 8 partials):")
print("backend case | rows | scalar | " + " | ".join(f"p{p}" for p in PARTIALS))
for k in sorted(cases, key=lambda k: (k[0], k[3], k[2], k[1])):
    t = cases[k]
    print(f"{k[0]:4s} {name(k)} | {len(rows[k])} | {t['scalar']:.5f} | "
          + " | ".join(f"{t[f'p{p}']:.5f} ({t[f'p{p}'] / t['p8']:.2f})" for p in PARTIALS))
