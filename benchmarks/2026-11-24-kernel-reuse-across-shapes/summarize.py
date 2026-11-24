"""Medians and ranges of first_call.csv, in ms.

    python3 summarize.py ROUNDS first_call.csv > first_call.md

Fails unless every workload has a miss and a hit row for each of ROUNDS rounds.
"""
import collections
import csv
import statistics
import sys

WORKLOADS = ["mlp-forward", "attention-forward", "transformer-forward", "mlp-step", "transformer-step",
             "smollm2-forward"]
FIELDS = ["total_ms", "module_ms", "render_ms", "run_ms", "graph_ms"]

rounds = int(sys.argv[1])
rows = collections.defaultdict(dict)
with open(sys.argv[2]) as f:
    for r in csv.DictReader(f):
        key = (r["workload"], r["cache"])
        if r["round"] in rows[key]:
            sys.exit(f"{key} round {r['round']} appears twice")
        rows[key][r["round"]] = {k: float(r[k]) for k in FIELDS}
for w in WORKLOADS:
    for cache in ("miss", "hit"):
        if sorted(rows[(w, cache)]) != sorted(str(i) for i in range(rounds)):
            sys.exit(f"{w} {cache} has rounds {sorted(rows[(w, cache)])}, not 0 to {rounds - 1}")


def values(w, cache, field):
    return sorted(s[field] for s in rows[(w, cache)].values())


def cell(xs):
    fmt = (lambda x: f"{x:,.0f}") if statistics.median(xs) >= 10 else (lambda x: f"{x:.1f}")
    return f"{fmt(statistics.median(xs))} ({fmt(xs[0])} to {fmt(xs[-1])})"


print(f"Median (range) of {rounds} rounds, ms.")
print()
print("| Workload | Cache | First call | Module build and load | Second rendering, after the call | Second call | Graph |")
print("|---|---|---:|---:|---:|---:|---:|")
for w in WORKLOADS:
    for cache in ("miss", "hit"):
        print(f"| {w} | {cache} | " + " | ".join(cell(values(w, cache, f)) for f in FIELDS) + " |")
print()
print("| Workload | Module build and load, share of a miss | Time a hit saves |")
print("|---|---:|---:|")
for w in WORKLOADS:
    miss = statistics.median(values(w, "miss", "total_ms"))
    module = statistics.median(values(w, "miss", "module_ms"))
    hit = statistics.median(values(w, "hit", "total_ms"))
    print(f"| {w} | {100 * module / miss:.0f}% | {miss - hit:,.0f} ms, {100 * (miss - hit) / miss:.0f}% |")
