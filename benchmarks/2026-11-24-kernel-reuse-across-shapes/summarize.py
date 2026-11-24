"""Medians and ranges of first_call.csv, in ms.

    python3 summarize.py first_call.csv > first_call.md

"other" is total minus graph, module, render and run: autograd, planning and
the checks around them.
"""
import collections
import csv
import statistics
import sys

rows = collections.defaultdict(list)
order = []
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        key = (r["workload"], r["cache"])
        if r["workload"] not in order:
            order.append(r["workload"])
        values = {k: float(v) for k, v in r.items() if k.endswith("_ms")}
        values["other_ms"] = values["total_ms"] - sum(
            values[k] for k in ("graph_ms", "module_ms", "render_ms", "run_ms"))
        rows[key].append(values)


def cell(samples, field):
    xs = sorted(s[field] for s in samples)
    med = statistics.median(xs)
    fmt = (lambda x: f"{x:.0f}") if med >= 10 else (lambda x: f"{x:.1f}")
    return f"{fmt(med)} ({fmt(xs[0])} to {fmt(xs[-1])})"


fields = ["total_ms", "module_ms", "render_ms", "other_ms", "run_ms", "graph_ms"]
print("Median (range) of", len(rows[(order[0], "miss")]), "rounds, ms.")
print()
print("| Workload | Cache | Total | Module | Render | Autograd, plan | Run | Graph |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for w in order:
    for cache in ("miss", "hit"):
        print(f"| {w} | {cache} | " + " | ".join(cell(rows[(w, cache)], f) for f in fields) + " |")
print()
print("| Workload | Module share of a miss | A hit's total as a share of a miss |")
print("|---|---:|---:|")
for w in order:
    miss = statistics.median(s["total_ms"] for s in rows[(w, "miss")])
    module = statistics.median(s["module_ms"] for s in rows[(w, "miss")])
    hit = statistics.median(s["total_ms"] for s in rows[(w, "hit")])
    print(f"| {w} | {100 * module / miss:.0f}% | {100 * hit / miss:.0f}% |")
