"""Medians of the passes' CSVs: python3 summarize.py pass*.csv"""
import csv
import statistics
import sys
from collections import defaultdict

samples = defaultdict(list)
for path in sys.argv[1:]:
    with open(path) as f:
        for row in csv.DictReader(f):
            compiler = row["compiler"].rsplit("/", 1)[-1]
            samples[(compiler, row["workload"], row["cache"], row["label"])].append(
                (float(row["total_ms"]), float(row["module_ms"])))

print("| compiler | workload | cache | n | main total | new total | main module | new module | module saved |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|")
for compiler, workload, cache in sorted({k[:3] for k in samples}):
    base, new = samples[(compiler, workload, cache, "base")], samples[(compiler, workload, cache, "new")]
    med = lambda rows, i: statistics.median(r[i] for r in rows)
    print(f"| {compiler} | {workload} | {cache} | {len(new)} | {med(base, 0):.2f} | {med(new, 0):.2f} | "
          f"{med(base, 1):.2f} | {med(new, 1):.2f} | {med(base, 1) - med(new, 1):.2f} |")
