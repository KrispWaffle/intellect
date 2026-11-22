"""Medians and ranges of jit_passes.sh's CSVs: python3 jit_summary.py jit-pass*.csv"""
import csv
import statistics
import sys
from collections import defaultdict

samples = defaultdict(list)
for path in sys.argv[1:]:
    for row in csv.DictReader(open(path)):
        samples[(row["workload"], row["cache"], row["label"])].append(float(row["total_ms"]))
labels = ["main-gcc", "main-clang", "new-clang"]
print("| workload | cache | n | " + " | ".join(labels) + " |")
print("|---|---|---:|" + "---:|" * len(labels))
for workload, cache in sorted({k[:2] for k in samples}, key=lambda k: (k[1] != "miss", k[0])):
    cells = []
    for label in labels:
        v = samples[(workload, cache, label)]
        cells.append(f"{statistics.median(v):.1f} ({min(v):.1f}-{max(v):.1f})")
    print(f"| {workload} | {cache} | {len(samples[(workload, cache, labels[0])])} | " + " | ".join(cells) + " |")
