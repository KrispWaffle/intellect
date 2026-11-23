"""Medians and ranges per configuration of sweep.csv: python3 summarize.py sweep.csv"""
import csv
import statistics
import sys
from collections import defaultdict

rows = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    rows[(r["label"], r["compiler"], r["flags"], r["parts"])].append((float(r["wall_ms"]), float(r["cpu_ms"])))
print(f"{'workload':8} {'compiler':8} {'flags':42} {'parts':>5} {'n':>2} {'wall ms':>8} {'range':>17} {'cpu ms':>8}")
for (label, compiler, flags, parts), v in rows.items():
    wall = [w for w, _ in v]
    print(f"{label:8} {compiler:8} {flags:42} {parts:>5} {len(v):>2} {statistics.median(wall):8.1f}"
          f" {min(wall):8.1f}-{max(wall):<8.1f} {statistics.median(c for _, c in v):8.1f}")
