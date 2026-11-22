"""Each variant's median over baseline's, per case, backend and threads.

  python3 analyze.py cpu16-pass1.csv cpu16-pass2.csv cpu1-pass1.csv cpu1-pass2.csv

Prints the mean of the passes' ratios with each pass's in parentheses, the
baseline time in ms, and the most CPU time other processes used during a row
(other_cpus, in cores). Below 1 is faster than baseline.
"""
import csv
import sys
from collections import defaultdict

rows = defaultdict(dict)
other = defaultdict(float)
variants = []
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        key = (r["threads"], r["case"], r["backend"])
        rows[key].setdefault(r["variant"], []).append(float(r["median_ms"]))
        other[key] = max(other[key], float(r["other_cpus"]))
        if r["variant"] not in variants:
            variants.append(r["variant"])
shown = [v for v in variants if v != "baseline"]
print("| threads | case | backend | baseline ms | " + " | ".join(shown) + " | other cpus |")
print("|---:|---|---|---:|" + "---:|" * len(shown) + "---:|")
for key in sorted(rows, key=lambda k: (-int(k[0]), k[1], k[2])):
    base = rows[key]["baseline"]
    cells = []
    for v in shown:
        ratios = [t / b for t, b in zip(rows[key][v], base)]
        mean = sum(ratios) / len(ratios)
        cells.append(f"{mean:.2f} ({'/'.join(f'{x:.2f}' for x in ratios)})")
    print(f"| {key[0]} | {key[1]} | {key[2]} | {sum(base) / len(base):.3f} | " + " | ".join(cells) +
          f" | {other[key]:.1f} |")
