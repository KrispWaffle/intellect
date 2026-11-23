"""Usage: python3 summarize.py STAGES_CSV..."""
import collections
import csv
import statistics
import sys

times = collections.defaultdict(list)
for path in sys.argv[1:]:
    for row in csv.reader(open(path)):
        if len(row) == 4 and row[0] != "label":
            times[(row[0], row[1])].append(float(row[3]))
compilers = sorted({label.split("-", 1)[1] for label, _ in times})
workloads = list(dict.fromkeys(w for _, w in times))
print(f"{'workload':24}" + "".join(f"{'base ' + c:>22}{'own ' + c:>22}{'base/own':>9}" for c in compilers))
for w in workloads:
    line = f"{w:24}"
    for c in compilers:
        base, own = (statistics.median(times[(f"{b}-{c}", w)]) for b in ("base", "own"))
        line += f"{base:22.0f}{own:22.0f}{base / own:9.2f}"
    print(line)
