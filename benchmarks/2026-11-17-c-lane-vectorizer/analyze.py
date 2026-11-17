"""analyze.py CSV...: each compiler's with/without time ratios from
lane_vectorizer.cpp, by kind of kernel and by how its lanes L relate to its
last output axis N, then every kernel more than 3% slower with the attribute."""
import csv
import re
import statistics
import sys

rows = [r for path in sys.argv[1:] for r in csv.DictReader(open(path))]
groups = {}
for r in rows:
    kind = r["case"].split("_")[0]
    shape = re.search(r"_(\d+)x(\d+)x(\d+)$", r["case"])
    lanes = re.search(r"unroll\(0,(\d+)\)", r["plan"])
    if shape and lanes:
        n, L = int(shape.group(3)), int(lanes.group(1))
        kind += " L=N" if L == n else " L<N" if L < n else " L>N"
    groups.setdefault((r["compiler"], kind), []).append(float(r["with_over_without"]))
print(f"{'compiler':8} {'kernels':12} {'count':>5} {'min':>6} {'median':>6} {'max':>6}")
for (compiler, kind), ratios in sorted(groups.items()):
    ratios.sort()
    print(f"{compiler:8} {kind:12} {len(ratios):5} {ratios[0]:6.3f} "
          f"{statistics.median(ratios):6.3f} {ratios[-1]:6.3f}")
for r in rows:
    if float(r["with_over_without"]) > 1.03:
        print(f"slower {r['with_over_without']} {r['compiler']} {r['case']} {r['plan']} "
              f"{r['without_ms']} -> {r['with_ms']} ms, other CPUs {r['other_cpus']}")
