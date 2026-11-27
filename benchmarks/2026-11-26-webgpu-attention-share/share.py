"""share.py STAGES.csv: totals the per-stage GPU times that stage-times.patch
records (one row per stage: entry, class, op, calls, total ms, mean us, min us)
by kernel and attention class. Times are per call of the kernel, from each
stage's minimum (min) and its mean (mean)."""
import collections, csv, re, sys
rows = list(csv.reader(open(sys.argv[1])))
kern = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0, 0]))
calls = {}
for r in rows:
    entry, cls, op = r[0], r[1].lstrip('/ ').strip(), r[2]
    n, mean, best = int(r[3]), float(r[5]), float(r[6])
    k = re.sub(r'_stage_\d+.*$', '', entry)
    calls[k] = max(calls.get(k, 0), n)
    c = cls if cls.startswith(('stored', 'fused')) else 'other'
    e = kern[k][c]; e[0] += best; e[1] += mean; e[2] += 1
for k, classes in kern.items():
    tot = sum(v[0] for v in classes.values()), sum(v[1] for v in classes.values())
    print(f"== {k}: {calls[k]} calls, {tot[0]/1e3:.3f} ms (min) {tot[1]/1e3:.3f} ms (mean) per call")
    for c, (b, m, s) in sorted(classes.items(), key=lambda x: -x[1][1]):
        print(f"  {c:52s} {s:4d} stages {b/1e3:8.3f} ms min {m/1e3:8.3f} ms mean {100*m/tot[1]:5.1f}%")
