"""Score per-thread register blocks against the CUDA matmul tiles.

For each shape present in every pass, a variant's time is the median of its
passes. "default" is what select_schedule picks today, read from the row's
default_reason: scalar, tile16 or tile64. The report gives, per recipe, the
ratio recipe / default over the shapes where the recipe is legal, split by
what Default picks, and the shapes where a recipe beats Default by 5% in
every pass.
"""
import csv, math, statistics, sys
from collections import defaultdict

rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            reason = r["default_reason"]
            default = "tile64" if "64x64" in reason else "tile16" if "16x16" in reason else "scalar"
            rows[key].append(({k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")}, default))
cases = {k: v for k, v in rows.items() if len(v) == len(sys.argv) - 1}
print(f"{len(cases)} shapes in all {len(sys.argv) - 1} passes")
names = [n for n in next(iter(cases.values()))[0][0] if n.startswith("t") and "x" in n]
def med(key, v): return statistics.median(s[0][v] for s in cases[key])
for default in ("scalar", "tile16", "tile64"):
    keys = [k for k in cases if cases[k][0][1] == default]
    print(f"\nDefault picks {default}: {len(keys)} shapes")
    for recipe in names:
        legal = [k for k in keys if not math.isnan(med(k, recipe))]
        if not legal: continue
        ratios = sorted(med(k, recipe) / med(k, default) for k in legal)
        wins = sum(all(s[0][recipe] < 0.95 * s[0][default] for s in cases[k]) for k in legal)
        loses = sum(all(s[0][recipe] > 1.05 * s[0][default] for s in cases[k]) for k in legal)
        print(f"  {recipe:6s} n={len(legal):3d} ratio median {statistics.median(ratios):.2f} min {ratios[0]:.2f} max {ratios[-1]:.2f}; "
              f"faster by 5% in every pass: {wins}, slower: {loses}")
    # best recipe per shape vs default
    best = []
    for k in keys:
        legal = [r for r in names if not math.isnan(med(k, r))]
        if legal: best.append(min(med(k, r) for r in legal) / med(k, default))
    if best:
        best.sort()
        print(f"  best recipe per shape: n={len(best)} median {statistics.median(best):.2f} min {best[0]:.2f} max {best[-1]:.2f}; "
              f"beats default on {sum(b < 0.95 for b in best)}")
