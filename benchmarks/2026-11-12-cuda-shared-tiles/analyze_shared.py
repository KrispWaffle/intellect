"""Score the tile recipes against the handwritten CUDA matmul tiles.

For each shape present in every pass, a variant's time is the mean of its
passes. The report gives the ratio recipe / tile over the shapes where the
recipe is legal: shared16 against tile16 and shared64 against tile64 on every
such shape, and each against the tile Default picks today, read from the
row's default_reason, on the shapes where Default picks that tile.

    python analyze_shared.py shared-pass1.csv shared-pass2.csv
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
# Every variant must have a time on each shape it is legal for.
LANES = {"scalar": 0, "tile16": 0, "tile64": 0, "shared16": 1, "shared32": 2, "shared64": 4}
for (family, b, m, k, n), samples in cases.items():
    for times, _ in samples:
        for name, lanes in LANES.items():
            legal = not lanes or (m % (16 * lanes) == 0 and n % (16 * lanes) == 0)
            if legal == math.isnan(times[name]):
                sys.exit(f"{name} on {family} b{b} {m}x{k}x{n}: "
                         f"{'missing though legal' if legal else 'measured though not legal'}")
print(f"{len(cases)} shapes in all {len(sys.argv) - 1} passes")
spread = max(abs(a[0][name] / b[0][name] - 1) for a, b in
             ((v[0], v[1]) for v in cases.values()) for name in a[0] if not math.isnan(a[0][name]))
print(f"largest difference between the first two passes: {spread:.1%}")


def mean(key, name):
    return statistics.mean(sample[0][name] for sample in cases[key])


def report(title, recipe, tile, keys):
    ratios = sorted((mean(k, recipe) / mean(k, tile), k) for k in keys if not math.isnan(mean(k, recipe)))
    if not ratios:
        print(f"{title}: no shape")
        return
    values = [r for r, _ in ratios]
    slower = [(r, k) for r, k in ratios if r > 1.02]
    print(f"{title}: n={len(values)} median {statistics.median(values):.2f} "
          f"min {values[0]:.2f} max {values[-1]:.2f}; more than 2% slower: {len(slower)}")
    for r, k in ratios[-3:][::-1]:
        print(f"    slowest {k}: {mean(k, recipe):.4f} ms against {mean(k, tile):.4f}, {r:.2f}")
    r, k = ratios[0]
    print(f"    fastest {k}: {mean(k, recipe):.4f} ms against {mean(k, tile):.4f}, {r:.2f}")


report("shared16 / tile16, every legal shape", "shared16", "tile16", cases)
report("shared64 / tile64, every legal shape", "shared64", "tile64", cases)
for tile, recipe in (("tile16", "shared16"), ("tile64", "shared64")):
    report(f"{recipe} / {tile} where Default picks {tile}", recipe, tile,
           [k for k in cases if cases[k][0][1] == tile])
