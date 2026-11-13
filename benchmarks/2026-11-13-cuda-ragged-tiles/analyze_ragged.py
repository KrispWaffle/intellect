"""Score the padded tile recipes against the handwritten CUDA matmul tiles.

For each shape present in every pass, a variant's time is the mean of its
passes. The report gives the ratio recipe / tile, shared16 against tile16 and
shared64 against tile64: over every shape, by which of M and N the tile does
not divide, by family, and on the shapes where Default picks that tile, read
from the row's default_reason. A shape that several families list counts once.

    python analyze_ragged.py ragged-pass1.csv ragged-pass2.csv
"""
import csv, math, statistics, sys
from collections import defaultdict

rows = defaultdict(list)
families = defaultdict(set)
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            flat = r["family"].endswith("2d")
            key = (flat, int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            reason = r["default_reason"]
            default = "tile64" if "64x64" in reason else "tile16" if "16x16" in reason else "scalar"
            rows[key].append((path, {k[:-3]: float(v) for k, v in r.items() if k.endswith("_ms")}, default))
            families[key].add(r["family"])
passes = len(sys.argv) - 1
# One row per pass, whichever families list the shape.
cases = {}
for key, samples in rows.items():
    by_pass = {path: (times, default) for path, times, default in samples}
    if len(by_pass) == passes:
        cases[key] = list(by_pass.values())
VARIANTS = ("scalar", "tile16", "tile64", "shared16", "shared64")
for key, samples in cases.items():
    for times, _ in samples:
        for name in VARIANTS:
            if math.isnan(times[name]):
                sys.exit(f"{name} has no time on {key}")
print(f"{len(cases)} shapes in all {passes} passes")
if passes > 1:
    spread = max(abs(v[0][0][name] / v[1][0][name] - 1) for v in cases.values() for name in VARIANTS)
    print(f"largest difference between the first two passes: {spread:.1%}")


def mean(key, name):
    return statistics.mean(sample[0][name] for sample in cases[key])


def text(key):
    flat, b, m, k, n = key
    return f"{m}x{k}x{n}" if flat else f"{b}x{m}x{k}x{n}"


def report(title, recipe, tile, keys):
    ratios = sorted((mean(k, recipe) / mean(k, tile), k) for k in keys)
    if not ratios:
        return
    values = [r for r, _ in ratios]
    slower = [(r, k) for r, k in ratios if r > 1.02]
    print(f"  {title}: n={len(values)} median {statistics.median(values):.2f} "
          f"range {values[0]:.2f} to {values[-1]:.2f}; more than 2% slower: {len(slower)}")
    for r, k in slower[::-1]:
        print(f"      {text(k)}: {mean(k, recipe):.4f} ms against {mean(k, tile):.4f}, {r:.2f}")


def ragged(key, edge):
    _, _, m, _, n = key
    return {(False, False): "neither", (True, False): "M only", (False, True): "N only",
            (True, True): "M and N"}[(m % edge != 0, n % edge != 0)]


GROUPS = {"small": ("small", "small-2d"), "edges": ("m-2d", "n-2d", "both-2d"), "large": ("large-2d",),
          "batched": ("qk", "pv", "batched"), "cited": ("cited", "cited-2d"), "chunks": ("chunks-2d",)}
for tile, recipe, edge in (("tile16", "shared16", 16), ("tile64", "shared64", 64)):
    print(f"{recipe} / {tile}")
    report("every shape", recipe, tile, cases)
    report(f"where Default picks {tile}", recipe, tile, [k for k in cases if cases[k][0][1] == tile])
    for kind in ("M only", "N only", "M and N", "neither"):
        report(f"the tile does not divide {kind}", recipe, tile, [k for k in cases if ragged(k, edge) == kind])
    for group, names in GROUPS.items():
        report(f"{group} shapes", recipe, tile, [k for k in cases if families[k] & set(names)])
    for kind in ("2D", "batched"):
        report(f"{kind} operands", recipe, tile, [k for k in cases if k[0] == (kind == "2D")])
print("ms, the means of the passes:")
print("  shape | scalar | tile16 | tile64 | shared16 | shared64")
for key in sorted(cases, key=lambda k: (not k[0], k[1] * k[2] * k[3] * k[4])):
    if families[key] & {"cited", "cited-2d", "large-2d"}:
        print(f"  {text(key)} | " + " | ".join(f"{mean(key, name):.4f}" for name in VARIANTS))
