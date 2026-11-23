"""Summarizes times.csv against Default.

  python3 analyze.py <work-dir>

For each device and program: Default's runs, whose median in each pass is
Default's time for that pass; each variant's two passes; and the
least-squares slope of step time against stage count over all variants. A
configuration's spread is the difference between its two passes. A variant
beats Default when the mean of its passes is below the mean of Default's by
more than the larger of the two spreads.
"""
import collections
import csv
import os
import statistics
import sys

work = sys.argv[1]
times = collections.defaultdict(lambda: collections.defaultdict(dict))
default = collections.defaultdict(lambda: collections.defaultdict(list))
stages = {}
with open(os.path.join(work, "times.csv")) as f:
    for r in csv.DictReader(f):
        key = (r["device"], r["program"])
        ms = float(r["step_ms"])
        stages[key + (r["variant"],)] = int(r["stages"])
        if r["variant"] == "default":
            default[key][r["pass"]].append(ms)
        else:
            times[key][r["variant"]][r["pass"]] = ms

for key in sorted(default):
    passes = [statistics.median(runs) for _, runs in sorted(default[key].items())]
    runs = [ms for _, pass_runs in sorted(default[key].items()) for ms in pass_runs]
    default_ms = statistics.mean(passes)
    spread = max(passes) - min(passes)
    base = stages[key + ("default",)]
    print(f"\n{key[0]} {key[1]}: Default {base} stages, passes "
          + " / ".join(f"{p:.4f}" for p in passes)
          + f" ms (spread {spread:.4f}), {len(runs)} runs {min(runs):.4f}-{max(runs):.4f}")
    rows = []
    for name, variant_passes in times[key].items():
        if len(variant_passes) != 2:
            print(f"  {name}: {len(variant_passes)} passes, skipped")
            continue
        a, b = variant_passes.values()
        gain = default_ms - (a + b) / 2
        beats = gain > max(spread, abs(a - b))
        rows.append((gain, name, stages[key + (name,)], a, b, beats))
    rows.sort(reverse=True)
    xs = [r[2] for r in rows] + [base] * len(runs)
    ys = [(r[3] + r[4]) / 2 for r in rows] + runs
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
    print(f"  slope {slope * 1000:.2f} us per stage over {len(rows)} variants, "
          f"stages {min(xs)}-{max(xs)}")
    print(f"  beat Default: {sum(r[5] for r in rows)}")
    print("  variant, stages, pass 1, pass 2, gain ms, beats")
    shown = rows[:15] + rows[-5:] if len(rows) > 20 else rows
    shown += [r for r in rows if r[1].startswith(("saving", "off")) and r not in shown]
    for gain, name, n, a, b, beats in shown:
        print(f"  {name}, {n}, {a:.4f}, {b:.4f}, {gain:+.4f}, {'yes' if beats else 'no'}")
    print("  beats: " + " ".join(r[1] for r in rows if r[5]))

confirmations = os.path.join(work, "confirm.csv")
if os.path.exists(confirmations):
    blocks = []
    with open(confirmations) as f:
        for r in csv.DictReader(f):
            key = (r["device"], r["program"], r["variant"])
            if not blocks or blocks[-1][0] != key or r["round"] == "0":
                blocks.append((key, []))
            blocks[-1][1].append((float(r["default_ms"]), float(r["variant_ms"])))
    print("\nConfirmation: each variant alternated with Default 10 times in one hold. It is")
    print("confirmed when it was faster in at least 9 of the 10 rounds and its median gain")
    print("exceeds Default's two-pass spread above. A variant named twice was confirmed again.")
    print("device, program, variant, Default median, variant median, gain %, rounds faster, confirmed")
    for (device, kind, name), runs in blocks:
        if len(runs) != 10:
            print(f"{device}, {kind}, {name}: {len(runs)} rounds, not 10, skipped")
            continue
        d = statistics.median(a for a, _ in runs)
        v = statistics.median(b for _, b in runs)
        faster = sum(b < a for a, b in runs)
        dp = [statistics.median(ms) for _, ms in sorted(default[(device, kind)].items())]
        confirmed = faster >= 9 and d - v > max(dp) - min(dp)
        print(f"{device}, {kind}, {name}, {d:.4f}, {v:.4f}, {100 * (d - v) / d:+.1f}, "
              f"{faster}/{len(runs)}, {'yes' if confirmed else 'no'}")
