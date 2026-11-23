"""Each cut's total loss against the best cut per stage, from summary.txt:
python3 regret.py summary.txt. A stage's loss is its median minus the best
median of any cut, in us, summed over stages, per mode."""
import re
import sys

mode, cuts, total = None, [], {}
for line in open(sys.argv[1]):
    if line.startswith(("b2b", "idle")):
        mode = line.split(":")[0]
        continue
    if line.startswith("stage |"):
        cuts = [c.strip() for c in line.split("|")[3:-1]]
        continue
    cells = line.split("|")
    if mode and len(cells) == len(cuts) + 4:
        times = [float(re.match(r"\s*([\d.]+)", c).group(1)) for c in cells[3:-1]]
        for cut, t in zip(cuts, times):
            total[(mode, cut)] = total.get((mode, cut), 0) + t - min(times)
for m in ("b2b", "idle"):
    print(m, "  ".join(f"{c}: {total[(m, c)]:.1f}" for c in cuts))
