"""Summarizes threads_cut.cpp's passes.

Per stage, mode and cut: the median over every round of every pass of the
round's median call, in microseconds, and the range of those round medians.
`ns/unit` is the stage's one-thread back-to-back time over its work, the
cost of one work unit. `best` is the fastest cut; a cut whose range overlaps
the best's is within the runs' noise of it.
    python3 summarize.py pass1.csv pass2.csv
"""
import csv
import statistics
import sys

rows = []
for path in sys.argv[1:]:
    with open(path) as f:
        rows += list(csv.DictReader(f))
if not rows:
    sys.exit("summarize: no rows")
stages = list(dict.fromkeys(r["stage"] for r in rows))
cuts = list(dict.fromkeys(r["cut"] for r in rows))
print(f"{len(rows)} rows from {len(sys.argv) - 1} passes; each pass log names the CPUs other processes used")
for mode in ("b2b", "idle"):
    print(f"\n{mode}: median us (range of round medians)")
    print("stage | work | ns/unit | " + " | ".join(cuts) + " | best")
    for stage in stages:
        mine = [r for r in rows if r["stage"] == stage and r["mode"] == mode]
        if not mine:
            continue
        cells, medians = [], {}
        for cut in cuts:
            t = [float(r["median_us"]) for r in mine if r["cut"] == cut]
            if not t:
                cells.append("-")
                continue
            medians[cut] = (statistics.median(t), min(t), max(t))
            ranges = next(r["ranges"] for r in mine if r["cut"] == cut)
            cells.append(f"{medians[cut][0]:.1f} ({min(t):.1f}-{max(t):.1f}) r{ranges}")
        work = float(mine[0]["work"])
        one = [float(r["median_us"]) for r in rows if r["stage"] == stage and r["mode"] == "b2b" and r["cut"] == "none"]
        per_unit = statistics.median(one) * 1000 / work if one and work else float("nan")
        best = min(medians, key=lambda c: medians[c][0])
        print(f"{stage} | {work:.3g} | {per_unit:.3f} | " + " | ".join(cells) + f" | {best}")
