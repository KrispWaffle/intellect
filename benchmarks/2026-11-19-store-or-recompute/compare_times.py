"""Compares time_plans.cpp outputs of two builds.

Usage: python compare_times.py PLAN_CHANGES BEFORE_FILES... -- AFTER_FILES...

PLAN_CHANGES is compare_plans.py's output. Each side may have several rounds;
a plan's time is the median of its rounds' medians. Prints one line per
changed plan: key, backend, schedule, stages and scratch floats before and
after, milliseconds before and after, before / after, and whether the output
bits are equal; then, per backend, the geometric mean of before / after and
the plans more than 10% faster or slower.
"""
import collections
import math
import statistics
import sys


def read_times(paths):
    rows = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                key = tuple(parts[:3])
                if parts[3].startswith("throws"):
                    rows[key] = {"throws": parts[3]}
                    continue
                row = rows.setdefault(key, {"ms": [], "hash": set()})
                row["ms"].append(float(parts[3]))
                row["hash"].add(parts[7])
    return rows


def main():
    split = sys.argv.index("--")
    changes = {}
    for line in open(sys.argv[1]):
        if line.startswith("#"):
            continue
        key, backend, mode, stages, scratch = line.rstrip("\n").split("\t")
        changes[(key, backend, mode)] = (stages.replace("stages ", ""), scratch.replace("scratch ", ""))
    before, after = read_times(sys.argv[2:split]), read_times(sys.argv[split + 1:])
    ratios = collections.defaultdict(list)
    for key, (stages, scratch) in changes.items():
        b, a = before.get(key), after.get(key)
        if not b or not a:
            continue
        head = "\t".join(key) + f"\tstages {stages}\tscratch {scratch}"
        if "throws" in b or "throws" in a:
            print(head + f"\tnot timed: {(b if 'throws' in b else a)['throws']}")
            continue
        mb, ma = statistics.median(b["ms"]), statistics.median(a["ms"])
        bits = "equal" if b["hash"] == a["hash"] and len(b["hash"]) == 1 else "DIFFER"
        if mb == 0 or ma == 0:
            print(head + f"\tempty output, not timed\tbits {bits}")
            continue
        ratio = mb / ma
        ratios[key[1]].append(ratio)
        print(head + f"\t{mb:.5f} -> {ma:.5f} ms\t{ratio:.2f}\tbits {bits}")
    for backend, values in sorted(ratios.items()):
        mean = math.exp(sum(math.log(r) for r in values) / len(values))
        faster = sum(r > 1.1 for r in values)
        slower = sum(r < 1 / 1.1 for r in values)
        print(f"# {backend}: {len(values)} plans, before / after geometric mean {mean:.3f}, "
              f"{faster} more than 10% faster, {slower} more than 10% slower, "
              f"range {min(values):.2f} to {max(values):.2f}")


if __name__ == "__main__":
    main()
