"""Lists the plans that differ between two outputs of plans.cpp.

Usage: python compare_plans.py BEFORE AFTER [--full]
"""
import collections
import re
import sys


def read(path):
    plans = {}
    with open(path) as f:
        for line in f:
            key, backend, mode, plan = line.rstrip("\n").split("\t")
            plans[(key, backend, mode)] = plan
    return plans


def summary(plan):
    m = re.match(r"(\d+) stages, (\d+) scratch floats", plan)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def main():
    before, after = read(sys.argv[1]), read(sys.argv[2])
    if before.keys() != after.keys():
        sys.exit("the two dumps hold different plans")
    by_backend = collections.Counter()
    changed = 0
    for key in before:
        if before[key] == after[key]:
            continue
        changed += 1
        by_backend[key[1]] += 1
        (s0, f0), (s1, f1) = summary(before[key]), summary(after[key])
        print(f"{key[0]}\t{key[1]}\t{key[2]}\tstages {s0} -> {s1}\tscratch {f0} -> {f1}")
        if "--full" in sys.argv:
            print("  before: " + before[key])
            print("  after:  " + after[key])
    print(f"# {changed} of {len(before)} plans changed: " +
          ", ".join(f"{b} {n}" for b, n in sorted(by_backend.items())))


if __name__ == "__main__":
    main()
