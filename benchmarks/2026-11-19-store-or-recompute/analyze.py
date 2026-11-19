"""Scores store rules against the reread sweeps.

Usage: python analyze.py RESULTS...
"""
import collections
import itertools
import math
import re
import sys

INF = float("inf")
KINDS = {
    "scale": {"arithmetic": 1},
    "relu": {"extreme": 1},
    "mul": {"load": 1, "arithmetic": 1},
    "fma": {"load": 1, "arithmetic": 2},
    "div": {"load": 1, "arithmetic": 1, "divide": 1},
    "sqrt": {"arithmetic": 2, "divide": 1},
    "poly": {"load": 1, "arithmetic": 6},
    "rational": {"load": 1, "arithmetic": 4, "divide": 1},
    "exp": {"math": 1},
    "expu": {"load": 1, "arithmetic": 1, "math": 1},
    "tanhu": {"load": 1, "arithmetic": 1, "math": 1},
    "gelu": {"load": 1, "arithmetic": 4, "math": 1},
    "sigmoid": {"math": 1, "divide": 2, "select": 2, "arithmetic": 3},
    "silu": {"load": 1, "math": 1, "divide": 2, "select": 2, "arithmetic": 4},
}
CPU = {"load": 1, "arithmetic": 1, "select": 2, "extreme": 4, "divide": 2, "math": INF}
CUDA = {"load": 0, "arithmetic": 0, "select": 0, "extreme": 0, "divide": INF, "math": 0}
LINE = re.compile(r"(\S+) (\S+) (\S+) (\d+) (\d+)(?: x (\d+))? fused ([\d.]+) stored ([\d.]+)")


def cost(device, kind):
    table = CUDA if device == "cuda" else CPU
    return sum(table[op] * count for op, count in KINDS[kind].items())


def main_rule(device, kind):
    if device == "wgsl":
        return True
    if device == "cuda":
        return False
    return "math" in KINDS[kind]


def score(rows, stores):
    ratios = [(stored if stores(kind, n) else fused) / min(fused, stored) for kind, n, fused, stored in rows]
    mean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    return mean, max(ratios), sum(r > 1.05 for r in ratios)


Sweep = collections.namedtuple("Sweep", "backends schedules kinds outputs terms positions")
BOTH = ("baseline", "default")
SWEEPS = {
    "results-reread.txt": Sweep(("c", "llvm", "cuda", "wgsl"), BOTH,
                                ("scale", "relu", "mul", "fma", "div", "sqrt", "silu", "exp"),
                                (2, 16, 256, 2048), (64, 1024, 8192), (None,)),
    "results-reread-cuda.txt": Sweep(("cuda",), BOTH,
                                     ("exp", "expu", "tanhu", "sigmoid", "silu", "gelu", "poly", "rational",
                                      "div", "sqrt", "mul"),
                                     (16, 256, 2048), (256, 1024, 8192), (None,)),
    "results-reread-conv.txt": Sweep(("c", "llvm", "cuda", "wgsl"), BOTH,
                                     ("scale", "mul", "div", "sqrt", "relu", "silu", "exp"),
                                     (2, 16, 128), (64, 320), (1024, 4096)),
}


def main():
    rows = collections.defaultdict(list)
    for path in sys.argv[1:]:
        cases = collections.Counter()
        for line in open(path):
            if line.startswith("failed") or "what()" in line:
                sys.exit(f"{path}: a sweep case did not run: {line.strip()}")
            m = LINE.match(line)
            if not m:
                continue
            device, schedule, kind, n, k, j, fused, stored = m.groups()
            cases[(device, schedule, kind, int(n), int(k), int(j) if j else None)] += 1
            if schedule == "baseline" and device != "wgsl" and line.rstrip().endswith("bits differ"):
                sys.exit(f"{path}: Baseline plans must agree bit for bit: {line.strip()}")
            rows[(device, schedule, "conv" if j else "vector")].append((kind, int(n), float(fused), float(stored)))
        expected = set(itertools.product(*SWEEPS[path.split("/")[-1]]))
        if set(cases) != expected or any(count != 1 for count in cases.values()):
            sys.exit(f"{path}: the rows are not the sweep's cases once each")
    for key in sorted(rows):
        device = key[0]
        print(" ".join(key), f"({len(rows[key])} rows)")
        rules = [("main", lambda kind, n: main_rule(device, kind))]
        for t in (4, 2, 8, 16, 64):
            name = "planner" if t == 4 else f"T={t}"
            rules.append((name, lambda kind, n, t=t: (n - 1) * cost(device, kind) >= t))
        rules.append(("never", lambda kind, n: False))
        for name, stores in rules:
            mean, worst, slower = score(rows[key], stores)
            print(f"  {name:8} mean {mean:.3f} worst {worst:.2f} slower>5% {slower}")


if __name__ == "__main__":
    main()
