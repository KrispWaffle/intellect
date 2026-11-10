"""Evaluate batched CUDA matmul tile rules against sweep runs.

A tiled case is slower in a run when it takes more than 1/0.95 of scalar's
time. The report counts cases slower in any run and cases slower in every run,
since one disturbed run can invent a loss and requiring all runs can hide one.
Times use the per-variant median across runs.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

runs = sys.argv[1:]
rows = defaultdict(list)
for path in runs:
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["family"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            rows[key].append({v: float(r[f"{v}_ms"]) for v in ("scalar", "tile16", "tile64")})

cases = {k: v for k, v in rows.items() if len(v) == len(runs)}
print(f"{len(cases)} cases present in all {len(runs)} runs")


def blocks(b, m, n, t):
    return b * math.ceil(m / t) * math.ceil(n / t)


def rule_main2d(b, m, k, n):
    if m < 16 or n < 16 or k < 128 or b * m * n * k < (1 << 27):
        return "scalar"
    return "tile64" if blocks(b, m, n, 64) >= 32 else "tile16"


def rule_work(threshold, kmin=0, mn=16):
    def rule(b, m, k, n):
        if m < mn or n < mn or k < kmin or b * m * n * k < threshold:
            return "scalar"
        return "tile64" if blocks(b, m, n, 64) >= 32 else "tile16"
    return rule


def evaluate(name, rule, verbose=False):
    any_run, every_run, faster, total_before, total_after = [], 0, 0, 0.0, 0.0
    for key, samples in sorted(cases.items()):
        fam, b, m, k, n = key
        choice = rule(b, m, k, n)
        before = statistics.median(s["scalar"] for s in samples)
        after = statistics.median(s[choice] for s in samples)
        total_before += before
        total_after += after
        if choice == "scalar":
            continue
        ratios = [s["scalar"] / s[choice] for s in samples]
        if any(r < 0.95 for r in ratios):
            any_run.append((key, choice, ratios))
            every_run += all(r < 0.95 for r in ratios)
        elif all(r > 1.05 for r in ratios):
            faster += 1
    print(f"{name:32s} faster-in-every-run={faster:3d} slower-in-any-run={len(any_run):3d} "
          f"slower-in-every-run={every_run:3d} sum {total_before:8.3f} -> {total_after:8.3f} ms")
    if verbose:
        for key, choice, ratios in any_run:
            print("   slower", key, choice, " ".join(f"{r:.2f}" for r in ratios))


def best_variant_table():
    print("\nper-case speedups (min over runs) t16 t64:")
    for key, samples in sorted(cases.items(), key=lambda kv: (kv[0][1] * kv[0][2] * kv[0][3] * kv[0][4])):
        fam, b, m, k, n = key
        t16 = min(s["scalar"] / s["tile16"] for s in samples)
        t64 = min(s["scalar"] / s["tile64"] for s in samples)
        t16x = max(s["scalar"] / s["tile16"] for s in samples)
        t64x = max(s["scalar"] / s["tile64"] for s in samples)
        work = b * m * n * k
        print(f"{fam:9s} b{b:<3d} {m:5d}x{k:5d}x{n:5d} work=2^{math.log2(work):5.1f} "
              f"blk64={blocks(b, m, n, 64):5d} scalar={statistics.median(s['scalar'] for s in samples):.4f} "
              f"t16 {t16:.2f}-{t16x:.2f} t64 {t64:.2f}-{t64x:.2f}")


if __name__ == "__main__":
    evaluate("scalar always", lambda *a: "scalar")
    evaluate("2D rule incl. batches", rule_main2d, True)
    for e in (18, 19, 20, 21, 22, 23, 24, 25, 26, 27):
        evaluate(f"work >= 2^{e}", rule_work(1 << e), True)
    best_variant_table()
