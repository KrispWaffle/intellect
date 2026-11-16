"""Prints the README's tables from pass1.csv, pass2.csv and cublas-pass*.csv.

    python3 analyze.py
"""
import csv
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def rows(name):
    with open(name) as f:
        return {(r["case"], r["variant"]): r for r in csv.DictReader(f)}


passes = [rows("pass1.csv"), rows("pass2.csv")]
ceilings = [rows("cublas-pass1.csv"), rows("cublas-pass2.csv")]
cases = list(dict.fromkeys(case for case, _ in passes[0]))
variants = ["tf32", "tf32_copy", "half"]

print("| Case | today ms | " + " | ".join(f"{v}/today" for v in variants) + " |")
print("|---|---:|" + "---:|" * len(variants))
for case in cases:
    today = [float(p[(case, "today")]["ms"]) for p in passes]
    cells = [f"{sum(today) / 2:.4g} ({today[0]:.4g}/{today[1]:.4g})"]
    for v in variants:
        r = [float(p[(case, v)]["over_today"]) for p in passes]
        cells.append(f"{sum(r) / 2:.3f} ({r[0]:.3f}/{r[1]:.3f})")
    print(f"| {case} | " + " | ".join(cells) + " |")

print("\nTFLOP/s, mean of the two passes:\n")
names = ["today", "tf32", "half", "cublas_fp32", "cublas_tf32", "cublas_half"]
print("| Case | " + " | ".join(names) + " |")
print("|---|" + "---:|" * len(names))
for case in cases:
    cells = []
    for v in names:
        source = ceilings if v.startswith("cublas") else passes
        cells.append(f"{sum(float(p[(case, v)]['tflops']) for p in source) / 2:.2f}")
    print(f"| {case} | " + " | ".join(cells) + " |")

print("\nErrors against float64, pass 1 (the inputs and so the errors repeat in pass 2):\n")
print("| Case | Variant | changed | max abs | max rel | max abs / sum|a b| | mean abs |")
print("|---|---|---:|---:|---:|---:|---:|")
for case in cases:
    for v in ["today", "tf32", "half"]:
        r = passes[0][(case, v)]
        share = int(r["changed"]) / int(r["outputs"])
        print(f"| {case} | {v} | {share:.2%} | {r['max_abs_err']} | {r['max_rel_err']} | "
              f"{r['max_scaled_err']} | {r['mean_abs_err']} |")
for case in cases:
    for v in ["today", "tf32", "half", "tf32_copy"]:
        a, b = passes[0][(case, v)], passes[1][(case, v)]
        for key in ("changed", "max_abs_err", "max_scaled_err", "mean_abs_err"):
            if a[key] != b[key]:
                raise SystemExit(f"{case} {v}: {key} differs between passes")
