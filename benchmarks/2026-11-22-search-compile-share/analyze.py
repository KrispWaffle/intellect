"""Tables for README.md from results.csv and jobs.csv.

    python3 analyze.py

Shares are of the time spent searching (search_ms, the searches' own wall
time). compile is Kernel::compile of the trial plans and of the requested
kernel; inputs is the compiles and runs of the stages that feed a stage's
search (search_program's producers); other is the rest of search_ms (moves,
encoding, the search loop). Each cell gives pass 1 / pass 2.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

here = Path(__file__).parent


def shares():
    rows = defaultdict(list)
    with open(here / "results.csv") as f:
        for r in csv.DictReader(f):
            rows[(r["case"], r["backend"], r["run"])].append(r)
    print("| Case | Backend | JIT cache | Search s | Compile | Checks | Timing | Inputs | Other | Plans |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for case in ("matmul", "transformer"):
        for backend in ("c-gcc", "c-clang", "llvm", "cuda"):
            for run in ("cold", "none", "warm"):
                passes = rows.get((case, backend, run), [])
                if not passes:
                    continue
                def cell(key, share=True):
                    out = []
                    for r in passes:
                        total = float(r["search_ms"])
                        value = float(r[key])
                        out.append(f"{100 * value / total:.0f}%" if share else f"{value / 1000:.1f}")
                    return " / ".join(out)
                def other():
                    out = []
                    for r in passes:
                        total = float(r["search_ms"])
                        known = sum(float(r[k]) for k in ("compile_ms", "render_ms", "check_ms", "timing_ms", "inputs_ms"))
                        out.append(f"{100 * (total - known) / total:.0f}%")
                    return " / ".join(out)
                plans = " / ".join(r["measured"] for r in passes)
                print(f"| {case} | {backend} | {run} | {cell('search_ms', False)} | {cell('compile_ms')} | "
                      f"{cell('check_ms')} | {cell('timing_ms')} | {cell('inputs_ms')} | {other()} | {plans} |")


def jobs():
    path = here / "jobs.csv"
    if not path.exists():
        return
    rows = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["case"], r["backend"], r["jobs"])].append(r)
    print()
    print("| Case | Backend | 1 job s, median (range) | 4 jobs s, median (range) | Speedup | Plans measured, 1 / 4 jobs |")
    print("|---|---|---:|---:|---:|---|")
    for case in ("matmul", "transformer"):
        for backend in ("c-gcc", "c-clang", "llvm"):
            one, four = rows.get((case, backend, "1"), []), rows.get((case, backend, "4"), [])
            if not one or not four:
                continue
            def summary(rs):
                s = sorted(float(r["seconds"]) for r in rs)
                return statistics.median(s), s[0], s[-1]
            a, b = summary(one), summary(four)
            plans = lambda rs: ",".join(sorted({r["measured"] for r in rs}))
            print(f"| {case} | {backend} | {a[0]:.2f} ({a[1]:.2f} to {a[2]:.2f}) | {b[0]:.2f} ({b[1]:.2f} to {b[2]:.2f}) | "
                  f"{a[0] / b[0]:.2f}x | {plans(one)} / {plans(four)} |")


shares()
jobs()
