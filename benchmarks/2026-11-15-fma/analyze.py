"""Prints the FMA sweep's tables from the pass CSVs next to this file.

For each backend, thread count and case: today's time, FMA's time against
today and against the same ISA without contraction (CPU), both passes' ratios,
the share of outputs FMA changed, and the float64 errors where measured.
"""
import csv
import pathlib
import statistics

HERE = pathlib.Path(__file__).parent


def rows(prefix):
    passes = sorted(HERE.glob(f"{prefix}-pass*.csv"))
    out = {}
    for path in passes:
        for row in csv.DictReader(path.open()):
            out.setdefault((row["backend"], row["case"]), []).append(row)
    return len(passes), out


def ratio(rows_, column):
    values = [float(r[column]) for r in rows_]
    return f"{statistics.mean(values):.3f} ({'/'.join(f'{v:.3f}' for v in values)})"


def table(prefix, title, cpu):
    count, data = rows(prefix)
    if not count:
        return
    print(f"\n## {title} ({count} passes)\n")
    head = ["backend", "case", "today ms", "fma/today"]
    if cpu:
        head += ["native/today", "fma/native"]
    head += ["changed", "max err today", "max err fma", "other CPUs"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for (backend, case), rs in data.items():
        if len(rs) != count:
            raise SystemExit(f"{backend} {case}: {len(rs)} of {count} passes")
        cells = [backend, case, f"{statistics.mean(float(r['today_ms']) for r in rs):.4g}",
                 ratio(rs, "fma_over_today")]
        if cpu:
            cells += [ratio(rs, "native_over_today"), ratio(rs, "fma_over_native")]
        r = rs[0]
        cells += [f"{int(r['changed']) / int(r['outputs']):.0%}", r["today_max_err"], r["fma_max_err"],
                  "/".join(x["other_cpus"] for x in rs)]
        print("| " + " | ".join(cells) + " |")


table("cpu16", "CPU, 16 threads", True)
table("cpu1", "CPU, 1 thread", True)
table("cuda", "CUDA", False)
