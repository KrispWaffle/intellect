"""Per-stage GPU medians of kernel_analysis's Default path, main against each variant.

Usage: python3 ka_table.py STAGES_DIR [VARIANT,VARIANT,...]
Reads ka_<case>.<variant>.pass<n>.err (kernel_analysis output under profile),
and the suite's kernels results from suite_kernels.<variant>.pass<n>.err.
"""
import pathlib, re, sys

d = pathlib.Path(sys.argv[1])

def default_stages(path):
    text = path.read_text(errors="replace")
    m = re.search(r"=== \S+ / default / CUDA ===(.*?)(?:=== |\Z)", text, re.S)
    section = m.group(1)
    stages = re.findall(r"^\s+(\d+) (\S+) launch=\S+ median=([0-9.]+)", section, re.M)
    gpu = re.findall(r"GPU execution ms: min=\S+ median=([0-9.]+)", section)
    return {f"{k} {op}": float(v) for k, op, v in stages}, [float(g) for g in gpu]

VARIANTS = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("fmax", "constmul", "recipmul", "divmul")
print("| case | pass | stage | main ms | " + " | ".join(f"{v} / main" for v in VARIANTS) + " |")
print("|---|---:|---|---:|" + "---:|" * len(VARIANTS))
for case in sorted({p.name.split(".")[0] for p in d.glob("ka_*.main.pass*.err")}):
    for pass_ in (1, 2):
        try:
            runs = {v: default_stages(d / f"{case}.{v}.pass{pass_}.err") for v in ("main",) + VARIANTS}
        except FileNotFoundError:
            continue
        main = runs["main"][0]
        for stage, t in sorted(main.items(), key=lambda kv: -kv[1]):
            cells = [f"{runs[v][0].get(stage, float('nan')) / t:.3f}" for v in VARIANTS]
            print(f"| {case} | {pass_} | {stage} | {t:.4f} | " + " | ".join(cells) + " |")
        g = {v: runs[v][1][0] for v in runs}
        print(f"| {case} | {pass_} | whole call (host-call GPU median) | {g['main']:.4f} | "
              + " | ".join(f"{g[v] / g['main']:.3f}" for v in VARIANTS) + " |")
print()
print("| suite kernels result | pass | main | " + " | ".join(f"{v} / main" for v in VARIANTS) + " |")
print("|---|---:|---:|" + "---:|" * len(VARIANTS))
for pass_ in (1, 2):
    res = {}
    for v in ("main",) + VARIANTS:
        p = d / f"suite_kernels.{v}.pass{pass_}.err"
        if p.exists():
            res[v] = {m.group(1): float(m.group(2)) for m in re.finditer(r"^result (\S+) \S+ ([0-9.]+)", p.read_text(), re.M)}
    if len(res) < 1 + len(VARIANTS):
        continue
    for name, value in res["main"].items():
        print(f"| {name} | {pass_} | {value:g} | " + " | ".join(f"{res[v][name] / value:.3f}" for v in VARIANTS) + " |")
