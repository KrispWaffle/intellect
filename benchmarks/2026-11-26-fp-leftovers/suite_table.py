"""The suite's own results under each variant, as users run them.

Usage: python3 suite_table.py SUITE_DIR
Reads <program>.<variant>.pass<n>.out (stages_run.sh suite). Each cell is the
variant's result over main's in that pass; above 1 is better for a
`higher` result (tok/s), below 1 for a `lower` one (ms).
"""
import pathlib, re, sys

d = pathlib.Path(sys.argv[1])
VARIANTS = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("fmax", "constmul", "recipmul", "divmul")

def results(path):
    return {m.group(1): (float(m.group(3)), m.group(2), m.group(4))
            for m in re.finditer(r"^result (\S+) (\S+) ([0-9.e+-]+) (\S+)", path.read_text(), re.M)}

print("| result | better | pass | main | " + " | ".join(f"{v} / main" for v in VARIANTS) + " |")
print("|---|---|---:|---:|" + "---:|" * len(VARIANTS))
for program in sorted({p.name.split(".")[0] for p in d.glob("*.main.pass*.out")}):
    passes = sorted({int(p.name.split(".pass")[1].split(".")[0]) for p in d.glob(f"{program}.main.pass*.out")})
    for pass_ in passes:
        runs = {}
        for v in ("main",) + VARIANTS:
            p = d / f"{program}.{v}.pass{pass_}.out"
            if p.exists():
                runs[v] = results(p)
        if "main" not in runs:
            continue
        for name, (value, unit, better) in runs["main"].items():
            cells = [f"{runs[v][name][0] / value:.3f}" if v in runs and name in runs[v] else "-"
                     for v in VARIANTS]
            print(f"| {name} ({unit}) | {better} | {pass_} | {value:g} | " + " | ".join(cells) + " |")
