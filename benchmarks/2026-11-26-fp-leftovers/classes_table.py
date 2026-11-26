"""Compare a variant that changes the plan with main, by stage class.

Usage: python3 classes_table.py STAGES_DIR VARIANT [MIN_SHARE]
For a variant whose plans have other stages than main's (normrecip changes the
graph), stages cannot be matched one by one. This sums every stage's GPU time
by class (operation and shape, as in stages_table.py) and prints, per program
and pass, the total and each class taking at least MIN_SHARE (default 1%) of
main's or the variant's stage time.
"""
import collections, csv, pathlib, re, sys

d, variant = pathlib.Path(sys.argv[1]), sys.argv[2]
min_share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01

def classes(path):
    sums = collections.defaultdict(float)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["kind"] == "stage" and r["total_ms"]:
                sums[re.sub(r"^kernel_stage_\d+_", "", r["kernel"])] += float(r["total_ms"])
    return sums

print(f"| program | pass | all stages main -> {variant} ms | ratio | classes (share of main): {variant} / main |")
print("|---|---:|---:|---:|---|")
for program in sorted({p.name.split(".")[0] for p in d.glob("*.main.pass*.csv")}):
    for pass_ in (1, 2):
        mp, vp = d / f"{program}.main.pass{pass_}.csv", d / f"{program}.{variant}.pass{pass_}.csv"
        if not mp.exists() or not vp.exists():
            continue
        m, v = classes(mp), classes(vp)
        tm, tv = sum(m.values()), sum(v.values())
        shown = []
        for name in sorted(set(m) | set(v), key=lambda n: -max(m.get(n, 0), v.get(n, 0))):
            a, b = m.get(name, 0.0), v.get(name, 0.0)
            if max(a / tm, b / tv) >= min_share and abs(b - a) >= 0.02 * max(a, b):
                shown.append(f"{name} ({a / tm:.1%}): " + (f"{b / a:.3f}" if a else "new"))
        print(f"| {program} | {pass_} | {tm:.2f} -> {tv:.2f} | {tv / tm:.4f} | {'; '.join(shown) or '-'} |")
