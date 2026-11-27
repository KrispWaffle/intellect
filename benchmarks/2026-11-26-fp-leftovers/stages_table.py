"""Compare per-stage CUDA GPU times of each variant with main, in Programs.

Usage: python3 stages_table.py STAGES_DIR AFFECTED_TXT [MIN_SHARE]
Reads <program>.<variant>.pass<n>.csv (profile with forced stage timing).
A stage class is a stage's operation and shape, such as mul_1x960: the
SmolLM2 decode step runs one per norm. For each program, variant and pass it
prints the time of all stages and its ratio (which also carries the noise of
the stages the variant leaves alone), the change of the stages the variant
changes as a share of all, and each changed class taking at least MIN_SHARE (default 1%)
of all stage time, with its variant / main ratio.
"""
import collections, csv, pathlib, re, sys

d = pathlib.Path(sys.argv[1])
min_share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
affected = collections.defaultdict(set)
for line in open(sys.argv[2]):
    program, variant, kid, name = line.split()
    affected[program, variant].add((kid, name))

def stages(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["kind"] == "stage" and r["total_ms"]:
                rows[r["kernel_id"], r["kernel"]] = float(r["total_ms"])
    return rows

def stage_class(name):
    return re.sub(r"^kernel_stage_\d+_", "", name)

print("| program | variant | pass | all stages ms (main) | all stages variant / main | changed stages main -> variant ms | changed stages' change / all stages | class (share of all): variant / main |")
print("|---|---|---:|---:|---:|---:|---:|---|")
programs = sorted({p.name.split(".")[0] for p in d.glob("*.main.pass*.csv")})
for program in programs:
    variants = sorted({v for p, v in affected if p == program})
    for variant in variants:
        for pass_ in (1, 2):
            mp, vp = d / f"{program}.main.pass{pass_}.csv", d / f"{program}.{variant}.pass{pass_}.csv"
            if not mp.exists() or not vp.exists():
                continue
            m, v = stages(mp), stages(vp)
            total = sum(m.values())
            if not total:
                continue
            keys = [k for k in affected[program, variant] if k in m and k in v]
            am, av = sum(m[k] for k in keys), sum(v[k] for k in keys)
            classes = collections.defaultdict(lambda: [0.0, 0.0])
            for k in keys:
                c = classes[stage_class(k[1])]
                c[0] += m[k]
                c[1] += v[k]
            shown = [f"{name} ({a / total:.1%}): {b / a:.3f}"
                     for name, (a, b) in sorted(classes.items(), key=lambda kv: -kv[1][0])
                     if a >= min_share * total]
            print(f"| {program} | {variant} | {pass_} | {total:.2f} | {sum(v.values()) / total:.4f} | {am:.2f} -> {av:.2f} | "
                  f"{(av - am) / total:+.2%} | {'; '.join(shown) or '-'} |")
