"""Score rules for when a CUDA reduction over trailing axes takes the
reduction tile instead of the tree, on this sweep and the RTX 5070's.

    python3 analyze.py pass1.csv pass2.csv [--rtx5070 ../2026-11-13-cuda-reduction-tile/tile-pass1.csv ../2026-11-13-cuda-reduction-tile/tile-pass2.csv]

A shape's time for a variant is the mean of its passes. Only ratios within a
shape of one machine are compared. A rule picks `r64x32`
(`reduction_tile(stage)`) or `tree` (the tree today's Default plans) for
each reduction where Default plans a tree; for each rule and machine the
report gives the shapes where its pick is more than 3% slower than the other
and the largest such loss, and the total time of its picks against always
the tree. Then every strided row: Default's tree against `local(0,32)`.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict


def load(paths):
    rows = defaultdict(list)
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r.get("set", "trailing"), r["op"], r["shape"], r["axes"])
                rows[key].append(r)
    cases = {}
    for key, rs in rows.items():
        # Eight shapes appear in two groups: every row of a shape counts.
        if len(rs) < len(paths) or len(rs) % len(paths):
            continue
        first = rs[0]
        times = {}
        for column in first:
            if column.endswith("_ms"):
                values = [float(r[column]) for r in rs]
                times[column[:-3]] = math.nan if any(math.isnan(v) for v in values) else statistics.mean(values)
        cases[key] = {"outputs": int(first["outputs"]), "terms": int(first["terms"]),
                      "tree_planned": first["default_plan"].startswith("group"), **times}
    return cases


args = sys.argv[1:]
split = args.index("--rtx5070") if "--rtx5070" in args else len(args)
machines = {"RTX 3060 Ti": load(args[:split])}
if split < len(args):
    machines["RTX 5070"] = load(args[split + 1:])
for name, cases in machines.items():
    print(f"{name}: {len(cases)} shapes in every pass")


def tile_eligible(c):
    return not math.isnan(c.get("r64x32", math.nan))


RULES = {
    "always the tree (today)": lambda op, c: False,
    "the tile wherever it applies": lambda op, c: True,
    "min and max only": lambda op, c: op in ("min", "max"),
    "64 divides the outputs, from 4096 outputs": lambda op, c: c["outputs"] % 64 == 0 and c["outputs"] >= 4096,
    "64 divides the outputs, from 8192 outputs": lambda op, c: c["outputs"] % 64 == 0 and c["outputs"] >= 8192,
    "64 divides the outputs, from 16384 outputs": lambda op, c: c["outputs"] % 64 == 0 and c["outputs"] >= 16384,
    "64 divides the outputs, from 8192 outputs, at most 128 terms":
        lambda op, c: c["outputs"] % 64 == 0 and c["outputs"] >= 8192 and c["terms"] <= 128,
    "64 divides the outputs, from 16384 outputs, at most 128 terms":
        lambda op, c: c["outputs"] % 64 == 0 and c["outputs"] >= 16384 and c["terms"] <= 128,
    "from 8192 outputs, at most 128 terms":
        lambda op, c: c["outputs"] >= 8192 and c["terms"] <= 128,
    "from 16384 outputs, at most 128 terms":
        lambda op, c: c["outputs"] >= 16384 and c["terms"] <= 128,
    "from 16384 outputs, at most 256 terms":
        lambda op, c: c["outputs"] >= 16384 and c["terms"] <= 256,
    "selected: 64 divides the outputs, 32 divides the terms, at most 256 terms, outputs >= 128 x terms":
        lambda op, c: c["outputs"] % 64 == 0 and c["terms"] % 32 == 0 and c["terms"] <= 256
        and c["outputs"] >= 128 * c["terms"],
}


def scored(cases):
    return {k: c for k, c in cases.items()
            if k[0] == "trailing" and c["tree_planned"] and tile_eligible(c) and not math.isnan(c["tree"])}


def label(key, c):
    return f"{key[1]} {key[2]} axes {key[3]} ({c['outputs']} outputs, {c['terms']} terms)"


for rule_name, rule in RULES.items():
    print(f"\n{rule_name}")
    for name, cases in machines.items():
        keys = sorted(scored(cases))
        picks = {k: ("r64x32" if rule(k[1], cases[k]) else "tree") for k in keys}
        slower = []
        for k in keys:
            c = cases[k]
            other = "tree" if picks[k] == "r64x32" else "r64x32"
            loss = c[picks[k]] / c[other]
            if loss > 1.03:
                slower.append((loss, k))
        total = sum(cases[k][picks[k]] for k in keys)
        tree_total = sum(cases[k]["tree"] for k in keys)
        worst = max(slower, default=(1.0, None))
        print(f"  {name}: {len(keys)} shapes, {sum(p == 'r64x32' for p in picks.values())} take the tile; "
              f"slower pick by more than 3% on {len(slower)}, largest {worst[0]:.2f}"
              + (f" at {label(worst[1], cases[worst[1]])}" if worst[1] else "")
              + f"; total {total * 1000:.1f} us against {tree_total * 1000:.1f} us for the tree")

print("\nEvery trailing reduction where Default plans a tree (us; tile/tree per machine):")
names = list(machines)
keys = sorted(set().union(*(scored(c) for c in machines.values())),
              key=lambda k: (k[1], machines[names[0]].get(k, {"outputs": 0})["outputs"], k[2]))
print("reduction | " + " | ".join(f"{n}: scalar256 local32 r64x32 tree tree2 tile/tree" for n in names))
for k in keys:
    cells = []
    for n in names:
        c = machines[n].get(k)
        if not c or k not in scored(machines[n]):
            cells.append("-")
            continue
        t = lambda v: "nan" if math.isnan(c.get(v, math.nan)) else f"{c[v] * 1000:.2f}"
        cells.append(f"{t('scalar256')} {t('local32')} {t('r64x32')} {t('tree')} {t('tree2')} "
                     f"{c['r64x32'] / c['tree']:.2f}")
    any_case = next(machines[n][k] for n in names if k in machines[n])
    print(f"{label(k, any_case)} | " + " | ".join(cells))

cases = machines[names[0]]
strided = sorted((k for k in cases if k[0] == "strided"),
                 key=lambda k: (k[1], cases[k]["terms"], cases[k]["outputs"]))
if strided:
    print(f"\nStrided reductions on the {names[0]} (us): scalar256 local32 tree tree2, Default's plan, local32/tree")
    for k in strided:
        c = cases[k]
        t = lambda v: "nan" if math.isnan(c.get(v, math.nan)) else f"{c[v] * 1000:.2f}"
        ratio = c["local32"] / c["tree"] if not math.isnan(c["local32"]) and not math.isnan(c["tree"]) else math.nan
        print(f"{label(k, c)}: {t('scalar256')} {t('local32')} {t('tree')} {t('tree2')} "
              f"{'tree' if c['tree_planned'] else 'not a tree'} {ratio:.2f}")
