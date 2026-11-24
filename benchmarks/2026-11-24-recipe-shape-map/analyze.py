#!/usr/bin/env python3
"""Prints the shape map from the phases' CSVs, as Markdown.

    python3 analyze.py [DIR] > map.md
"""
import csv
import math
import re
import sys
from pathlib import Path

import run_map

WELL_OUTSIDE = 1.10


def cell_of(r):
    return (r["layout"], int(r["outputs"]), int(r["terms"]))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


PLAN_CODES = ("Plan codes: S scalar; Tn a tree of n lanes per output; Ro x t the reduction tile of o "
              "outputs by chunks of t terms; Bn blocks of n threads; Ua x b lanes; a trailing + marks "
              "further transformations.")


def own_timing(v):
    """The cell's own search result, timed once: by the recipe row where the
    search kept Default's plan."""
    return v["recipe"] if v["own"]["schedule"] == v["recipe"]["schedule"] else v["own"]


def plan_code(schedule):
    if schedule == "scalar":
        return "S"
    steps = re.findall(r"(\w+)\((\d+),(\d+)\)", schedule)
    kinds = [k for k, _, _ in steps]
    amounts = {k: [int(a) for kk, _, a in steps if kk == k] for k in kinds}
    if "share" in kinds:
        return f"R{amounts['local'][0]}x{amounts['share'][0]}" + ("+" if len(steps) > 2 else "")
    if kinds and kinds[0] == "group":
        return f"T{math.prod(amounts['group'])}" + ("+" if set(kinds) != {"group"} else "")
    if kinds and kinds[0] == "local":
        return f"B{amounts['local'][0]}" + ("+" if len(steps) > 1 else "")
    return "U" + "x".join(str(a) for a in amounts.get("unroll", [])) if "unroll" in kinds else schedule


def main():
    here = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    grid = run_map.grid()
    missing = []
    passes = []
    for name in ("recipe1", "recipe2"):
        rows = {cell_of(r): r for r in read(here / f"{name}.csv") if r["label"] == "recipe"}
        missing += [f"{name} {run_map.key(c)}" for c in grid if c not in rows]
        passes.append(rows)
    search = {cell_of(r): r for r in read(here / "search.csv")}
    missing += [f"search {run_map.key(c)}" for c in grid if c not in search]
    mapped = {}
    for r in read(here / "map.csv"):
        mapped.setdefault(cell_of(r), []).append(r)
    missing += [f"map {run_map.key(c)}" for c in grid if c not in mapped]

    cells = {}
    for c in grid:
        if c not in mapped or c not in search or not all(c in p for p in passes):
            continue
        rows = mapped[c]
        recipe = next(r for r in rows if r["label"] == "recipe")
        # Default's plan counts once, by its recipe row: a second timing of the
        # same plan under another label is noise, not a better plan.
        ok = [r for r in rows if r["status"] == "ok" and (r is recipe or r["schedule"] != recipe["schedule"])]
        own = next(r for r in rows if r["label"] == "own")
        best = min(ok, key=lambda r: float(r["us"]))
        t1, t2 = (float(p[c]["us"]) for p in passes)
        noise = max(t1, t2) / min(t1, t2)
        ratio = float(recipe["us"]) / float(best["us"])
        cells[c] = {
            "recipe": recipe, "own": own, "best": best, "noise": noise, "ratio": ratio,
            "short": ratio > noise, "outside": ratio > noise and ratio >= WELL_OUTSIDE,
            "complete": search[c]["complete"] == "yes",
            "neighbours": [r for r in rows if r["label"].startswith("from_")],
        }

    if not cells:
        raise SystemExit("no cell has all four phases: " + ", ".join(missing[:5]))
    out = print
    out("# The shape map\n")
    out(f"Printed by `analyze.py` from the four phases' CSVs. {len(grid)} cells in the grid.\n")
    out("## Coverage\n")
    complete = sum(1 for v in cells.values() if v["complete"])
    out(f"- Cells with all four phases: {len(cells)} of {len(grid)}.")
    out(f"- Searches that ended on their own, within the {run_map.SEARCH_BUDGET_S} s budget: {complete}.")
    out(f"- Missing: {', '.join(missing) if missing else 'none'}.\n")

    noises = sorted(v["noise"] for v in cells.values())
    out("## Noise\n")
    out(f"The two recipe passes: median {noises[len(noises) // 2]:.4f}, 90th percentile "
        f"{noises[int(len(noises) * 0.9)]:.4f}, largest {noises[-1]:.4f}.\n")

    short_cells = sorted((c for c, v in cells.items() if v["short"]), key=lambda c: -cells[c]["ratio"])
    outside = [c for c in short_cells if cells[c]["outside"]]
    worst = max(cells, key=lambda c: cells[c]["ratio"])
    reliability = sum(1 / v["ratio"] for v in cells.values()) / len(cells)
    out("## Summary\n")
    out(f"- Falls short (ratio above its noise): {len(short_cells)} cells.")
    out(f"- Well outside (also {WELL_OUTSIDE:.2f} or more): {len(outside)} cells.")
    out(f"- Worst: {run_map.key(worst)}, ratio {cells[worst]['ratio']:.3f}.")
    out(f"- Mean reliability, best time over Default's: {reliability:.3f}.")
    from_neighbour = [c for c, v in cells.items() if v["best"]["label"].startswith("from_")
                      and float(own_timing(v)["us"]) / float(v["best"]["us"]) > v["noise"]]
    tried = sum(len(v["neighbours"]) for v in cells.values())
    valid = sum(1 for v in cells.values() for r in v["neighbours"] if r["status"] == "ok")
    out(f"- Transfer: {tried} neighbour plans tried, {valid} valid on the cell; in {len(from_neighbour)} cells "
        "a neighbour's plan beat the cell's own search result by more than the noise.\n")

    for layout in run_map.LAYOUTS:
        shape = "[outputs, terms] over axis 1" if layout == "trailing" else "[terms, outputs] over axis 0"
        outputs = [o for o in run_map.OUTPUTS if any(c[0] == layout and c[1] == o for c in cells)]
        header = "| terms \\ outputs | " + " | ".join(f"2^{int(math.log2(o))}" for o in outputs) + " |"
        rule = "|---|" + "---:|" * len(outputs)

        def table(title, cellf):
            out(f"### {layout}: {title}\n")
            out(header)
            out(rule)
            for t in run_map.TERMS:
                row = [cellf(cells[(layout, o, t)]) if (layout, o, t) in cells else "" for o in outputs]
                out(f"| 2^{int(math.log2(t))} | " + " | ".join(row) + " |")
            out("")

        out(f"## {layout.capitalize()} sums, {shape}\n")
        out(PLAN_CODES + "\n")
        table("ratio, Default's time over the best (blank within noise, bold 1.10 or more)",
              lambda v: (f"**{v['ratio']:.2f}**" if v["outside"] else f"{v['ratio']:.2f}") if v["short"] else "")
        table("Default's plan", lambda v: plan_code(v["recipe"]["schedule"]))
        table("the best plan", lambda v: plan_code(v["best"]["schedule"]))

    out("## Cells that fall short\n")
    out("| cell | ratio | noise | Default | us | best | us | from |")
    out("|---|---:|---:|---|---:|---|---:|---|")
    for c in short_cells:
        v = cells[c]
        out(f"| {run_map.key(c)} | {v['ratio']:.3f} | {v['noise']:.4f} | `{v['recipe']['schedule']}` | "
            f"{float(v['recipe']['us']):.3f} | `{v['best']['schedule']}` | {float(v['best']['us']):.3f} | "
            f"{v['best']['label']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
