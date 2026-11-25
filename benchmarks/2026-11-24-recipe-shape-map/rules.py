#!/usr/bin/env python3
"""Times candidate rules for the cut-offs the map called wrong.

    python3 rules.py [--set first|tree|tile16|rtx5070] --out DIR [--gap S] [--cpus CPUS]

For every cell where the chosen set (--set) has a plan, times Default's plan
and each of the set's plans together, with shape_map's
`time` command, a cell per lock hold as run_map.py does. Writes rules.csv in
DIR, resuming as run_map.py does. Each candidate is
labelled by its rule; a plan two rules share is timed once, under the first
label. The sets compare against the recipe at 95ba06cf, before the half
cap: on a later head the check of the copied tree rule stops them.
"""
import argparse
import csv
import io
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import run_map

TREE_THREADS = 32768


def tree_text(lanes):
    threads, blocks = min(lanes, 1024), max(1, lanes // 1024)
    groups = [32] + ([threads // 32] if threads > 32 else []) + ([blocks] if blocks > 1 else [])
    return "+".join(f"group(1,{g})" for g in groups)


def tree_lanes(outputs, terms, k, cap=65536):
    """Default's tree sizing, which doubles the lanes while lanes * 16 <= terms
    and outputs * lanes * 2 <= 65536, with k and cap in place of 16 and 65536."""
    lanes = 32
    while lanes < TREE_THREADS and outputs * lanes * 2 <= cap and lanes * k <= terms:
        lanes *= 2
    return lanes


def default_tree(cell):
    """True where Default plans a tree whose size follows the lane rule."""
    layout, o, t = cell
    if t < 32:
        return False
    if layout == "trailing":
        return not (32 <= t <= 256 and o % 64 == 0 and o >= 128 * t)
    return o < 256 and not (o % 32 == 0 and t < 128)


def tree_sizes(cell):
    if not default_tree(cell):
        return []
    return [(f"tree_k{k}_cap{cap}", tree_text(tree_lanes(cell[1], cell[2], k, cap)))
            for cap in (65536, 32768, 16384) for k in (16, 8, 4, 2, 1)]


def main_plan(cell):
    """Main's plan, before the 16-term tile, of a trailing sum of 16 terms from
    2,048 outputs (map.csv of main b8f85e1a)."""
    layout, o, t = cell
    if layout != "trailing" or t != 16 or o < 2048:
        return []
    return [("main", "local(0,32)" if o <= 4096 else "scalar")]


STRIDED_OUTPUTS = (256, 512, 768, 1024)


def strided_plans(cell):
    layout, o, t = cell
    if layout != "strided" or o not in STRIDED_OUTPUTS or t < 128:
        return []
    return [("tree", "group(1,32)"), ("blocks32", "local(0,32)"), ("blocks16", "local(0,16)")]


def half_cap(cell):
    if not default_tree(cell):
        return []
    text = tree_text(tree_lanes(cell[1], cell[2], 16, 32768))
    return [] if text == tree_text(tree_lanes(cell[1], cell[2], 16)) else [("half_cap", text)]


def rtx5070(cell):
    return strided_plans(cell) or main_plan(cell) or half_cap(cell)


def candidates(cell):
    layout, o, t = cell
    found = []
    if default_tree(cell):
        for k in (1, 2, 4, 8):
            found.append((f"tree_k{k}", tree_text(tree_lanes(o, t, k))))
    if layout == "strided" and o in (512, 1024) and t >= 128:
        found += [("blocks32", "local(0,32)"), ("blocks16", "local(0,16)")]
    if layout == "trailing" and t == 16 and o >= 128:
        found += [(f"tile{n}x16", f"local(0,{n})+share(2,16)") for n in (32, 64, 128) if o % n == 0 and o > n]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=("first", "tree", "tile16", "rtx5070"), default="first",
                        help="first: the first round's rules; tree: the tree's sizes; "
                             "tile16: main's plan of the cells the 16-term tile changed; "
                             "rtx5070: tile16, the strided plans and the half-cap trees, for the RTX 5070")
    parser.add_argument("--out", required=True,
                        help="a directory for this set on this device; reuse it only to resume that run")
    parser.add_argument("--gap", type=float, default=2)
    parser.add_argument("--cpus", default="0-15")
    a = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "rules.csv"
    if not out.exists():
        out.write_text(run_map.HEADERS["time"] + "\n")
    done = run_map.done_cells(out)
    program = run_map.compile_program()
    cells = run_map.grid() + [("strided", 768, t) for t in run_map.TERMS if 768 * t <= run_map.MAX_ELEMENTS]
    for cell in cells:
        found = {"first": candidates, "tree": tree_sizes, "tile16": main_plan, "rtx5070": rtx5070}[a.set](cell)
        if not found or run_map.key(cell) in done:
            continue
        seen, args = set(), []
        for label, text in found:
            if text not in seen:
                seen.add(text)
                args.append(f"{label}={text}")
        command = ["taskset", "-c", a.cpus, str(program), "time", *map(str, cell), *args]
        with run_map.Hold(a.gap) as hold:
            started = time.monotonic()
            result = subprocess.run(command, capture_output=True, text=True, timeout=run_map.CELL_TIMEOUT_S)
            ran = time.monotonic() - started
        if result.returncode != 0 or not result.stdout.strip():
            sys.stderr.write(result.stderr)
            raise SystemExit(f"rules {run_map.key(cell)}: exit {result.returncode}")
        recipe = next(r for r in csv.DictReader(io.StringIO(run_map.HEADERS["time"] + "\n" + result.stdout))
                      if r["label"] == "recipe")
        if default_tree(cell) and recipe["schedule"] != tree_text(tree_lanes(cell[1], cell[2], 16)):
            raise SystemExit(f"rules {run_map.key(cell)}: Default plans {recipe['schedule']}, which "
                             "default_tree and tree_lanes no longer copy")
        with out.open("a") as f:
            f.write(result.stdout)
            f.flush()
            os.fsync(f.fileno())
        print(f"rules {run_map.key(cell)}: {ran:.1f} s after {hold.waited:.1f} s waiting", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
