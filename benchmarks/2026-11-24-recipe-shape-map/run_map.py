#!/usr/bin/env python3
"""Runs the shape map's phases a cell at a time, resumably.

    python3 run_map.py PHASE... [--stop-after-min M] [--cells LAYOUT:OUTPUTS:TERMS,...] [--out DIR] [--cpus CPUS] [--gap S]

Phases, in the order a full map runs them:
  recipe1, recipe2  Default's plan of every cell, timed alone: two passes
                    whose spread is each cell's noise.
  search            search_schedule from Default's plan, cache off.
  map               Default's plan, the cell's own search result and its
                    grid neighbours' results, timed together.

Each phase appends to PHASE.csv in the output directory (--out, default
here), a cell's rows at once, and skips the
cells that file already has, so a stopped run resumes where it stopped. Each
cell runs in its own hold of the machine's locks: the runner waits for
another timer's /tmp/intellect-quiet.wanted to go, writes its own, takes
/tmp/intellect-quiet.lock exclusive and /tmp/intellect-gpu.lock, runs the
cell, then releases all three. A cell that fails stops the run.
runs.log gets one line per cell: phase, cell, exit status, seconds waiting
for the locks, seconds running, load average.
"""
import argparse
import csv
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INTELLECT = ROOT / "build" / "release" / "intellect"
CACHE = ROOT / "build" / "release" / "shape-map-cache"
WANTED = Path("/tmp/intellect-quiet.wanted")
LOCKS = ("/tmp/intellect-quiet.lock", "/tmp/intellect-gpu.lock")
OUT = HERE
SEARCH_BUDGET_S = 240
CELL_TIMEOUT_S = 540

LAYOUTS = ("trailing", "strided")
OUTPUTS = [2**i for i in range(19)]
TERMS = [2**i for i in range(1, 17)]
MAX_ELEMENTS = 2**24

HEADERS = {
    "time": "layout,outputs,terms,label,schedule,status,us,spread,reps,other_cpus",
    "search": "layout,outputs,terms,recipe,reason,selected,requested_us,selected_us,measured,rejected,rounds,complete,search_s",
}
PHASES = {"recipe1": "time", "recipe2": "time", "search": "search", "map": "time"}


def grid():
    return [(layout, o, t) for layout in LAYOUTS for t in TERMS for o in OUTPUTS if o * t <= MAX_ELEMENTS]


def key(cell):
    return f"{cell[0]},{cell[1]},{cell[2]}"


def done_cells(path):
    if not path.exists():
        return set()
    with path.open() as f:
        return {f"{r['layout']},{r['outputs']},{r['terms']}" for r in csv.DictReader(f)}


def searched():
    path = OUT / "search.csv"
    if not path.exists():
        return {}
    with path.open() as f:
        return {(r["layout"], int(r["outputs"]), int(r["terms"])): r["selected"] for r in csv.DictReader(f)}


def neighbours(cell):
    layout, o, t = cell
    i, j = OUTPUTS.index(o), TERMS.index(t)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if 0 <= i + di < len(OUTPUTS) and 0 <= j + dj < len(TERMS):
            yield (layout, OUTPUTS[i + di], TERMS[j + dj])


def map_candidates(cell, selected):
    in_grid = [n for n in neighbours(cell) if n[1] * n[2] <= MAX_ELEMENTS]
    unsearched = [c for c in [cell, *in_grid] if c not in selected]
    if unsearched:
        raise SystemExit(f"map: {key(cell)} needs the search results of {', '.join(map(key, unsearched))}; "
                         "run the search phase on them first")
    seen, args = set(), []
    for label, source in [("own", cell)] + [(f"from_{n[1]}x{n[2]}", n) for n in neighbours(cell)]:
        schedule = selected.get(source)
        if schedule is not None and schedule not in seen:
            seen.add(schedule)
            args.append(f"{label}={schedule}")
    return args


class Hold:
    """The machine's timing locks, per the verify skill's convention."""

    def __init__(self, gap):
        self.gap = gap

    def __enter__(self):
        start = time.monotonic()
        self.files = []
        try:
            self.acquire()
            self.waited = time.monotonic() - start
        except BaseException:
            self.release()
            raise
        return self

    def acquire(self):
        mine = f"{os.getpid()}\n"
        while True:
            try:
                if time.time() - WANTED.stat().st_mtime > 45 * 60:
                    WANTED.unlink(missing_ok=True)
                time.sleep(1)
                continue
            except FileNotFoundError:
                pass
            temp = WANTED.with_name(f"{WANTED.name}.{os.getpid()}")
            temp.write_text(mine)
            try:
                os.link(temp, WANTED)
                break
            except FileExistsError:
                pass
            finally:
                temp.unlink()
        for path in LOCKS:
            self.files.append(open(path, "a"))
            fcntl.flock(self.files[-1], fcntl.LOCK_EX)

    def __exit__(self, *exc):
        self.release()
        time.sleep(self.gap)

    def release(self):
        for f in reversed(self.files):
            f.close()
        try:
            if WANTED.read_text() == f"{os.getpid()}\n":
                WANTED.unlink()
        except FileNotFoundError:
            pass


def compile_program():
    CACHE.mkdir(parents=True, exist_ok=True)
    with open("/tmp/intellect-quiet.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        subprocess.run([str(INTELLECT), "--cache-dir", str(CACHE), str(HERE / "shape_map.cpp"), "none"], check=True)
    programs = sorted(CACHE.glob("*/program"), key=lambda p: p.stat().st_mtime)
    if not programs:
        raise SystemExit("no compiled program in " + str(CACHE))
    return programs[-1]


def run_phase(phase, cells, program, deadline, cpus, gap):
    kind = PHASES[phase]
    out = OUT / f"{phase}.csv"
    if not out.exists():
        out.write_text(HEADERS[kind] + "\n")
    done = done_cells(out)
    selected = searched() if phase == "map" else {}
    for cell in cells:
        if key(cell) in done:
            continue
        if time.monotonic() > deadline:
            print(f"{phase}: stopping at the time limit", file=sys.stderr)
            return False
        layout, o, t = cell
        args = [layout, str(o), str(t)]
        if kind == "search":
            args = ["search", *args, str(SEARCH_BUDGET_S)]
        else:
            args = ["time", *args, *(map_candidates(cell, selected) if phase == "map" else [])]
        command = (["taskset", "-c", cpus] if cpus else []) + [str(program), *args]
        with Hold(gap) as hold:
            started = time.monotonic()
            result = subprocess.run(command, capture_output=True, text=True, timeout=CELL_TIMEOUT_S)
            ran = time.monotonic() - started
        load = " ".join(Path("/proc/loadavg").read_text().split()[:3])
        with (OUT / "runs.log").open("a") as log:
            log.write(f"{phase} {key(cell)} exit {result.returncode} wait {hold.waited:.1f} run {ran:.1f} load {load}\n")
        if result.returncode != 0 or not result.stdout.strip():
            sys.stderr.write(result.stderr)
            raise SystemExit(f"{phase} {key(cell)}: exit {result.returncode}")
        with out.open("a") as f:
            f.write(result.stdout)
            f.flush()
            os.fsync(f.fileno())
        print(f"{phase} {key(cell)}: {ran:.1f} s after {hold.waited:.1f} s waiting", file=sys.stderr)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phases", nargs="+", choices=list(PHASES))
    parser.add_argument("--stop-after-min", type=float, default=110)
    parser.add_argument("--cells", help="LAYOUT:OUTPUTS:TERMS,... instead of the grid")
    parser.add_argument("--out", help="directory for the CSVs and runs.log (default: here)")
    parser.add_argument("--gap", type=float, default=2, help="seconds between lock holds, for another timer (default 2)")
    parser.add_argument("--cpus", default="0-15", help="run the program under taskset -c CPUS (default: the P-cores)")
    a = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    global OUT
    if a.out:
        OUT = Path(a.out).resolve()
        OUT.mkdir(parents=True, exist_ok=True)
    cells = grid()
    if a.cells:
        cells = [(c.split(":")[0], int(c.split(":")[1]), int(c.split(":")[2])) for c in a.cells.split(",")]
    deadline = time.monotonic() + a.stop_after_min * 60
    program = compile_program()
    for phase in a.phases:
        if not run_phase(phase, cells, program, deadline, a.cpus, a.gap):
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
