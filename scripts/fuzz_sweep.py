#!/usr/bin/env python3
"""Fuzz every graph fuzz backend this build registers from a fresh seed.

    python3 scripts/fuzz_sweep.py BUILD_DIR [--long] [--seed S]
    python3 scripts/fuzz_sweep.py BUILD_DIR --rerun BACKEND:CASE [BACKEND:CASE ...]

The first line is the seed. The last line is the result to paste into a pull
request. A backend the build registers but cannot run fails the sweep.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


@dataclass(frozen=True)
class Budget:
    steps: int
    per_slice: int
    quick: int
    seconds_per_case: float


BUDGETS = {
    'cpu': Budget(steps=16, per_slice=64, quick=768, seconds_per_case=2.1),
    'cuda': Budget(steps=16, per_slice=128, quick=256, seconds_per_case=1.08),
    'nerve': Budget(steps=16, per_slice=128, quick=256, seconds_per_case=0.53),
    'webgpu': Budget(steps=8, per_slice=128, quick=1024, seconds_per_case=0.124),
}
LONG_FACTOR = 8
CPU_LANES = 3
SLICE_TIMEOUT = 600
FAILURES_PER_LANE = 3
LOCK_DIR = Path('/tmp')
WANTED_FRESH = 45 * 60
WANTED_POLL = 15
CTEST = ['ctest']

# A GCC blowup (#148 reached 56 GB) must hit a limit that outlives the fuzzer.
# The JIT's compile_memory_limit (#162) is enforced from inside the fuzzer, so
# it ends with a fuzzer the sweep kills, and four fuzzers may each use up to
# its 16 GiB. `ulimit -v` would break CUDA, which reserves a large address
# range. Each process gets a scope of its own for stop_scope to empty, because
# the native JIT runs its compiler in a process group of its own, which a kill
# of the fuzzer's group would miss.
MEMORY_CAP = ['systemd-run', '--user', '--scope', '--quiet', '--unit={unit}',
              '-p', 'MemoryMax=6G', '-p', 'MemorySwapMax=0', '-p', 'OOMPolicy=continue', '--']
SYSTEMCTL = ['systemctl', '--user']

Backend = str


class Refused(Exception):
    pass


def registered_name(backend: Backend) -> str:
    return 'codegen.fuzz' if backend == 'cpu' else f'codegen.fuzz.{backend}'


@dataclass(frozen=True)
class Driver:
    backend: Backend
    command: tuple[str, ...]
    env: dict[str, str]
    cwd: Path
    gpu: bool

    def argv(self, first: int, cases: int, steps: int, work_root: Path) -> list[str]:
        argv = [arg for arg in self.command if arg != '--require-families']
        for flag, value in (('--seed', first), ('--cases', cases), ('--steps', steps),
                            ('--work-root', work_root)):
            if argv.count(flag) != 1 or argv.index(flag) + 1 == len(argv):
                raise Refused(f'{registered_name(self.backend)} must pass {flag} exactly once '
                              f'with a value, got: {shlex.join(self.command)}')
            argv[argv.index(flag) + 1] = str(value)
        return argv


@dataclass(frozen=True)
class Slice:
    backend: Backend
    first: int
    cases: int

    def expected(self) -> list[str]:
        return ([f'seed-{s}' for s in range(self.first, self.first + self.cases)]
                + [f'blocked-matmul-seed-{self.first}'])


@dataclass(frozen=True)
class Plan:
    seed: Optional[int]
    mode: Literal['quick', 'long', 'rerun']
    planned: dict[Backend, frozenset[int]]
    lanes: tuple[tuple[Slice, ...], ...]


@dataclass(frozen=True)
class Run:
    slice: Slice
    returncode: Optional[int]
    seen: tuple[str, ...]
    finished: Optional[int]
    message: str
    log: Path
    seconds: float


@dataclass(frozen=True)
class Outcome:
    kind: Literal['pass', 'fail', 'skip', 'broken', 'short']
    case: Optional[int] = None
    why: str = ''


def inventory(ctest_json: str) -> dict[Backend, Driver]:
    drivers = {}
    for test in json.loads(ctest_json)['tests']:
        name = test['name']
        if name != 'codegen.fuzz' and not name.startswith('codegen.fuzz.'):
            continue
        backend = 'cpu' if name == 'codegen.fuzz' else name[len('codegen.fuzz.'):]
        if backend not in BUDGETS:
            raise Refused(f'{name}: no sweep budget; add a row to BUDGETS in scripts/fuzz_sweep.py')
        properties = {p['name']: p['value'] for p in test.get('properties', [])}
        driver = Driver(
            backend=backend,
            command=tuple(test['command']),
            env=dict(item.split('=', 1) for item in properties.get('ENVIRONMENT', [])),
            cwd=Path(properties.get('WORKING_DIRECTORY', '.')),
            gpu=any(requirement.get('.type') == 'gpu'
                    for group in properties.get('RESOURCE_GROUPS', [])
                    for requirement in group.get('requirements', [])))
        driver.argv(1, 1, 1, Path('.'))
        drivers[backend] = driver
    if 'cpu' not in drivers:
        raise Refused('the build registers no codegen.fuzz; configure with -DBUILD_TESTING=ON')
    return drivers


def slice_seconds(slice_: Slice) -> float:
    return BUDGETS[slice_.backend].seconds_per_case * (slice_.cases + 1) + 5


def lanes_for(slices: dict[Backend, list[Slice]], drivers: dict[Backend, Driver]) -> tuple[tuple[Slice, ...], ...]:
    gpu = sorted((b for b in slices if drivers[b].gpu), key=lambda b: slice_seconds(slices[b][0]))
    gpu_lane = [slices[b][k] for k in range(max((len(slices[b]) for b in gpu), default=0))
                for b in gpu if k < len(slices[b])]
    cpu = [s for b in slices if not drivers[b].gpu for s in slices[b]]
    cpu_lanes = [cpu[k::CPU_LANES] for k in range(CPU_LANES)]
    return tuple(tuple(lane) for lane in [gpu_lane, *cpu_lanes] if lane)


def plan_sweep(seed: int, long: bool, drivers: dict[Backend, Driver]) -> Plan:
    factor = LONG_FACTOR if long else 1
    slices = {}
    for backend in drivers:
        budget = BUDGETS[backend]
        total = budget.quick * factor
        slices[backend] = [Slice(backend, seed + k, min(budget.per_slice, total - k))
                           for k in range(0, total, budget.per_slice)]
    planned = {b: frozenset(range(seed, seed + BUDGETS[b].quick * factor)) for b in drivers}
    return Plan(seed, 'long' if long else 'quick', planned, lanes_for(slices, drivers))


def plan_rerun(keys: list[str], drivers: dict[Backend, Driver]) -> Plan:
    slices: dict[Backend, list[Slice]] = {}
    for key in dict.fromkeys(keys):
        backend, _, case = key.partition(':')
        if backend not in drivers or not case.isdigit():
            raise Refused(f'{key}: expected BACKEND:CASE with BACKEND one of {", ".join(drivers)}')
        slices.setdefault(backend, []).append(Slice(backend, int(case), 1))
    planned = {b: frozenset(s.first for s in group) for b, group in slices.items()}
    return Plan(None, 'rerun', planned, lanes_for(slices, drivers))


SEEN = re.compile(r'^Graph ((?:blocked-matmul-|pinned-)?seed-\d+) steps=', re.M)
FAILURE = re.compile(r'^.*fuzz failure: .*$', re.M)
UNAVAILABLE = re.compile(r'^.*unavailable: .*$', re.M)


def success_line(backend: Backend) -> re.Pattern:
    head = 'Graph fuzz' if backend == 'cpu' else f'GPU graph fuzz on {backend}'
    return re.compile(rf'^{re.escape(head)}: (\d+) ', re.M)


def read_run(slice_: Slice, returncode: Optional[int], log_text: str, log: Path, seconds: float) -> Run:
    finished = success_line(slice_.backend).search(log_text)
    message = FAILURE.search(log_text) or UNAVAILABLE.search(log_text)
    lines = [line for line in log_text.splitlines() if line.strip()]
    return Run(slice_, returncode, tuple(SEEN.findall(log_text)),
               int(finished.group(1)) if finished else None,
               message.group(0) if message else (lines[-1] if lines else ''), log, seconds)


def case_seed(name: str) -> int:
    return int(name.rsplit('-', 1)[1])


def classify(run: Run) -> Outcome:
    last = case_seed(run.seen[-1]) if run.seen else None
    if run.returncode is None:
        why = f'timed out after {SLICE_TIMEOUT} s'
        return Outcome('fail', last, why) if run.seen else Outcome('broken', why=why)
    if run.returncode == 77 or ('unavailable: ' in run.message and not run.seen):
        return Outcome('skip', why=run.message)
    if run.returncode != 0:
        why = run.message or f'exit {run.returncode}'
        return Outcome('fail', last, why) if run.seen else Outcome('broken', why=why)
    expected = run.slice.expected()
    fresh = [name for name in run.seen if not name.startswith('pinned-')]
    missing = [name for name in expected if name not in fresh]
    if missing:
        return Outcome('short', why=f'exited 0 after {len(expected) - len(missing)} of {len(expected)} graphs')
    if fresh != expected:
        return Outcome('short', why='exited 0 with a repeated or unplanned graph')
    if run.finished != run.slice.cases:
        return Outcome('short', why='exited 0 without its success line')
    return Outcome('pass')


def summary(plan: Plan, runs: list[Run], interrupted: bool, build_arg: str) -> tuple[bool, str]:
    ran: dict[Backend, set[int]] = {b: set() for b in plan.planned}
    problems: dict[tuple[Backend, str], str] = {}
    keys = []
    for run in runs:
        backend = run.slice.backend
        ran[backend].update(case_seed(n) for n in run.seen if n.startswith('seed-'))
        outcome = classify(run)
        if outcome.kind == 'fail':
            keys.append((backend, outcome.case))
        elif outcome.kind == 'skip':
            problems.setdefault((backend, 'skip'), f'{backend} skipped')
        elif outcome.kind != 'pass':
            problems.setdefault((backend, outcome.kind), f'{backend} {outcome.kind}: {outcome.why}')
    order = list(plan.planned)
    keys = [f'{b}:{case}' for b, case in sorted(set(keys), key=lambda k: (order.index(k[0]), k[1]))]
    counts, details = [], [problems[k] for k in sorted(problems, key=lambda k: order.index(k[0]))]
    for backend, planned in plan.planned.items():
        done = len(ran[backend] & planned)
        counts.append(f'{backend} {done}' + ('' if done == len(planned) else f'/{len(planned)}'))
        explained = any(k[0] == backend for k in problems) or any(k.startswith(f'{backend}:') for k in keys)
        if done != len(planned) and not explained and not interrupted:
            details.append(f'{backend} ran {done} of {len(planned)} cases')
    ok = not details and not keys and not interrupted
    status = 'pass' if ok else 'INTERRUPTED' if interrupted else 'FAIL'
    if plan.mode == 'rerun':
        head = 'fuzz rerun ' + ' '.join(f'{b}:{case}' for b in plan.planned for case in sorted(plan.planned[b]))
        details += [f'{key} failed' for key in keys]
    else:
        head = f'fuzz sweep seed {plan.seed}, {plan.mode}: {", ".join(counts)} cases'
        if keys:
            details.append('rerun ' + shlex.join(['python3', shown(Path(__file__)), build_arg, '--rerun', *keys]))
    return ok, f'{head}: {status}' + ''.join(f'; {detail}' for detail in details)


def shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def wanted_age() -> Optional[float]:
    try:
        return time.time() - (LOCK_DIR / 'intellect-quiet.wanted').stat().st_mtime
    except FileNotFoundError:
        return None


def wanted_fresh() -> bool:
    age = wanted_age()
    return age is not None and age < WANTED_FRESH


class Turn:
    """flock locks belong to the open file, which pass_fds shares with the
    fuzzer, so they outlive the sweep while the fuzzer runs."""

    def __init__(self, gpu: bool, say, stopping: threading.Event):
        self.gpu, self.say, self.stopping = gpu, say, stopping
        self.files: list = []

    def __enter__(self) -> tuple[int, ...]:
        announced = gpu_announced = False
        while not self.stopping.is_set():
            if wanted_fresh():
                if not announced:
                    self.say(f'waiting: {LOCK_DIR / "intellect-quiet.wanted"} is '
                             f'{int(wanted_age() or 0) // 60} min old')
                    announced = True
                self.stopping.wait(WANTED_POLL)
                continue
            # Timing threads take the quiet lock exclusive, then the GPU lock.
            # Blocking on the GPU lock while holding nothing keeps this lane's
            # place in the GPU queue without blocking them; the quiet lock is
            # then only tried, and the GPU lock goes back if it is taken.
            if self.gpu:
                gpu = open(LOCK_DIR / 'intellect-gpu.lock', 'a')
                self.files = [gpu]
                try:
                    fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if not gpu_announced:
                        self.say('waiting for the GPU lock')
                        gpu_announced = True
                    fcntl.flock(gpu, fcntl.LOCK_EX)
            quiet = open(LOCK_DIR / 'intellect-quiet.lock', 'a')
            self.files.append(quiet)
            try:
                fcntl.flock(quiet, fcntl.LOCK_SH | (fcntl.LOCK_NB if self.gpu else 0))
            except BlockingIOError:
                self._release()
                self.stopping.wait(1)
                continue
            if not wanted_fresh():
                return tuple(f.fileno() for f in self.files)
            self._release()
        return ()

    def _release(self) -> None:
        for f in reversed(self.files):
            f.close()
        self.files = []

    def __exit__(self, *exc) -> None:
        self._release()


def in_scope(unit: str, command: list[str]) -> list[str]:
    return [arg.replace('{unit}', unit) for arg in MEMORY_CAP] + command


def stop_scope(proc: subprocess.Popen, unit: str) -> None:
    """Kill what is left in the process's scope and wait until it is gone.
    The launcher goes first: until systemd registers the scope there is none
    to kill, and the launcher would go on to start the fuzzer. systemctl
    fails on a scope that already ended, which is the usual case."""
    proc.kill()
    proc.wait()
    subprocess.run(SYSTEMCTL + ['kill', '--signal=KILL', f'{unit}.scope'], capture_output=True)
    subprocess.run(SYSTEMCTL + ['stop', f'{unit}.scope'], capture_output=True)


def run_once(driver: Driver, slice_: Slice, root: Path, cache: Path,
             live: list, lane: int, stopping: threading.Event, say) -> Optional[Run]:
    work_root = root / slice_.backend / str(slice_.first)
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True)
    log = work_root / 'log.txt'
    env = {**os.environ, **driver.env, 'XDG_CACHE_HOME': str(cache)}
    unit = f'intellect-fuzz-sweep-{os.getpid()}-{slice_.backend}-{slice_.first}'
    argv = in_scope(unit, driver.argv(slice_.first, slice_.cases, BUDGETS[slice_.backend].steps, work_root))
    with Turn(driver.gpu, say, stopping) as fds, open(log, 'w') as out:
        if stopping.is_set():
            return None
        start = time.monotonic()
        proc = subprocess.Popen(argv, cwd=driver.cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True, pass_fds=fds)
        live[lane] = (proc, unit)
        try:
            returncode: Optional[int] = proc.wait(SLICE_TIMEOUT)
        except subprocess.TimeoutExpired:
            returncode = None
        finally:
            stop_scope(proc, unit)
            live[lane] = None
    return read_run(slice_, returncode, log.read_text(errors='replace'), log, time.monotonic() - start)


def progress(run: Run, outcome: Outcome) -> str:
    s = run.slice
    span = str(s.first) if s.cases == 1 else f'{s.first}..{s.first + s.cases - 1}'
    head = f'{s.backend:<7} {span:<24}'
    if outcome.kind == 'pass':
        return f'{head} pass  {s.cases} cases  {run.seconds:.0f}s'
    if outcome.kind == 'fail':
        return (f'{head} FAIL case {outcome.case}: {outcome.why}\n'
                f'{"":16}artifacts {shown(run.log.parent / run.seen[-1])}')
    if outcome.kind == 'skip':
        return (f'{s.backend:<7} SKIPPED: {outcome.why}. The build registers '
                f'{registered_name(s.backend)}, so the sweep fails.')
    return f'{head} {outcome.kind.upper()}: {outcome.why} (log {shown(run.log)})'


def run_lane(lane: int, slices: tuple[Slice, ...], drivers: dict[Backend, Driver], root: Path,
             cache: Path, live: list, stopping: threading.Event, say) -> list[Run]:
    runs: list[Run] = []
    stopped: set[Backend] = set()
    failures: Counter = Counter()
    for s in slices:
        first, end = s.first, s.first + s.cases
        while first < end and s.backend not in stopped and not stopping.is_set():
            run = run_once(drivers[s.backend], Slice(s.backend, first, end - first), root, cache,
                           live, lane, stopping, say)
            if run is None or stopping.is_set():
                break
            runs.append(run)
            outcome = classify(run)
            say(progress(run, outcome))
            if outcome.kind == 'fail':
                failures[s.backend] += 1
                if run.seen[-1].startswith('pinned-'):
                    stopped.add(s.backend)
                    say(f'{s.backend:<7} stopping this lane: every process runs the pinned cases first')
                elif failures[s.backend] == FAILURES_PER_LANE:
                    stopped.add(s.backend)
                    say(f'{s.backend:<7} stopping this lane after {FAILURES_PER_LANE} failing cases')
                if run.seen[-1].startswith('seed-'):
                    first = outcome.case + 1
                    continue
            elif outcome.kind != 'pass':
                stopped.add(s.backend)
            break
    return runs


def require_memory_cap() -> None:
    probe = in_scope(f'intellect-fuzz-sweep-{os.getpid()}-probe', ['true'])
    try:
        result = subprocess.run(probe, capture_output=True, text=True)
    except OSError as error:
        raise Refused(f'memory cap unavailable: {error}') from error
    if result.returncode != 0:
        raise Refused(f'memory cap unavailable: {shlex.join(probe)} exited '
                      f'{result.returncode}: {result.stderr.strip()}')


def cleanup(root: Path, runs: list[Run]) -> None:
    shutil.rmtree(root / 'cache', ignore_errors=True)
    keep = set()
    for run in runs:
        outcome = classify(run)
        if outcome.kind != 'pass':
            keep.add(run.log)
        if outcome.kind == 'fail':
            keep.add(run.log.parent / run.seen[-1])
    for work_root in root.glob('*/*'):
        if not work_root.is_dir():
            continue
        for entry in work_root.iterdir():
            if entry in keep:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    for directory in [*root.glob('*/*'), *root.glob('*'), root, root.parent]:
        try:
            directory.rmdir()
        except OSError:
            pass


def interrupt(signum, frame):
    raise KeyboardInterrupt


def sweep(build: Path, build_arg: str, plan: Plan, drivers: dict[Backend, Driver]) -> int:
    require_memory_cap()
    root = build / 'fuzz-sweep' / ('rerun' if plan.mode == 'rerun' else str(plan.seed))
    shutil.rmtree(root, ignore_errors=True)
    cache = root / 'cache'
    cache.mkdir(parents=True)

    start, printing = time.monotonic(), threading.Lock()

    def say(text: str) -> None:
        minutes, seconds = divmod(int(time.monotonic() - start), 60)
        with printing:
            print(f'[{minutes:2}:{seconds:02}] {text}', flush=True)

    live: list = [None] * len(plan.lanes)
    results: list[list[Run]] = [[] for _ in plan.lanes]
    stopping = threading.Event()
    threads = [threading.Thread(daemon=True, target=lambda i=i: results[i].extend(
        run_lane(i, plan.lanes[i], drivers, root, cache, live, stopping, say)))
        for i in range(len(plan.lanes))]

    def kill_live() -> None:
        for running in list(live):
            if running is not None:
                stop_scope(*running)

    interrupted = False
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        interrupted = True
        stopping.set()
        kill_live()
        for thread in threads:
            thread.join(5)
        kill_live()
    finally:
        signal.signal(signal.SIGTERM, previous)
        runs = [run for lane in results for run in lane]
        if plan.mode == 'rerun':
            shutil.rmtree(cache, ignore_errors=True)
        else:
            cleanup(root, runs)

    failing = sorted(((run, classify(run)) for run in runs if classify(run).kind == 'fail'),
                     key=lambda pair: (pair[0].slice.backend, pair[1].case))
    for run, outcome in failing:
        backend, case = run.slice.backend, outcome.case
        debug_root = build / 'fuzz-sweep' / 'debug' / backend / str(case)
        print(f'{backend}:{case} artifacts {shown(run.log.parent / run.seen[-1])}, log {shown(run.log)}')
        print(f'{backend}:{case} uncapped, for a debugger: '
              f'{shlex.join(drivers[backend].argv(case, 1, BUDGETS[backend].steps, debug_root))}')
    ok, line = summary(plan, runs, interrupted, build_arg)
    print(line, flush=True)
    return 0 if ok else 130 if interrupted else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('build', help='a configured build directory, such as build/debug')
    parser.add_argument('--long', action='store_true', help=f'{LONG_FACTOR}x the quick budget, for an idle machine')
    parser.add_argument('--seed', type=int, help='repeat the sweep that printed this seed')
    parser.add_argument('--rerun', nargs='+', metavar='BACKEND:CASE', help='rerun failing cases a sweep named')
    args = parser.parse_args(argv)
    if args.rerun and (args.long or args.seed is not None):
        parser.error('--rerun takes no --long or --seed')
    seed = args.seed if args.seed is not None else secrets.randbelow(2**32 - 1) + 1
    if args.rerun:
        print(f'fuzz rerun {" ".join(args.rerun)}', flush=True)
    else:
        print(f'fuzz sweep seed {seed} ({"long" if args.long else "quick"})', flush=True)

    build = Path(args.build).resolve()
    try:
        try:
            listed = subprocess.run(CTEST + ['--show-only=json-v1', '-R', r'^codegen\.fuzz'], cwd=build,
                                    capture_output=True, text=True)
        except OSError as error:
            raise Refused(f'cannot list the tests in {build}: {error}') from error
        if listed.returncode != 0:
            raise Refused(f'ctest --show-only failed in {build}: {listed.stderr.strip()}')
        drivers = inventory(listed.stdout)
        if args.rerun:
            plan = plan_rerun(args.rerun, drivers)
        else:
            plan = plan_sweep(seed, args.long, drivers)
            shape = ', '.join(f'{b} {len(plan.planned[b])}x{BUDGETS[b].steps}' for b in plan.planned)
            minutes = max(sum(map(slice_seconds, lane)) for lane in plan.lanes) / 60
            print(f'planned: {shape} on {len(plan.lanes)} lanes; about {minutes:.0f} min of work, '
                  f'slices under {SLICE_TIMEOUT // 60} min', flush=True)
        return sweep(build, args.build, plan, drivers)
    except Refused as error:
        print(f'fuzz sweep refused: {error}', file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
