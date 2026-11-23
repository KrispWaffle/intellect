"""Forced partitions of headroom.cpp's programs against Default.

  python3 sweep.py plan  <program> <work-dir> cpu|cuda train|infer [plan-only]
  python3 sweep.py time  <program> <work-dir> cpu|cuda train|infer <pass>
  python3 sweep.py refs  <program> <work-dir> <intellect> <libcupti_kernels.so>
  python3 sweep.py confirm <program> <work-dir> cpu|cuda train|infer <variant>...

<program> is headroom.cpp compiled by a build with knobs.patch applied.

plan runs Default once with INTELLECT_PARTITION_LOG to list the partition's
stages and the items a single forced change can touch, then runs every
variant once under the shared quiet lock: the global ones (the store rule's
threshold, a kind of fusion turned off) and one per item (recompute one
stored value, store one value several stages evaluate, split one fusion). It
writes plan-<device>-<program>.csv: each variant's environment, stage count,
whether its stages differ from Default's, and whether its check matches
Default's. A variant whose check differs fails the run. With plan-only, the
variants of a training step only compile, without the GPU lock, and time
checks each timed run's results instead. Each run's log and check stay under
logs/, so a stopped plan starts again where it stopped.

time runs Default and every variant that changed the plan, each in a process
of its own, in holds of the exclusive quiet lock (and the GPU lock on CUDA) of
at most 8 minutes, with Default again every 15 variants and at the end. It
appends pass,device,program,variant,stages,step_ms rows to times.csv.

confirm times each named variant, or env:NAME=VALUE;NAME=VALUE for a
combination, against Default again, alternating the two 10 times each within
one exclusive hold, checks both runs' results against Default's, and appends
device,program,variant,round,default_ms,variant_ms rows to confirm.csv.

refs takes Default apart in one exclusive hold: two passes of C with one
thread and CUDA with graph replay (refs.csv), `intellect --format csv profile`
of each program (profile-<device>-<program>.csv, and on C also on one thread),
the C stages grouped by their one-thread over threaded time
(dispatch-cpu-<program>.txt), and each CUDA program's
kernels as CUPTI records them: per kernel name, launches and GPU time
(kernels-cuda-<program>.csv), and the timeline of a call
(timeline-cuda-<program>.txt).
"""
import collections
import csv
import fcntl
import os
import signal
import statistics
import subprocess
import sys
import time

QUIET = "/tmp/intellect-quiet.lock"
GPU = "/tmp/intellect-gpu.lock"
WANTED = "/tmp/intellect-quiet.wanted"
HOLD_SECONDS = 8 * 60
TIMED_CALLS = 7 * 50
CALLS = 3 + TIMED_CALLS
DEFAULT_EVERY = 15
ROUNDS = 10

GLOBAL = [("saving-0", {"INTELLECT_STORE_SAVING": "0"}),
          ("saving-1", {"INTELLECT_STORE_SAVING": "1"}),
          ("saving-2", {"INTELLECT_STORE_SAVING": "2"}),
          ("saving-8", {"INTELLECT_STORE_SAVING": "8"}),
          ("saving-16", {"INTELLECT_STORE_SAVING": "16"}),
          ("saving-64", {"INTELLECT_STORE_SAVING": "64"}),
          ("saving-never", {"INTELLECT_STORE_SAVING": "never"})]
FUSIONS = ["matmul-epilogue", "reduction-epilogue", "prologue", "view", "row"]
GLOBAL += [("off-" + kind, {"INTELLECT_FUSE_OFF": kind}) for kind in FUSIONS]
GLOBAL += [("off-all", {"INTELLECT_FUSE_OFF": ",".join(FUSIONS)})]


def fail(message):
    print("sweep: " + message, file=sys.stderr)
    sys.exit(1)


def read_log(path):
    stages, items = [], []
    with open(path) as f:
        for line in f:
            words = line.split()
            if words[0] == "stage":
                stages.append(words[1])
            elif words[0] in ("recompute", "store"):
                items.append((words[0] + "-" + words[1],
                              {"INTELLECT_" + words[0].upper(): words[1]}))
            elif words[0] == "unfuse":
                items.append(("unfuse-" + words[2] + "-" + words[1].replace(",", "+"),
                              {"INTELLECT_UNFUSE": words[1]}))
    if not stages:
        fail(path + " lists no stages")
    return stages, items


def run(program, work, device, kind, env, log=None, extra=()):
    full = {k: v for k, v in os.environ.items()
            if not k.startswith("INTELLECT_") and k != "BEAM"}
    full.update(env)
    if log:
        if os.path.exists(log):
            os.remove(log)
        full["INTELLECT_PARTITION_LOG"] = log
    result = subprocess.run([program, device, kind, os.path.join(work, "modules-" + device), *extra],
                            env=full, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        fail(f"{env} exited {result.returncode}: {result.stderr.strip()}")
    _, _, step_ms, check = result.stdout.strip().split(",")
    return float(step_ms), [float(v) for v in check.split()]


def matches(check, reference, kind):
    if len(check) != len(reference):
        return False
    if kind == "train":
        return all(abs(a - b) <= 1e-4 * abs(b) for a, b in zip(check, reference))
    return abs(check[0] - reference[0]) <= 1e-3 and abs(check[1] - reference[1]) <= 1e-4 * reference[1]


def plan(program, work, device, kind, plan_only=False):
    if plan_only and kind != "train":
        fail("plan-only compiles a training step; inference compiles at its first call")
    logs = os.path.join(work, "logs")
    os.makedirs(logs, exist_ok=True)

    def checked(name, env):
        log = os.path.join(logs, f"{device}-{kind}-{name}.txt")
        done = log + ".check"
        compile_only = plan_only and name != "default"
        locks = [QUIET] + ([GPU] if device == "cuda" and not compile_only else [])
        if not os.path.exists(done):
            with locked(locks, exclusive=False):
                _, check = run(program, work, device, kind, env, log,
                               ["plan-only"] if compile_only else [])
            with open(done, "w") as f:
                f.write(" ".join(repr(v) for v in check))
        with open(done) as f:
            return log, [float(v) for v in f.read().split()]

    log, reference = checked("default", {})
    default_stages, items = read_log(log)
    rows = [("default", {}, len(default_stages), False, reference, True)]
    for name, env in GLOBAL + items:
        if name == "off-row" and device != "cuda":
            continue
        log, check = checked(name, env)
        stages, _ = read_log(log)
        ok = matches(check, reference, kind) if check else None
        rows.append((name, env, len(stages), stages != default_stages,
                     check, ok))
        print(name, len(stages), rows[-1][3], ok, flush=True)
    with open(os.path.join(work, f"plan-{device}-{kind}.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["variant", "env", "stages", "changed", "check", "matches_default"])
        for name, env, stages, changed, check, ok in rows:
            out.writerow([name, " ".join(f"{k}={v}" for k, v in env.items()), stages,
                          int(changed), " ".join(repr(v) for v in check),
                          "" if ok is None else int(ok)])
    bad = [r[0] for r in rows if r[5] is False]
    if bad:
        fail("checks differ from Default's: " + " ".join(bad))


STALE_WANTED_SECONDS = 45 * 60


def wanted_age():
    try:
        return time.time() - os.stat(WANTED).st_mtime
    except FileNotFoundError:
        return None


def announce_timer():
    while True:
        try:
            os.close(os.open(WANTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return
        except FileExistsError:
            age = wanted_age()
            if age is not None and age > STALE_WANTED_SECONDS:
                os.remove(WANTED)
            elif age is not None:
                time.sleep(5)


class locked:
    def __init__(self, paths, exclusive):
        self.paths, self.exclusive, self.files = paths, exclusive, []

    def __enter__(self):
        if self.exclusive:
            announce_timer()
        else:
            while (age := wanted_age()) is not None and age < STALE_WANTED_SECONDS:
                time.sleep(5)
        for i, path in enumerate(self.paths):
            f = open(path, "a")
            fcntl.flock(f, fcntl.LOCK_EX if self.exclusive or i > 0 else fcntl.LOCK_SH)
            self.files.append(f)
        return self

    def __exit__(self, *exc):
        for f in reversed(self.files):
            f.close()
        if self.exclusive:
            os.remove(WANTED)


def time_pass(program, work, device, kind, number):
    with open(os.path.join(work, f"plan-{device}-{kind}.csv")) as f:
        rows = [r for r in csv.DictReader(f)]
    env = {r["variant"]: dict(kv.split("=", 1) for kv in r["env"].split()) for r in rows}
    stages = {r["variant"]: r["stages"] for r in rows}
    order = []
    for i, name in enumerate(r["variant"] for r in rows if r["changed"] == "1"):
        if i % DEFAULT_EVERY == 0:
            order.append("default")
        order.append(name)
    order.append("default")
    locks = [QUIET] + ([GPU] if device == "cuda" else [])
    reference = next(float_list(r["check"]) for r in rows if r["variant"] == "default")
    wrong = []
    results = os.path.join(work, "times.csv")
    fresh = not os.path.exists(results)
    with open(results, "a", newline="") as f:
        out = csv.writer(f)
        if fresh:
            out.writerow(["pass", "device", "program", "variant", "stages", "step_ms", "load"])
        while order:
            with locked(locks, exclusive=True):
                start = time.time()
                while order and time.time() - start < HOLD_SECONDS:
                    name = order.pop(0)
                    step_ms, check = run(program, work, device, kind, env[name])
                    if not matches(check, reference, kind):
                        wrong.append(name)
                    load = open("/proc/loadavg").read().split()[0]
                    out.writerow([number, device, kind, name, stages[name], step_ms, load])
                    f.flush()
            time.sleep(2)
    if wrong:
        fail("checks differ from Default's: " + " ".join(wrong))


def float_list(text):
    return [float(v) for v in text.split()]


def confirm(program, work, device, kind, names):
    with open(os.path.join(work, f"plan-{device}-{kind}.csv")) as f:
        rows = list(csv.DictReader(f))
    env = {r["variant"]: dict(kv.split("=", 1) for kv in r["env"].split()) for r in rows}
    reference = next(float_list(r["check"]) for r in rows if r["variant"] == "default")

    def environment(name):
        if name.startswith("env:"):
            return dict(kv.split("=", 1) for kv in name[4:].split(";"))
        return env[name]
    locks = [QUIET] + ([GPU] if device == "cuda" else [])
    results = os.path.join(work, "confirm.csv")
    fresh = not os.path.exists(results)
    with open(results, "a", newline="") as f:
        out = csv.writer(f)
        if fresh:
            out.writerow(["device", "program", "variant", "round", "default_ms", "variant_ms"])
        for name in names:
            block = []
            with locked(locks, exclusive=True):
                for number in range(ROUNDS):
                    default_ms, default_check = run(program, work, device, kind, {})
                    variant_ms, check = run(program, work, device, kind, environment(name))
                    if not (matches(default_check, reference, kind) and matches(check, reference, kind)):
                        fail(f"{name}: checks differ from Default's")
                    block.append([device, kind, name, number, default_ms, variant_ms])
            out.writerows(block)
            f.flush()
            time.sleep(2)


def refs(program, work, intellect, cupti):
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headroom.cpp")
    os.makedirs(work, exist_ok=True)
    with locked([QUIET, GPU], exclusive=True), open(os.path.join(work, "refs.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["pass", "device", "program", "mode", "step_ms"])
        for number in (1, 2):
            for device, mode in (("cpu", ""), ("cpu", "one-thread"), ("cuda", ""), ("cuda", "graphs")):
                for kind in ("train", "infer"):
                    step_ms, _ = run(program, work, device, kind, {}, extra=[mode] if mode else [])
                    out.writerow([number, device, kind, mode or "default", step_ms])
                    f.flush()
        for kind in ("train", "infer"):
            for device, mode in (("cpu", ""), ("cpu", "one-thread"), ("cuda", "")):
                name = f"profile-{device}-{kind}{'-' + mode if mode else ''}.csv"
                with open(os.path.join(work, name), "w") as profile:
                    subprocess.run([intellect, "--format", "csv", "profile", source, device, kind,
                                    os.path.join(work, "modules-cpu"), *([mode] if mode else [])],
                                   stdout=profile, stderr=subprocess.DEVNULL, check=True, timeout=600)
            write_dispatch(work, kind)
            records = os.path.join(work, f"cupti-{kind}.csv")
            env = {"CUDA_INJECTION64_PATH": cupti, "CUPTI_KERNELS_OUT": records}
            run(program, work, "cuda", kind, env)
            with open(records) as raw:
                launches = sorted(((int(r["start_ns"]), int(r["end_ns"]), r["name"])
                                   for r in csv.DictReader(raw)))
            os.remove(records)
            write_kernels(work, kind, launches)


def write_dispatch(work, kind):
    def stage_us(name):
        with open(os.path.join(work, name)) as f:
            return {r["kernel"]: 1e3 * float(r["mean_ms"])
                    for r in csv.DictReader(f) if r["kind"] == "stage"}

    threaded = stage_us(f"profile-cpu-{kind}.csv")
    alone = stage_us(f"profile-cpu-{kind}-one-thread.csv")
    if threaded.keys() != alone.keys():
        fail(f"the one-thread profile of {kind} has other stages")
    total = sum(threaded.values())
    with open(os.path.join(work, f"dispatch-cpu-{kind}.txt"), "w") as f:
        f.write(f"{len(threaded)} stages, us per call: {total:.0f} on the default threads, "
                f"{sum(alone.values()):.0f} on one\n"
                "stages by speedup (one thread over threaded): count, threaded us (share), one-thread us\n")
        for low, high in ((0, 0.9), (0.9, 1.2), (1.2, 2), (2, 4), (4, float("inf"))):
            names = [k for k in threaded if low <= alone[k] / threaded[k] < high]
            spent = sum(threaded[k] for k in names)
            f.write(f"  {low} to {high}: {len(names)}, {spent:.0f} ({100 * spent / total:.0f}%), "
                    f"{sum(alone[k] for k in names):.0f}\n")


def write_kernels(work, kind, launches):
    kernels = collections.defaultdict(list)
    for start, end, name in launches:
        kernels[name].append(end - start)
    with open(os.path.join(work, f"kernels-cuda-{kind}.csv"), "w", newline="") as summary:
        rows = csv.writer(summary)
        rows.writerow(["kernel", "launches", "total_us", "mean_us", "min_us"])
        for name, ns in kernels.items():
            rows.writerow([name, len(ns), sum(ns) / 1e3, sum(ns) / len(ns) / 1e3, min(ns) / 1e3])
    per_call = len(launches) // CALLS
    if per_call * CALLS != len(launches):
        fail(f"{len(launches)} launches are not {CALLS} calls of the same launches")
    calls = [launches[i:i + per_call] for i in range(0, len(launches), per_call)][-TIMED_CALLS:]
    span = [(c[-1][1] - c[0][0]) / 1e3 for c in calls]
    busy = [sum(end - start for start, end, _ in c) / 1e3 for c in calls]
    gaps = [(b[0] - a[1]) / 1e3 for c in calls for a, b in zip(c, c[1:])]
    idle = [(b[0][0] - a[-1][1]) / 1e3 for a, b in zip(calls, calls[1:])]
    with open(os.path.join(work, f"timeline-cuda-{kind}.txt"), "w") as f:
        f.write(f"medians over the last {TIMED_CALLS} calls of {per_call} launches, in us\n"
                f"first launch start to last launch end: {statistics.median(span):.1f}\n"
                f"kernel time: {statistics.median(busy):.1f}\n"
                f"gap between two launches of a call: {statistics.median(gaps):.2f}\n"
                f"idle GPU between calls: {statistics.median(idle):.1f}\n")


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    if len(sys.argv) < 6 or sys.argv[1] not in ("plan", "time", "refs", "confirm"):
        fail(__doc__)
    if sys.argv[1] == "refs":
        refs(*sys.argv[2:6])
        return
    program, work, device, kind = sys.argv[2:6]
    if sys.argv[1] == "confirm":
        confirm(program, work, device, kind, sys.argv[6:])
        return
    if sys.argv[1] == "plan":
        plan(program, work, device, kind, sys.argv[6:] == ["plan-only"])
    else:
        time_pass(program, work, device, kind, sys.argv[6])


if __name__ == "__main__":
    main()
