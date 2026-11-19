import fcntl
import importlib.util
import json
import os
import shlex
import shutil
import sys
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fuzz_sweep", ROOT / "scripts/fuzz_sweep.py")
fs = importlib.util.module_from_spec(spec)
# dataclasses resolve the module's string annotations through sys.modules.
sys.modules["fuzz_sweep"] = fs
spec.loader.exec_module(fs)

SCRATCH = None

FAKE_FUZZER = r'''
import fcntl, os, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
def value(flag):
    return args[args.index(flag) + 1]

backend = os.environ["FAKE_BACKEND"]
seed, cases, steps = int(value("--seed")), int(value("--cases")), int(value("--steps"))
root = Path(value("--work-root"))
modes = dict(m.partition(":")[::2] for m in os.environ["FAKE_MODE"].split(","))
events = Path(os.environ["FAKE_EVENTS"])
with open(events, "a") as log:
    log.write(f"{time.time()} {backend} {seed} {cases} {steps}\n")

def refuse(why):
    print(f"fake refuses: {why}", flush=True)
    sys.exit(1)

if os.environ.get("FAKE_CAPPED") != "1":
    refuse("not under the memory cap")
locks = ["intellect-quiet.lock"] + (["intellect-gpu.lock"] if os.environ["FAKE_GPU"] == "1" else [])
for name in locks:
    with open(Path(os.environ["FAKE_LOCK_DIR"]) / name, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
    refuse(f"{name} is not held")
if "--require-families" in args:
    refuse("no graph drew attention")
jit = Path(os.environ["XDG_CACHE_HOME"]) / "intellect" / "jit"
jit.mkdir(parents=True, exist_ok=True)
(jit / f"{backend}-{seed}.o").write_text("kernel")

if "skip" in modes:
    print(f"{backend} unavailable: no adapter", flush=True)
    sys.exit(int(modes["skip"]))
if "exit" in modes:
    sys.exit(int(modes["exit"]))
if "early" in modes:
    print("Graph fuzz failure: rejection case broke", file=sys.stderr, flush=True)
    sys.exit(1)
(root / "rejection").mkdir(parents=True, exist_ok=True)
for name in ["pinned-seed-777"] + [f"seed-{s}" for s in range(seed, seed + cases)] + [f"blocked-matmul-seed-{seed}"]:
    case = name.rsplit("-", 1)[1]
    small = name.startswith("seed-")
    if small and modes.get("drop") == case:
        continue
    for _ in range(2 if small and modes.get("repeat") == case else 1):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "graph.txt").write_text(f"--seed {case} --cases 1 --steps {steps}\n")
        print(f"Graph {name} steps={steps} artifacts={root / name}", flush=True)
    if small and modes.get("hang") == case:
        child = subprocess.Popen(["sleep", "60"], start_new_session=True)
        events.with_name("hang.pid").write_text(f"{child.pid} {os.getpgid(child.pid)} {os.getpgid(0)}")
        time.sleep(60)
    if modes.get("fail") in (name, case if small else name):
        print(f"Graph fuzz failure: {name} c-default-optimized reference: 3 ulps", file=sys.stderr, flush=True)
        sys.exit(1)
if "nosuccess" not in modes:
    said = modes.get("as", backend)
    if said == "cpu":
        print(f"Graph fuzz: {cases} small graphs + 1 blocked matmul, 9 checks")
    else:
        print(f"GPU graph fuzz on {said}: {cases} graphs + 1 blocked matmul, 9 runs")
'''

FAKE_CAP = '''
import os, sys, time
time.sleep(float(os.environ.get("FAKE_CAP_DELAY", "0")))
os.environ["FAKE_CAPPED"] = "1"
os.environ["FAKE_UNIT"] = sys.argv[1]
os.execvp(sys.argv[2], sys.argv[2:])
'''

# A scope holds every process started in it, whatever its process group. The
# fake's scope is every process whose environment names the unit.
FAKE_SYSTEMCTL = r'''
import os, signal, sys, time
from pathlib import Path

unit = b"FAKE_UNIT=" + sys.argv[-1].removesuffix(".scope").encode()
members = []
for proc in Path("/proc").iterdir():
    try:
        if proc.name.isdigit() and unit in (proc / "environ").read_bytes().split(b"\0"):
            members.append(int(proc.name))
    except OSError:
        pass
for pid in members:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False

while any(alive(pid) for pid in members):
    time.sleep(0.01)
'''

FAKE_CTEST = '''
import sys
print(open(sys.argv[1]).read())
'''

TEST_BUDGETS = {"cpu": fs.Budget(steps=4, per_slice=4, quick=8, seconds_per_case=0.01),
                "cuda": fs.Budget(steps=4, per_slice=4, quick=8, seconds_per_case=0.01)}

B = "/repo/build/debug"
REGISTERED = {"tests": [
    {"name": "codegen.fuzz",
     "command": [f"{B}/tests/codegen/intellect_graph_fuzz_tests", "--work-root", f"{B}/fuzz-work/Debug",
                 "--cc", "/usr/bin/gcc", "--seed", "20261023", "--cases", "16", "--steps", "8",
                 "--require-families", "--clang", "/usr/bin/clang", "--require-llvm"],
     "properties": [{"name": "ENVIRONMENT", "value": ["PYTHONDONTWRITEBYTECODE=1"]},
                    {"name": "LABELS", "value": ["codegen", "fuzz"]},
                    {"name": "WORKING_DIRECTORY", "value": B}]},
    {"name": "codegen.fuzz.cuda",
     "command": ["/venv/bin/python", "/repo/tools/run_cuda_test.py", "--bin-dir", "/usr/local/cuda-12.9/bin",
                 "--cache", f"{B}/cuda-cache/Debug", "--hardware", "--require", "--",
                 f"{B}/tests/codegen/intellect_graph_fuzz_gpu_tests", "--backend", "cuda",
                 "--work-root", f"{B}/fuzz-gpu-work/Debug/cuda", "--seed", "20261023", "--cases", "64",
                 "--steps", "16", "--require-families", "--require"],
     "properties": [{"name": "ENVIRONMENT", "value": ["PYTHONDONTWRITEBYTECODE=1"]},
                    {"name": "RESOURCE_GROUPS", "value": [{"requirements": [{".type": "gpu", "slots": 1}]}]},
                    {"name": "SKIP_RETURN_CODE", "value": 77},
                    {"name": "WORKING_DIRECTORY", "value": B}]},
]}


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


class Sweep(unittest.TestCase):
    def setUp(self):
        self.dir = SCRATCH / self.id().rsplit(".", 1)[-1]
        shutil.rmtree(self.dir, ignore_errors=True)
        self.build = self.dir / "build"
        self.locks = self.dir / "locks"
        self.events = self.dir / "events.txt"
        for directory in (self.build, self.locks):
            directory.mkdir(parents=True)

    def registered(self, behaviours, without=None):
        tests = []
        for backend, mode in behaviours.items():
            gpu = backend != "cpu"
            command = [sys.executable, str(SCRATCH / "fake_fuzzer.py"), "--work-root", "registered",
                       "--seed", "20261023", "--cases", "16", "--steps", "8", "--require-families"]
            if without:
                del command[command.index(without):command.index(without) + 2]
            properties = [{"name": "ENVIRONMENT",
                           "value": [f"FAKE_BACKEND={backend}", f"FAKE_MODE={mode}", f"FAKE_GPU={int(gpu)}",
                                     f"FAKE_LOCK_DIR={self.locks}", f"FAKE_EVENTS={self.events}"]},
                          {"name": "WORKING_DIRECTORY", "value": str(self.build)}]
            if gpu:
                properties.append({"name": "RESOURCE_GROUPS",
                                   "value": [{"requirements": [{".type": "gpu", "slots": 1}]}]})
            tests.append({"name": fs.registered_name(backend), "command": command, "properties": properties})
        return json.dumps({"kind": "ctestInfo", "tests": tests})

    def sweep(self, behaviours, *args, without=None, out=None, **constants):
        listing = self.dir / "ctest.json"
        listing.write_text(self.registered(behaviours, without))
        patches = {"LOCK_DIR": self.locks, "MEMORY_CAP": [sys.executable, str(SCRATCH / "fake_cap.py"), "{unit}"],
                   "SYSTEMCTL": [sys.executable, str(SCRATCH / "fake_systemctl.py")],
                   "CTEST": [sys.executable, str(SCRATCH / "fake_ctest.py"), str(listing)],
                   "BUDGETS": TEST_BUDGETS, "CPU_LANES": 2, "WANTED_POLL": 0.05, **constants}
        out, err = out or StringIO(), StringIO()
        with mock.patch.multiple(fs, **patches), redirect_stdout(out), redirect_stderr(err):
            code = fs.main([str(self.build), *(args or ("--seed", "1"))])
        return code, out.getvalue().splitlines(), err.getvalue()

    def starts(self, backend=None):
        if not self.events.exists():
            return []
        rows = [line.split() for line in self.events.read_text().splitlines()]
        return [(float(t), b, int(first), int(cases)) for t, b, first, cases, _ in rows
                if backend in (None, b)]

    def kept(self, root):
        return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())

    def test_passing_sweep_prints_seed_first_and_leaves_nothing(self):
        code, out, err = self.sweep({"cpu": "pass", "cuda": "pass"})
        self.assertEqual(code, 0, out + [err])
        self.assertEqual(out[0], "fuzz sweep seed 1 (quick)")
        self.assertEqual(out[-1], "fuzz sweep seed 1, quick: cpu 8, cuda 8 cases: pass")
        self.assertEqual(sorted((b, first, cases) for _, b, first, cases in self.starts()),
                         [("cpu", 1, 4), ("cpu", 5, 4), ("cuda", 1, 4), ("cuda", 5, 4)])
        self.assertFalse((self.build / "fuzz-sweep").exists())

    def test_failing_case_names_its_rerun_resumes_and_keeps_only_its_artifacts(self):
        code, out, _ = self.sweep({"cpu": "fail:6", "cuda": "pass"})
        self.assertEqual(code, 1)
        self.assertRegex(out[-1], r"^fuzz sweep seed 1, quick: cpu 8, cuda 8 cases: FAIL; rerun python3 "
                                  r"\S*fuzz_sweep\.py \S+ --rerun cpu:6$")
        self.assertIn(("cpu", 7, 2), [(b, first, cases) for _, b, first, cases in self.starts("cpu")])
        self.assertEqual(self.kept(self.build / "fuzz-sweep" / "1"), ["cpu/5/log.txt", "cpu/5/seed-6/graph.txt"])
        debugger = next(line for line in out if line.startswith("cpu:6 uncapped, for a debugger: "))
        self.assertIn("--seed 6 --cases 1 --steps 4", debugger)
        self.assertNotIn("--require-families", debugger)
        self.assertTrue(any(line.startswith("cpu:6 artifacts ") and "seed-6" in line for line in out))

    def test_failing_blocked_matmul_ends_its_slice(self):
        code, out, _ = self.sweep({"cpu": "fail:blocked-matmul-seed-5", "cuda": "pass"})
        self.assertEqual(code, 1)
        self.assertTrue(out[-1].endswith("--rerun cpu:5"), out[-1])
        self.assertEqual(sorted(first for _, _, first, _ in self.starts("cpu")), [1, 5])
        self.assertEqual(self.kept(self.build / "fuzz-sweep" / "1"),
                         ["cpu/5/blocked-matmul-seed-5/graph.txt", "cpu/5/log.txt"])

    def test_exit_zero_after_running_less_than_planned_fails(self):
        for mode, why, count in (("drop:6", "exited 0 after 4 of 5 graphs", "cpu 7/8"),
                                 ("repeat:6", "exited 0 with a repeated or unplanned graph", "cpu 8"),
                                 ("nosuccess", "exited 0 without its success line", "cpu 8")):
            with self.subTest(mode):
                self.setUp()
                code, out, _ = self.sweep({"cpu": mode, "cuda": "pass"})
                self.assertEqual(code, 1)
                self.assertEqual(out[-1], f"fuzz sweep seed 1, quick: {count}, cuda 8 cases: FAIL; cpu short: {why}")

    def test_unavailable_backend_fails_the_sweep(self):
        for mode, why in (("skip:77", "cuda unavailable: no adapter"), ("skip:1", "cuda unavailable: no adapter"),
                          ("exit:77", "")):
            with self.subTest(mode):
                self.setUp()
                code, out, _ = self.sweep({"cpu": "pass", "cuda": mode})
                self.assertEqual(code, 1)
                self.assertEqual(out[-1], "fuzz sweep seed 1, quick: cpu 8, cuda 0/8 cases: FAIL; cuda skipped")
                self.assertIn(f"SKIPPED: {why}. The build registers codegen.fuzz.cuda", "\n".join(out))
                self.assertEqual(len(self.starts("cuda")), 1)

    def test_failure_before_the_first_case_is_broken(self):
        code, out, _ = self.sweep({"cpu": "early", "cuda": "pass"})
        self.assertEqual(code, 1)
        self.assertEqual(out[-1], "fuzz sweep seed 1, quick: cpu 0/8, cuda 8 cases: "
                                  "FAIL; cpu broken: Graph fuzz failure: rejection case broke")
        self.assertEqual(len(self.starts("cpu")), 2)

    def test_hang_is_killed_with_its_scope(self):
        code, out, _ = self.sweep({"cpu": "hang:2", "cuda": "pass"}, SLICE_TIMEOUT=2)
        self.assertEqual(code, 1)
        self.assertIn("FAIL case 2: timed out after 2 s", "\n".join(out))
        self.assertTrue(out[-1].startswith("fuzz sweep seed 1, quick: cpu 8, cuda 8 cases: FAIL"), out[-1])
        self.assertTrue(out[-1].endswith("--rerun cpu:2"), out[-1])
        pid, group, fuzzer_group = map(int, (self.dir / "hang.pid").read_text().split())
        self.assertNotEqual(group, fuzzer_group, "the hung fuzzer's child runs in a process group of its own")
        self.assertFalse(alive(pid), "the hung fuzzer's child outlived its slice")

    def test_timeout_before_the_scope_starts_starts_no_fuzzer(self):
        with mock.patch.dict(os.environ, {"FAKE_CAP_DELAY": "3"}):
            code, out, _ = self.sweep({"cpu": "pass", "cuda": "pass"}, "--rerun", "cpu:5", SLICE_TIMEOUT=1)
        self.assertEqual(code, 1, out)
        time.sleep(3)
        self.assertEqual(self.starts(), [], "a fuzzer started after its slice was stopped")

    def test_failing_pinned_case_names_its_rerun_and_stops_its_backend(self):
        code, out, _ = self.sweep({"cpu": "pass", "cuda": "fail:pinned-seed-777"})
        self.assertEqual(code, 1)
        self.assertRegex(out[-1], r"^fuzz sweep seed 1, quick: cpu 8, cuda 0/8 cases: FAIL; rerun python3 "
                                  r"\S*fuzz_sweep\.py \S+ --rerun cuda:777$")
        self.assertEqual(len(self.starts("cuda")), 1)
        self.assertEqual(self.kept(self.build / "fuzz-sweep" / "1"),
                         ["cuda/1/log.txt", "cuda/1/pinned-seed-777/graph.txt"])

    def test_success_line_of_another_backend_is_short(self):
        code, out, _ = self.sweep({"cpu": "pass", "cuda": "as:nerve"})
        self.assertEqual(code, 1)
        self.assertEqual(out[-1], "fuzz sweep seed 1, quick: cpu 8, cuda 4/8 cases: FAIL; "
                                  "cuda short: exited 0 without its success line")

    def test_gpu_wait_leaves_the_quiet_lock_to_a_timing_thread(self):
        waiting, took = threading.Event(), []

        class Watched(StringIO):
            def write(self, text):
                if "waiting for the GPU lock" in text:
                    waiting.set()
                return super().write(text)

        wanted = self.locks / "intellect-quiet.wanted"
        with open(self.locks / "intellect-gpu.lock", "a") as gpu:
            fcntl.flock(gpu, fcntl.LOCK_EX)

            def timing_thread():
                try:
                    if not waiting.wait(5):
                        return
                    wanted.touch()
                    with open(self.locks / "intellect-quiet.lock", "a") as quiet:
                        deadline = time.monotonic() + 5
                        while not took and time.monotonic() < deadline:
                            try:
                                fcntl.flock(quiet, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                took.append(True)
                            except BlockingIOError:
                                time.sleep(0.01)
                    wanted.unlink()
                finally:
                    fcntl.flock(gpu, fcntl.LOCK_UN)

            thread = threading.Thread(target=timing_thread)
            thread.start()
            code, out, _ = self.sweep({"cpu": "pass", "cuda": "pass"}, "--rerun", "cuda:9", out=Watched())
            thread.join()
        self.assertEqual(code, 0, out)
        self.assertTrue(waiting.is_set(), out)
        self.assertTrue(took, "the quiet lock stayed shared while the sweep waited for the GPU lock")

    def test_gpu_wait_starts_as_soon_as_the_gpu_lock_is_free(self):
        waiting, freed = threading.Event(), []

        class Watched(StringIO):
            def write(self, text):
                if "waiting for the GPU lock" in text:
                    waiting.set()
                return super().write(text)

        with open(self.locks / "intellect-gpu.lock", "a") as gpu:
            fcntl.flock(gpu, fcntl.LOCK_EX)

            def holder():
                waiting.wait(5)
                time.sleep(0.2)
                freed.append(time.time())
                fcntl.flock(gpu, fcntl.LOCK_UN)

            thread = threading.Thread(target=holder)
            thread.start()
            code, out, _ = self.sweep({"cpu": "pass", "cuda": "pass"}, "--rerun", "cuda:9", out=Watched(),
                                      WANTED_POLL=10)
            thread.join()
        self.assertEqual(code, 0, out)
        started = self.starts("cuda")[0][0]
        self.assertLess(started - freed[0], 2, "the GPU lane polled instead of waiting on the lock")

    def test_rerun_line_quotes_a_build_path_with_spaces(self):
        plan = fs.Plan(1, "quick", {"cpu": frozenset({6})}, ())
        run = fs.Run(fs.Slice("cpu", 6, 1), 1, ("seed-6",), None, "Graph fuzz failure: x", Path("log.txt"), 0.0)
        _, line = fs.summary(plan, [run], False, "my build/debug")
        self.assertEqual(shlex.split(line.split("; rerun ", 1)[1])[2:], ["my build/debug", "--rerun", "cpu:6"])

    def test_fresh_wanted_file_holds_new_slices(self):
        wanted = self.locks / "intellect-quiet.wanted"
        wanted.touch()
        removed = []
        timer = threading.Timer(0.5, lambda: (wanted.unlink(), removed.append(time.time())))
        timer.start()
        code, out, _ = self.sweep({"cpu": "pass", "cuda": "pass"})
        timer.join()
        self.assertEqual(code, 0)
        self.assertTrue(any("waiting: " in line and "intellect-quiet.wanted" in line for line in out))
        self.assertGreater(min(t for t, *_ in self.starts()), removed[0])

    def test_stale_wanted_file_is_ignored(self):
        wanted = self.locks / "intellect-quiet.wanted"
        wanted.touch()
        stale = time.time() - 46 * 60
        os.utime(wanted, (stale, stale))
        code, out, _ = self.sweep({"cpu": "pass", "cuda": "pass"})
        self.assertEqual(code, 0)
        self.assertFalse(any("waiting" in line for line in out))

    def test_inventory_refuses_what_it_cannot_sweep(self):
        for behaviours, without, why in (({"cpu": "pass", "metal": "pass"}, None, "codegen.fuzz.metal: no sweep budget"),
                                         ({"cuda": "pass"}, None, "registers no codegen.fuzz"),
                                         ({"cpu": "pass"}, "--seed", "codegen.fuzz must pass --seed")):
            with self.subTest(why):
                self.setUp()
                code, out, err = self.sweep(behaviours, without=without)
                self.assertEqual(code, 2)
                self.assertEqual(out, ["fuzz sweep seed 1 (quick)"])
                self.assertIn(why, err)
                self.assertEqual(self.starts(), [])

    def test_rewrites_the_registered_commands(self):
        drivers = fs.inventory(json.dumps(REGISTERED))
        self.assertEqual(sorted(drivers), ["cpu", "cuda"])
        self.assertFalse(drivers["cpu"].gpu)
        self.assertTrue(drivers["cuda"].gpu)
        self.assertEqual(drivers["cpu"].env, {"PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(drivers["cpu"].argv(7, 3, 16, Path("/w")),
                         [f"{B}/tests/codegen/intellect_graph_fuzz_tests", "--work-root", "/w",
                          "--cc", "/usr/bin/gcc", "--seed", "7", "--cases", "3", "--steps", "16",
                          "--clang", "/usr/bin/clang", "--require-llvm"])
        self.assertEqual(drivers["cuda"].argv(9, 128, 16, Path("/w")),
                         ["/venv/bin/python", "/repo/tools/run_cuda_test.py", "--bin-dir", "/usr/local/cuda-12.9/bin",
                          "--cache", f"{B}/cuda-cache/Debug", "--hardware", "--require", "--",
                          f"{B}/tests/codegen/intellect_graph_fuzz_gpu_tests", "--backend", "cuda",
                          "--work-root", "/w", "--seed", "9", "--cases", "128", "--steps", "16", "--require"])

    def test_plan_starts_every_backend_at_the_seed_and_balances_lanes(self):
        drivers = {b: fs.Driver(b, (), {}, Path("."), b != "cpu") for b in ("cpu", "cuda", "nerve", "webgpu")}
        plan = fs.plan_sweep(100, False, drivers)
        self.assertEqual({b: (min(p), len(p)) for b, p in plan.planned.items()},
                         {"cpu": (100, 768), "cuda": (100, 256), "nerve": (100, 256), "webgpu": (100, 1024)})
        self.assertEqual([s.backend for s in plan.lanes[0][:4]], ["webgpu", "nerve", "cuda", "webgpu"])
        self.assertEqual([len(lane) for lane in plan.lanes], [12, 4, 4, 4])
        for b in drivers:
            covered = sorted(c for lane in plan.lanes for s in lane if s.backend == b
                             for c in range(s.first, s.first + s.cases))
            self.assertEqual(covered, sorted(plan.planned[b]))
        self.assertEqual(len(fs.plan_sweep(100, True, drivers).planned["cpu"]), 768 * fs.LONG_FACTOR)

    def test_refuses_to_run_without_the_memory_cap(self):
        for cap in (["false", "--"], [str(SCRATCH / "no-such-cap")]):
            with self.subTest(cap):
                self.setUp()
                code, _, err = self.sweep({"cpu": "pass"}, MEMORY_CAP=cap)
                self.assertEqual(code, 2)
                self.assertIn("memory cap unavailable", err)
                self.assertEqual(self.starts(), [])

    def test_fake_fuzzer_refuses_without_the_cap_or_its_locks(self):
        code, out, _ = self.sweep({"cpu": "pass"}, MEMORY_CAP=[])
        self.assertEqual(code, 1)
        self.assertIn("cpu broken: fake refuses: not under the memory cap", out[-1])

        self.setUp()
        with mock.patch.object(fs.Turn, "__enter__", lambda self: ()):
            code, out, _ = self.sweep({"cpu": "pass"})
        self.assertEqual(code, 1)
        self.assertIn("cpu broken: fake refuses: intellect-quiet.lock is not held", out[-1])

        self.setUp()
        quiet_only = fs.Turn.__init__
        with mock.patch.object(fs.Turn, "__init__",
                               lambda self, gpu, say, stopping: quiet_only(self, False, say, stopping)):
            code, out, _ = self.sweep({"cpu": "pass", "cuda": "pass"})
        self.assertEqual(code, 1)
        self.assertIn("cuda broken: fake refuses: intellect-gpu.lock is not held", out[-1])

    def test_rerun_plan(self):
        drivers = fs.inventory(json.dumps(REGISTERED))
        plan = fs.plan_rerun(["cpu:7", "cuda:9", "cpu:7"], drivers)
        self.assertEqual(plan.mode, "rerun")
        self.assertEqual(plan.planned, {"cpu": frozenset({7}), "cuda": frozenset({9})})
        self.assertEqual(plan.lanes, ((fs.Slice("cuda", 9, 1),), (fs.Slice("cpu", 7, 1),)))
        for key in ("metal:1", "cpu:x", "cpu"):
            with self.subTest(key), self.assertRaises(fs.Refused):
                fs.plan_rerun([key], drivers)

    def test_rerun_runs_each_key_and_keeps_its_artifacts(self):
        code, out, _ = self.sweep({"cpu": "fail:7", "cuda": "pass"}, "--rerun", "cpu:7", "cuda:9")
        self.assertEqual(code, 1)
        self.assertEqual(out[0], "fuzz rerun cpu:7 cuda:9")
        self.assertEqual(out[-1], "fuzz rerun cpu:7 cuda:9: FAIL; cpu:7 failed")
        self.assertEqual(sorted((b, first, cases) for _, b, first, cases in self.starts()),
                         [("cpu", 7, 1), ("cuda", 9, 1)])
        kept = self.kept(self.build / "fuzz-sweep" / "rerun")
        for path in ("cpu/7/seed-7/graph.txt", "cuda/9/seed-9/graph.txt", "cuda/9/blocked-matmul-seed-9/graph.txt"):
            self.assertIn(path, kept)
        self.assertFalse(any(path.startswith("cache/") for path in kept))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: test_fuzz_sweep.py SCRATCH_DIR")
    SCRATCH = Path(sys.argv.pop(1)).resolve()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for name, text in (("fake_fuzzer.py", FAKE_FUZZER), ("fake_cap.py", FAKE_CAP), ("fake_ctest.py", FAKE_CTEST),
                       ("fake_systemctl.py", FAKE_SYSTEMCTL)):
        (SCRATCH / name).write_text(text)
    unittest.main()
