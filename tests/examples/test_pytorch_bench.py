#!/usr/bin/env python3
"""Exercise the native comparison worker using only Python's standard library."""

import argparse
import json
import math
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from run_tests import sanitizer_report


class NativeWorker:
    """Line protocol with bounded reads and cleanup even when an assertion fails."""

    def __init__(self, command, directory):
        self.log = directory / "stderr.txt"
        self.stderr = self.log.open("w", encoding="utf-8")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.stderr, text=True, encoding="utf-8")
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read_stdout, daemon=True)
        self.reader.start()

    def read_stdout(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def response(self):
        line = self.lines.get(timeout=40)
        if line is None:
            raise AssertionError("worker exited before response: " + self.log.read_text(encoding="utf-8"))
        return json.loads(line)

    def command(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        return self.response()

    def close(self):
        if self.stderr.closed:
            return
        try:
            if self.process.poll() is None:
                self.process.stdin.write("quit\n")
                self.process.stdin.flush()
            code = self.process.wait(timeout=10)
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=10)
            self.reader.join(timeout=5)
            self.process.stdin.close()
            self.process.stdout.close()
            self.stderr.close()
        errors = self.log.read_text(encoding="utf-8")
        if code != 0 or sanitizer_report(errors):
            raise AssertionError(f"worker exit {code}: {errors}")


class WorkerTests(unittest.TestCase):
    exe = None
    work_dir = None
    compiler = None

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="worker-", dir=self.work_dir)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def command(self, case="matmul-7x13x11", directory=None):
        # Omitting --device also exercises the documented CPU default.
        command = [str(self.exe), "--case", case, "--work-dir", str(directory or self.directory)]
        if self.compiler:
            command.extend(["--compiler", str(self.compiler)])
        return command

    def invoke(self, arguments, commands=""):
        result = subprocess.run([str(self.exe), *arguments], input=commands, capture_output=True,
                                text=True, encoding="utf-8", timeout=40)
        report = sanitizer_report(result.stdout, result.stderr)
        self.assertIsNone(report, f"sanitizer report: {report}")
        return result

    def worker(self, case):
        result = NativeWorker(self.command(case), self.directory)
        self.addCleanup(result.close)
        ready = result.response()
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["case"], case)
        self.assertEqual(ready["device"], "cpu")
        self.assertEqual(ready["device_index"], 0)
        self.assertEqual(ready["dtype"], "float32")
        self.assertNotIn("threads", ready)
        self.assertEqual(ready["schedule"], "default")
        self.assertEqual(ready["byte_order"], "little")
        self.assertTrue(ready["device_name"])
        return result, ready

    def values(self, record):
        path = self.directory / record["file"]
        self.assertEqual(path.parent, self.directory, "worker files must stay in its directory")
        data = path.read_bytes()
        count = math.prod(record["shape"])
        self.assertEqual(len(data), count * 4)
        values = struct.unpack(f"<{count}f", data)
        self.assertTrue(all(math.isfinite(value) for value in values))
        return values

    def run_once(self, worker):
        result = worker.command("run")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(math.isfinite(result["ms"]) and result["ms"] > 0)
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["ms"], result["batch_ms"])

    def test_cases_and_help(self):
        result = self.invoke(["--list"])
        self.assertEqual(result.returncode, 0, result.stderr)
        entries = json.loads(result.stdout)
        actual = {entry["name"]: (entry["kind"], entry["shape"]) for entry in entries}
        expected = {
            f"matmul-{m}x{k}x{n}": ("matmul", [m, k, n])
            for m, k, n in [(7, 13, 11), (9, 21, 13), (63, 127, 95), (63, 257, 65),
                            (192, 257, 160), (127, 129, 65), (256, 256, 256),
                            (512, 512, 512), (1024, 1024, 1024)]
        }
        expected.update({"softmax-64x256": ("softmax", [64, 256]),
                         "cross-entropy-64x256": ("cross_entropy", [64, 256]),
                         "layernorm-64x256": ("layernorm", [64, 256]),
                         "mlp-32x64x128x10": ("mlp", [32, 64, 128, 10])})
        self.assertEqual(len(entries), 13)
        self.assertEqual(actual, expected)
        result = self.invoke(["--help"])
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("run", "check", "quit"):
            self.assertIn(command, result.stdout)

    def test_malformed_cli_fails(self):
        valid = self.command()[1:]
        for arguments in [[], ["--unknown"], ["--case"], ["--work-dir"],
                          [*valid, "--device", "other"], [*valid, "--device-index", "-1"],
                          [*valid, "--device-index", "1x"], [*valid, "--device-index", "2147483648"],
                          [*valid, "--case", "missing"], [*valid, "--compiler", ""]]:
            with self.subTest(arguments=arguments):
                result = self.invoke(arguments)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("pytorch_bench:", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_matmul_matches_independent_full_reference(self):
        worker, ready = self.worker("matmul-7x13x11")
        inputs = {entry["name"]: self.values(entry) for entry in ready["inputs"]}
        self.assertEqual(set(inputs), {"a", "b"})
        self.assertEqual(len(ready["outputs"]), 1)
        self.assertEqual(ready["outputs"][0]["shape"], [7, 11])
        self.run_once(worker)
        self.assertEqual(worker.command("check"), {"status": "ok"})
        actual = self.values(ready["outputs"][0])
        for row in range(7):
            for column in range(11):
                expected = math.fsum(inputs["a"][row * 13 + k] * inputs["b"][k * 11 + column]
                                     for k in range(13))
                self.assertAlmostEqual(actual[row * 11 + column], expected,
                                       delta=2e-4 + 2e-4 * abs(expected))

    def test_mlp_exports_all_parameters_without_overwriting_inputs(self):
        worker, ready = self.worker("mlp-32x64x128x10")
        inputs = {entry["name"]: entry for entry in ready["inputs"]}
        outputs = {entry["name"]: entry for entry in ready["outputs"]}
        self.assertEqual(set(inputs), {"x", "labels", "w1", "b1", "w2", "b2"})
        self.assertEqual(set(outputs), {"loss", "w1", "b1", "w2", "b2"})
        self.assertEqual({name: entry["shape"] for name, entry in outputs.items()},
                         {"loss": [], "w1": [64, 128], "b1": [128], "w2": [128, 10], "b2": [10]})
        initial_files = {entry["file"]: (self.directory / entry["file"]).read_bytes()
                         for entry in ready["inputs"]}
        self.assertFalse(set(initial_files) & {entry["file"] for entry in ready["outputs"]})
        previous = {name: self.values(inputs[name]) for name in outputs if name != "loss"}
        for step in range(2):
            with self.subTest(step=step):
                self.run_once(worker)
                self.assertEqual(worker.command("check"), {"status": "ok"})
                exported = {name: self.values(entry) for name, entry in outputs.items()}
                self.assertGreater(exported["loss"][0], 0)
                for name in previous:
                    self.assertNotEqual(exported[name], previous[name], f"{name} did not update")
                    previous[name] = exported[name]
                for filename, original in initial_files.items():
                    self.assertEqual((self.directory / filename).read_bytes(), original,
                                     f"initial input overwritten: {filename}")

    def test_neural_operations_match_full_stdlib_references(self):
        root = self.directory
        for case in ("softmax-64x256", "cross-entropy-64x256", "layernorm-64x256"):
            with self.subTest(case=case):
                self.directory = root / case
                self.directory.mkdir()
                worker, ready = self.worker(case)
                inputs = {entry["name"]: self.values(entry) for entry in ready["inputs"]}
                rows, columns = ready["shape"]
                expected = []
                for row in range(rows):
                    values = inputs["x"][row * columns:(row + 1) * columns]
                    if ready["kind"] == "layernorm":
                        average = math.fsum(values) / columns
                        variance = math.fsum((value - average) ** 2 for value in values) / columns
                        expected.extend((value - average) / math.sqrt(variance + 1e-5) *
                                        inputs["gain"][i] + inputs["bias"][i]
                                        for i, value in enumerate(values))
                    else:
                        highest = max(values)
                        denominator = math.fsum(math.exp(value - highest) for value in values)
                        log_denominator = math.log(denominator)
                        if ready["kind"] == "softmax":
                            expected.extend(math.exp(value - highest - log_denominator) for value in values)
                        else:
                            label = int(inputs["labels"][row])
                            expected.append(log_denominator + highest - values[label])
                if ready["kind"] == "cross_entropy":
                    expected = [math.fsum(expected) / rows]
                self.run_once(worker)
                self.assertEqual(worker.command("check"), {"status": "ok"})
                actual = self.values(ready["outputs"][0])
                self.assertEqual(len(actual), len(expected))
                for index, (got, want) in enumerate(zip(actual, expected)):
                    self.assertAlmostEqual(got, want, delta=2e-4 + 2e-4 * abs(want),
                                           msg=f"{case} element {index}")
                worker.close()

    def test_batch_training_advances_exactly_n_steps(self):
        captures = []
        for name, commands in (("single", "run\nrun\nrun\ncheck\nquit\n"),
                               ("batch", "run 3\ncheck\nquit\n")):
            directory = self.directory / name
            directory.mkdir()
            result = self.invoke(self.command("mlp-32x64x128x10", directory)[1:], commands)
            self.assertEqual(result.returncode, 0, result.stderr)
            messages = [json.loads(line) for line in result.stdout.splitlines()]
            ready = messages[0]
            captures.append({entry["name"]: (directory / entry["file"]).read_bytes()
                             for entry in ready["outputs"]})
            if name == "batch":
                self.assertEqual(len(messages), 3)
                timing = messages[1]
                self.assertEqual(timing["calls"], 3)
                self.assertGreater(timing["batch_ms"], 0)
                self.assertAlmostEqual(timing["ms"] * 3, timing["batch_ms"], delta=1e-9)
        self.assertEqual(set(captures[0]), {"loss", "w1", "b1", "w2", "b2"})
        self.assertEqual(captures[0], captures[1])

    def test_invalid_commands_fail(self):
        for command, expected in [("check", "check requires at least one run"),
                                  ("not-a-command", "unknown command")]:
            with self.subTest(command=command):
                result = self.invoke(self.command()[1:], command + "\n")
                self.assertEqual(result.returncode, 1, result.stderr)
                lines = [json.loads(line) for line in result.stdout.splitlines()]
                self.assertEqual(len(lines), 1)
                self.assertEqual(lines[0]["status"], "ready")
                self.assertIn(expected, result.stderr)
        for command in ("run 0", "run -1", "run x", "run 1x", "run 100001", "run 2 extra"):
            with self.subTest(command=command):
                result = self.invoke(self.command()[1:], command + "\n")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("pytorch_bench:", result.stderr)
                self.assertEqual(len(result.stdout.splitlines()), 1)

    def test_driver_optional_dependency(self):
        driver = ROOT / "examples/benchmarks/compare_pytorch.py"
        base = [sys.executable, "-S", str(driver), "--exe", str(self.exe)]
        # -S hides site-packages even if the developer has torch installed.
        result = subprocess.run(base + ["--list"], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)), 13)
        result = subprocess.run(base + ["--devices", "cpu", "--case", "matmul-7x13x11"],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Optional dependency PyTorch is unavailable", result.stderr)

    @staticmethod
    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--exe", type=Path, required=True)
        parser.add_argument("--work-dir", type=Path, required=True)
        parser.add_argument("--compiler", type=Path)
        options = parser.parse_args()
        WorkerTests.exe = options.exe.resolve()
        WorkerTests.work_dir = options.work_dir.resolve()
        WorkerTests.compiler = options.compiler
        WorkerTests.work_dir.mkdir(parents=True, exist_ok=True)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(WorkerTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(WorkerTests.main())
