#!/usr/bin/env python3
"""Test comparison/report orchestration without importing the optional torch package."""

from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
import queue
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pytorch_comparison", ROOT / "examples/benchmarks/compare_pytorch.py")
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


class FakeTensor:
    """Only the tensor operations used by full-output validation, implemented in stdlib."""

    def __init__(self, values, shape=None):
        self.values = list(values)
        self.shape = tuple(shape if shape is not None else [len(self.values)])

    def clone(self):
        return FakeTensor(self.values, self.shape)

    def reshape(self, shape):
        if math.prod(shape) != len(self.values):
            raise ValueError("shape mismatch")
        return FakeTensor(self.values, shape)

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, _):
        return self

    def __sub__(self, other):
        return FakeTensor([a - b for a, b in zip(self.values, other.values)], self.shape)

    def abs(self):
        return FakeTensor([abs(value) for value in self.values], self.shape)

    def max(self):
        return FakeTensor([max(self.values)], [])

    def item(self):
        if len(self.values) != 1:
            raise ValueError("not a scalar")
        return self.values[0]

    def all(self):
        return all(self.values)


class FakeTorch:
    float32 = "float32"

    def __init__(self):
        self.assertions = 0
        self.inference_entries = 0
        self.inference_exits = 0
        self.inference_active = False
        self.testing = SimpleNamespace(assert_close=self.assert_close)
        self.cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)

    @staticmethod
    def frombuffer(data, dtype):
        assert dtype == FakeTorch.float32
        return FakeTensor(struct.unpack(f"<{len(data) // 4}f", data))

    @staticmethod
    def tensor(value, dtype):
        assert dtype == FakeTorch.float32
        return FakeTensor([value], [])

    @staticmethod
    def isfinite(value):
        return FakeTensor([math.isfinite(item) for item in value.values], value.shape)

    def assert_close(self, actual, expected, rtol, atol, msg):
        self.assertions += 1
        if actual.shape != expected.shape or len(actual.values) != len(expected.values):
            raise AssertionError(msg("shape mismatch"))
        for got, want in zip(actual.values, expected.values):
            if abs(got - want) > atol + rtol * abs(want):
                raise AssertionError(msg(f"{got} != {want}"))

    @staticmethod
    def device(name):
        return SimpleNamespace(type=name.split(":")[0])

    @contextmanager
    def inference_mode(self):
        if self.inference_active:
            raise AssertionError("inference mode entered more than once")
        self.inference_entries += 1
        self.inference_active = True
        try:
            yield
        finally:
            self.inference_active = False
            self.inference_exits += 1


class DriverTests(unittest.TestCase):
    XML = """<?xml version="1.0"?>
<nvidia_smi_log><driver_version>610.88</driver_version><gpu>
  <product_name>Test GPU</product_name><uuid>GPU-test</uuid>
  <utilization><gpu_util>3 %</gpu_util></utilization>
  <processes><process_info><pid>123456789</pid><type>C+G</type>
    <process_name>desktop &amp; shell</process_name></process_info></processes>
</gpu></nvidia_smi_log>"""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pytorch-driver-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def verifier(self, kind="matmul"):
        torch = FakeTorch()
        workload = DRIVER.TorchWorkload.__new__(DRIVER.TorchWorkload)
        workload.torch = torch
        workload.kind = kind
        workload.inputs = {name: FakeTensor([index + 1.0, index + 1.5])
                           for index, name in enumerate(("w1", "b1", "w2", "b2"))}
        workload.output = 1.25 if kind == "mlp" else FakeTensor([1.25, -2.5, 4.0])
        values = {"loss": [workload.output], **{name: value.values for name, value in workload.inputs.items()}}
        if kind != "mlp":
            values = {"output": workload.output.values}
        records = []
        for name, numbers in values.items():
            shape = [] if name == "loss" else [len(numbers)]
            record = {"name": name, "shape": shape, "file": name + ".f32"}
            (self.directory / record["file"]).write_bytes(struct.pack(f"<{len(numbers)}f", *numbers))
            records.append(record)
        worker = SimpleNamespace(directory=self.directory, metadata={"outputs": records},
                                 request=mock.Mock(return_value={"status": "ok"}))
        return workload, worker

    def test_verify_reads_full_output_and_all_parameters(self):
        for kind, count in (("matmul", 1), ("mlp", 5)):
            with self.subTest(kind=kind):
                workload, worker = self.verifier(kind)
                errors = workload.verify(worker)
                self.assertEqual(len(errors), count)
                self.assertTrue(all(value == 0 for value in errors.values()))
                self.assertEqual(workload.torch.assertions, count)
                worker.request.assert_called_once_with("check")
                last = worker.metadata["outputs"][-1]
                path = self.directory / last["file"]
                data = bytearray(path.read_bytes())
                data[-4:] = struct.pack("<f", 999.0)
                path.write_bytes(data)
                with self.assertRaises(AssertionError):
                    workload.verify(worker)

    def test_verify_rejects_nonfinite_missing_or_truncated_output(self):
        workload, worker = self.verifier("mlp")
        worker.metadata["outputs"].pop()
        with self.assertRaisesRegex(ValueError, "outputs"):
            workload.verify(worker)
        for value in (float("nan"), float("inf")):
            workload, worker = self.verifier()
            (self.directory / "output.f32").write_bytes(struct.pack("<3f", 1.25, -2.5, value))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                workload.verify(worker)
        workload, worker = self.verifier()
        workload.output.values[-1] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            workload.verify(worker)
        (self.directory / "output.f32").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "bytes"):
            workload.verify(worker)

    def run_stub_case(self, kind="matmul", device="cpu", fail=None, wrong_calls=False):
        torch = FakeTorch()
        events = []
        case = {"name": "stub-case", "kind": kind, "shape": [2, 2, 2]}
        args = SimpleNamespace(device_index=0, warmups=2, samples=3, batch_calls=4)
        metadata = {"case": case["name"], "kind": kind, "shape": case["shape"], "device": device,
                    "device_index": 0, "dtype": "float32", "schedule": "default", "byte_order": "little"}
        counters = {"native": 0, "torch": 0, "verify": []}

        class StubWorker:
            def __init__(self, *_):
                self.metadata = metadata
                self.process = SimpleNamespace(pid=123456788)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                events.append("close")

            def request(self, command):
                operation, count = command.split()
                if operation != "run":
                    raise AssertionError(command)
                count = int(count)
                counters["native"] += count
                events.append("native")
                return {"status": "ok", "calls": count + int(wrong_calls),
                        "ms": 1.0, "batch_ms": float(count)}

        class StubWorkload:
            def __init__(self, *_):
                if kind != "mlp" and not torch.inference_active:
                    raise AssertionError("construction outside inference mode")
                if fail:
                    raise fail

            def measure(self, calls):
                if kind != "mlp" and not torch.inference_active:
                    raise AssertionError("timing outside inference mode")
                counters["torch"] += calls
                events.append("torch")
                return 2.0

            def verify(self, _):
                counters["verify"].append((counters["native"], counters["torch"]))
                return {"output": 0.0}

        report = {"gpu_snapshots": []}
        baseline = DRIVER.GpuTelemetry.parse_xml(self.XML)
        with mock.patch.object(DRIVER, "Worker", StubWorker), \
                mock.patch.object(DRIVER, "TorchWorkload", StubWorkload), \
                mock.patch.object(DRIVER.GpuTelemetry, "snapshot", return_value=baseline):
            row = DRIVER.Comparison.capture_case(args, torch, case, device, self.directory, report, baseline)
        return row, counters, events, torch

    def test_run_case_batches_match_counts_and_alternate_order(self):
        row, counts, events, torch = self.run_stub_case()
        self.assertEqual(row["status"], "ok", row)
        self.assertEqual(counts["native"], 20)
        self.assertEqual(counts["torch"], 20)
        self.assertEqual(counts["verify"], [(8, 8), (20, 20)])
        self.assertEqual(events[:-1], ["native", "torch", "native", "torch",
                                      "native", "torch", "torch", "native", "native", "torch"])
        self.assertEqual(events[-1], "close")
        self.assertEqual(torch.inference_entries, 1)
        self.assertEqual(torch.inference_exits, 1)
        self.assertEqual(row["samples"], {"intellect": [1.0] * 3, "pytorch": [2.0] * 3})
        self.assertEqual(row["ratio"], 0.5)

    def test_training_keeps_autograd_enabled_and_unexpected_errors_become_rows(self):
        row, counts, _, torch = self.run_stub_case("mlp")
        self.assertEqual(row["status"], "ok", row)
        self.assertEqual(counts["verify"], [(8, 8), (20, 20)])
        self.assertEqual(torch.inference_entries, 0)
        row, _, events, torch = self.run_stub_case(fail=KeyError("unexpected-field"))
        self.assertEqual(row["status"], "failed")
        self.assertIn("unexpected-field", row["reason"])
        self.assertNotIn("ratio", row)
        self.assertEqual(events[-1], "close")
        self.assertEqual(torch.inference_entries, torch.inference_exits)

    def test_run_case_rejects_mismatched_native_batch_size(self):
        row, _, _, _ = self.run_stub_case(wrong_calls=True)
        self.assertEqual(row["status"], "failed")
        self.assertNotIn("ratio", row)

    def test_statistics_overlap_and_markdown_failure_rows(self):
        report = DRIVER.Report
        self.assertEqual(report.stats([4, 1, 3, 2]), {"median_ms": 2.5, "p10_ms": 1, "p90_ms": 4})
        for values in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                report.stats(values)
        a = {"median_ms": 1.5, "p10_ms": 1, "p90_ms": 2}
        b = {"median_ms": 2.5, "p10_ms": 2, "p90_ms": 3}
        comparison = report.compare(a, b)
        self.assertTrue(comparison["spread_overlap"], "touching intervals are inconclusive too")
        self.assertIsNone(comparison["ratio"])
        self.assertEqual(comparison["conclusion"], "inconclusive")
        separated = {"median_ms": 4, "p10_ms": 3, "p90_ms": 5}
        self.assertEqual(report.compare(a, separated)["conclusion"], "intellect faster")
        self.assertEqual(report.compare(separated, a)["conclusion"], "pytorch faster")
        data = {"environment": {"pytorch": "fake", "torch_cuda": None, "platform": "test",
                                "cpu": "CPU", "gpu": "GPU"}, "warmups": 2, "sample_count": 3,
                "batch_calls": 4, "contention_note": "test", "gpu_snapshots": [],
                "results": [{"case": "overlap", "device": "cpu", "status": "ok",
                             "batch_calls": 4, "intellect": a, "pytorch": b, **comparison},
                            {"case": "missing", "device": "cuda", "status": "failed",
                             "reason": "missing|telemetry\nretry later"}]}
        text = report.markdown(data)
        self.assertIn("inconclusive", text.lower())
        self.assertNotIn("0.60x", text)
        failed = next(line for line in text.splitlines() if "| missing |" in line)
        self.assertNotIn("missing|telemetry", failed)
        self.assertIn("retry later", failed)

    def test_xml_parsing_and_gpu_contention(self):
        gpu = DRIVER.GpuTelemetry
        snapshot = gpu.parse_xml(self.XML)
        self.assertEqual(snapshot["name"], "Test GPU")
        self.assertEqual(snapshot["driver"], "610.88")
        self.assertEqual(snapshot["uuid"], "GPU-test")
        self.assertEqual(snapshot["processes"][0]["process_name"], "desktop & shell")
        self.assertIsNone(gpu.busy(snapshot))
        self.assertIsNotNone(gpu.busy({**snapshot, "utilization": "80 %"}))
        newcomer = {**snapshot, "processes": snapshot["processes"] + [
            {"pid": "123456788", "type": "C+G", "process_name": "another-benchmark"}]}
        self.assertIsNotNone(gpu.busy(newcomer, baseline=snapshot))
        self.assertIsNone(gpu.busy(newcomer, own_pids=(123456788,), baseline=snapshot))
        compute = {**snapshot, "processes": [
            {"pid": "123456788", "type": "C", "process_name": "compute"}]}
        self.assertIsNotNone(gpu.busy(compute))
        with mock.patch.object(DRIVER.subprocess, "run", return_value=SimpleNamespace(stdout=self.XML)) as run:
            observed = gpu.snapshot(0)
            self.assertEqual(observed["uuid"], "GPU-test")
            self.assertIn("time", observed)
            self.assertIn("-x", run.call_args.args[0])

    def test_missing_and_malformed_telemetry_refuses_measurement(self):
        gpu = DRIVER.GpuTelemetry
        for malformed in ("not xml", "<nvidia_smi_log/>", self.XML.replace("3 %", "N/A"),
                          self.XML.replace("<processes>", "<absent>").replace("</processes>", "</absent>")):
            with self.subTest(xml=malformed), \
                    mock.patch.object(DRIVER.subprocess, "run", return_value=SimpleNamespace(stdout=malformed)):
                snapshot = gpu.snapshot(0)
                self.assertIsNotNone(gpu.busy(snapshot))
        for error in (FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 10)):
            with self.subTest(error=error), mock.patch.object(DRIVER.subprocess, "run", side_effect=error):
                snapshot = gpu.snapshot(0)
                self.assertIn("error", snapshot)
                self.assertIsNotNone(gpu.busy(snapshot))
        args = SimpleNamespace(device_index=0, warmups=2, samples=3, batch_calls=4)
        case = {"name": "missing-telemetry", "kind": "matmul", "shape": [2, 2, 2]}
        with mock.patch.object(gpu, "snapshot", return_value={"error": "missing nvidia-smi"}), \
                mock.patch.object(DRIVER.Comparison, "run_case") as run:
            row = DRIVER.Comparison.capture_case(args, FakeTorch(), case, "cuda", self.directory,
                                                  {"gpu_snapshots": []})
            self.assertEqual(row["status"], "failed")
            run.assert_not_called()

    def test_reader_always_signals_eof(self):
        def broken_stream():
            yield "one line\n"
            raise UnicodeError("bad stdout encoding")

        worker = DRIVER.Worker.__new__(DRIVER.Worker)
        worker.process = SimpleNamespace(stdout=broken_stream())
        worker.messages = queue.Queue()
        try:
            worker.read_lines()
        except UnicodeError:
            pass
        messages = []
        while not worker.messages.empty():
            messages.append(worker.messages.get_nowait())
        self.assertEqual(messages[0], "one line\n")
        self.assertIsNone(messages[-1])

    def test_measure_times_one_batch_and_synchronizes_every_call(self):
        events = []
        workload = DRIVER.TorchWorkload.__new__(DRIVER.TorchWorkload)
        workload.run = lambda: events.append("run")
        workload.synchronize = lambda: events.append("sync")
        with mock.patch.object(DRIVER.time, "perf_counter_ns", side_effect=[1000000, 6000000]) as clock:
            elapsed = workload.measure(5)
        self.assertEqual(clock.call_count, 2)
        self.assertEqual(elapsed, 1.0)
        self.assertEqual(events, ["sync"] + [event for _ in range(5) for event in ("run", "sync")])

    def test_inference_closures_reuse_preallocated_output(self):
        for kind in ("matmul", "softmax"):
            with self.subTest(kind=kind):
                torch = FakeTorch()
                torch.empty = mock.Mock(side_effect=lambda shape, **_: FakeTensor([0.0] * math.prod(shape), shape))
                torch.mm = mock.Mock(side_effect=lambda a, b, out: out)
                torch.softmax = mock.Mock(side_effect=lambda x, dim, out: out)
                inputs = ([{"name": "a", "shape": [2, 3], "file": "a.f32"},
                           {"name": "b", "shape": [3, 4], "file": "b.f32"}] if kind == "matmul" else
                          [{"name": "x", "shape": [2, 3], "file": "x.f32"}])
                for entry in inputs:
                    count = math.prod(entry["shape"])
                    (self.directory / entry["file"]).write_bytes(struct.pack(f"<{count}f", *range(count)))
                metadata = {"kind": kind, "shape": [2, 3, 4] if kind == "matmul" else [2, 3], "inputs": inputs}
                with torch.inference_mode():
                    workload = DRIVER.TorchWorkload(torch, metadata, self.directory, torch.device("cpu"))
                    output = workload.output
                    self.assertIn("run", workload.__dict__, "select the operation once in the constructor")
                    workload.kind = "not-a-dispatch-key-anymore"
                    workload.run()
                    workload.run()
                operation = torch.mm if kind == "matmul" else torch.softmax
                self.assertEqual(torch.empty.call_count, 1)
                self.assertEqual(operation.call_count, 2)
                for call in operation.call_args_list:
                    self.assertIs(call.kwargs["out"], output)
                self.assertIs(workload.output, output)


if __name__ == "__main__":
    unittest.main()
