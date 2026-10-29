#!/usr/bin/env python3
"""Optional, checked float32 comparisons with the pytorch_bench C++ worker."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET


class Worker:
    """Keep compilation and pipe round trips outside the worker's timer."""

    def __init__(self, args, case, device, directory):
        self.directory = directory
        self.timeout = args.timeout
        self.messages = queue.Queue()
        self.read_error = None
        self.log = (directory / "worker.log").open("w", encoding="utf-8")
        command = [str(args.exe), "--case", case["name"], "--device", device,
                   "--device-index", str(args.device_index), "--work-dir", str(directory)]
        if args.compiler:
            command += ["--compiler", str(args.compiler)]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True, encoding="utf-8")
        except BaseException:
            self.log.close()
            raise
        self.reader = threading.Thread(target=self.read_lines, daemon=True)
        self.reader.start()

    def read_lines(self):
        try:
            for line in self.process.stdout:
                self.messages.put(line)
        except Exception as error:
            self.read_error = f"{type(error).__name__}: {error}"
        finally:
            self.messages.put(None)

    def receive(self):
        try:
            line = self.messages.get(timeout=self.timeout)
        except queue.Empty:
            raise RuntimeError(f"C++ worker timed out after {self.timeout}s") from None
        if line is None:
            if self.read_error:
                raise RuntimeError(f"C++ worker stdout read failed: {self.read_error}")
            self.process.wait(timeout=10)
            self.log.flush()
            detail = (self.directory / "worker.log").read_text(encoding="utf-8")
            raise RuntimeError(f"C++ worker exited {self.process.returncode}: {detail.strip()}")
        result = json.loads(line)
        if result.get("status") not in ("ready", "ok"):
            raise RuntimeError(f"C++ worker failed: {result}")
        return result

    def request(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        return self.receive()

    def __enter__(self):
        try:
            self.metadata = self.receive()
            if self.metadata["status"] != "ready":
                raise ValueError("worker did not send ready metadata")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.process.poll() is None:
            try:
                self.process.stdin.write("quit\n")
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.reader.join(timeout=5)
        self.process.stdout.close()
        self.log.close()


class TorchWorkload:
    def __init__(self, torch, metadata, directory, device):
        self.torch, self.device, self.kind = torch, device, metadata["kind"]
        self.inputs = {entry["name"]: self.read_tensor(torch, directory, entry).to(device)
                       for entry in metadata["inputs"]}
        self.output = None
        if "labels" in self.inputs:
            # intellect stores exact integer class IDs in float32 tensors.
            self.inputs["labels"] = self.inputs["labels"].long()
        x = self.inputs
        if self.kind == "mlp":
            self.parameters = [self.inputs[name].requires_grad_()
                               for name in ("w1", "b1", "w2", "b2")]
            self.optimizer = torch.optim.SGD(self.parameters, lr=0.01, momentum=0,
                                             weight_decay=0, foreach=False, fused=False)
            zero_grad, step = self.optimizer.zero_grad, self.optimizer.step
            relu, cross_entropy = torch.relu, torch.nn.functional.cross_entropy
            inputs, labels = x["x"], x["labels"]
            w1, b1, w2, b2 = (x[name] for name in ("w1", "b1", "w2", "b2"))

            def run():
                zero_grad(set_to_none=True)
                logits = relu(inputs @ w1 + b1) @ w2 + b2
                loss = cross_entropy(logits, labels, reduction="mean")
                loss.backward()
                step()
                # ResidentTrainStep returns the pre-update scalar loss to the host.
                self.output = loss.item()
        elif self.kind == "matmul":
            a, b, mm = x["a"], x["b"], torch.mm
            output = torch.empty((a.shape[0], b.shape[1]), dtype=torch.float32, device=device)
            self.output = output

            def run():
                mm(a, b, out=output)
        elif self.kind == "softmax":
            logits, softmax = x["x"], torch.softmax
            output = torch.empty(logits.shape, dtype=torch.float32, device=device)
            self.output = output

            def run():
                softmax(logits, dim=-1, out=output)
        elif self.kind == "cross_entropy":
            logits, labels = x["x"], x["labels"]
            cross_entropy = torch.nn.functional.cross_entropy

            def run():
                self.output = cross_entropy(logits, labels, reduction="mean")
        elif self.kind == "layernorm":
            inputs, gain, bias = x["x"], x["gain"], x["bias"]
            normalized_shape = (inputs.shape[-1],)
            layer_norm = torch.nn.functional.layer_norm

            def run():
                self.output = layer_norm(inputs, normalized_shape, gain, bias, eps=1e-5)
        else:
            raise ValueError(f"unknown workload kind: {self.kind}")
        self.run = run
        if device.type == "cuda":
            synchronize = torch.cuda.synchronize
            self.synchronize = lambda: synchronize(device)
        else:
            self.synchronize = lambda: None
        self.synchronize()

    @staticmethod
    def read_tensor(torch, directory, entry):
        if sys.byteorder != "little":
            raise ValueError("the worker interchange requires a little-endian host")
        data = bytearray((directory / entry["file"]).read_bytes())
        expected = math.prod(entry["shape"]) * 4
        if len(data) != expected:
            raise ValueError(f"{entry['name']}: expected {expected} bytes, got {len(data)}")
        return torch.frombuffer(data, dtype=torch.float32).clone().reshape(entry["shape"])

    def measure(self, calls):
        run, synchronize, clock = self.run, self.synchronize, time.perf_counter_ns
        synchronize()
        start = clock()
        for _ in range(calls):
            run()
            synchronize()
        return (clock() - start) / 1e6 / calls

    def verify(self, worker):
        worker.request("check")
        expected_names = {"loss", "w1", "b1", "w2", "b2"} if self.kind == "mlp" else {"output"}
        if {entry["name"] for entry in worker.metadata["outputs"]} != expected_names:
            raise ValueError("missing or unexpected worker outputs")
        errors = {}
        for entry in worker.metadata["outputs"]:
            actual = self.read_tensor(self.torch, worker.directory, entry)
            name = entry["name"]
            if self.kind == "mlp":
                expected = (self.torch.tensor(self.output, dtype=self.torch.float32) if name == "loss"
                            else self.inputs[name].detach().cpu())
            else:
                expected = self.output.detach().cpu()
            expected = expected.reshape(actual.shape)
            # Full outputs and ALL updated parameters, not checksums or just the loss.
            if not self.torch.isfinite(actual).all() or not self.torch.isfinite(expected).all():
                raise ValueError(f"nonfinite {name}")
            atol = 2e-6 if self.kind == "mlp" and name != "loss" else 2e-4
            self.torch.testing.assert_close(actual, expected, rtol=2e-4, atol=atol,
                                           msg=lambda message: f"{name}: {message}")
            errors[name] = (actual - expected).abs().max().item()
        return errors


class GpuTelemetry:
    @staticmethod
    def validate(snapshot):
        if "error" in snapshot:
            raise ValueError(str(snapshot["error"]) or "GPU telemetry error reported")
        value = snapshot.get("utilization")
        if not isinstance(value, str) or not value.strip().endswith("%"):
            raise ValueError("missing or malformed GPU utilization")
        try:
            utilization = float(value.strip()[:-1].strip())
        except ValueError:
            raise ValueError("missing or malformed GPU utilization") from None
        if not math.isfinite(utilization) or not 0 <= utilization <= 100:
            raise ValueError("GPU utilization is outside 0..100 percent")
        processes = snapshot.get("processes")
        if not isinstance(processes, list):
            raise ValueError("missing or malformed GPU process telemetry")
        for process in processes:
            if (not isinstance(process, dict) or not str(process.get("pid", "")).isdigit() or
                    process.get("type") not in ("C", "G", "C+G")):
                raise ValueError("missing or malformed GPU process identity/type")
        return utilization

    @staticmethod
    def parse_xml(text):
        try:
            root = ET.fromstring(text)
        except ET.ParseError as error:
            raise ValueError(f"invalid nvidia-smi XML: {error}") from error
        devices = root.findall("gpu")
        if len(devices) != 1:
            raise ValueError("nvidia-smi must report exactly one selected GPU")
        gpu = devices[0]
        result = {"name": gpu.findtext("product_name"), "uuid": gpu.findtext("uuid"),
                  "driver": root.findtext("driver_version"),
                  "utilization": gpu.findtext("utilization/gpu_util")}
        for key in ("name", "uuid", "driver"):
            if not result[key] or not result[key].strip() or result[key].strip() in ("N/A", "Not Supported"):
                raise ValueError(f"missing GPU {key}")
        processes = gpu.find("processes")
        if processes is None or (processes.text or "").strip():
            raise ValueError("missing or unavailable GPU process telemetry")
        if any(child.tag != "process_info" for child in processes):
            raise ValueError("malformed GPU process telemetry")
        result["processes"] = [{key: process.findtext(key) for key in ("pid", "type", "process_name")}
                               for process in processes.findall("process_info")]
        GpuTelemetry.validate(result)
        return result

    @staticmethod
    def snapshot(index):
        snapshot = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            result = subprocess.run(["nvidia-smi", "-i", str(index), "-q", "-x"],
                                    capture_output=True, text=True, timeout=10, check=True)
            snapshot.update(GpuTelemetry.parse_xml(result.stdout))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            snapshot["error"] = f"{type(error).__name__}: {error}"
        return snapshot

    @staticmethod
    def busy(snapshot, own_pids=(), baseline=None):
        try:
            utilization = GpuTelemetry.validate(snapshot)
            if baseline is not None:
                GpuTelemetry.validate(baseline)
        except (ValueError, TypeError, AttributeError) as error:
            return "GPU telemetry unavailable: " + str(error)
        own = {str(os.getpid()), *(str(pid) for pid in own_pids)}
        known = {str(p["pid"]) for p in baseline["processes"]} if baseline is not None else set()
        for process in snapshot["processes"]:
            if str(process["pid"]) in own:
                continue
            # Windows labels idle desktop apps C+G too; do not call them all busy.
            if process["type"] == "C" or (baseline is not None and str(process["pid"]) not in known):
                return "external GPU process present/started: " + str(process)
        if baseline is None and utilization >= 20:
            return "GPU utilization before case is at least 20%"
        return None


class Report:
    @staticmethod
    def stats(samples):
        if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
            raise ValueError("latency samples must be finite and positive")
        ordered = sorted(samples)
        # Nearest-rank spread, as in kernel_analysis; median averages the middle pair.
        return {"median_ms": statistics.median(ordered),
                "p10_ms": ordered[max(0, math.ceil(len(ordered) * .1) - 1)],
                "p90_ms": ordered[math.ceil(len(ordered) * .9) - 1]}

    @staticmethod
    def compare(intellect, pytorch):
        overlap = max(intellect["p10_ms"], pytorch["p10_ms"]) <= min(intellect["p90_ms"], pytorch["p90_ms"])
        ratio = None if overlap else intellect["median_ms"] / pytorch["median_ms"]
        return {"spread_overlap": overlap, "ratio": ratio,
                "conclusion": "inconclusive" if overlap else "intellect faster" if ratio < 1 else "pytorch faster"}

    @staticmethod
    def markdown(report):
        meta = report["environment"]
        lines = ["# intellect / PyTorch comparison", "",
                 f"PyTorch {meta['pytorch']}; CUDA runtime {meta['torch_cuda']}; {meta['platform']}.",
                 f"CPU: {meta['cpu']}. CUDA: {meta['gpu']}.",
                 f"float32 / IEEE matmul; one CPU intra-op and inter-op thread; "
                 f"{report['warmups']} warmup batches + {report['sample_count']} measured batches per engine; "
                 f"{report['batch_calls']} back-to-back calls per batch.",
                 "Synchronous wall milliseconds per call, median [p10, p90] of batch means (not individual-call tail latency).",
                 "Ratio = intellect / PyTorch. Overlapping or touching p10-p90 ranges are inconclusive; no ratio is reported.",
                 "", "| Device | Workload | intellect ms | PyTorch ms | Result / ratio |",
                 "|---|---|---:|---:|---|"]
        for row in report["results"]:
            if row["status"] != "ok":
                reason = row["reason"].replace("|", "/").replace("\r", " ").replace("\n", " ")
                lines.append(f"| {row['device']} | {row['case']} | failed/unavailable: {reason} | - | - |")
                continue
            cells = []
            for engine in ("intellect", "pytorch"):
                stat = row[engine]
                cells.append(f"{stat['median_ms']:.4f} [{stat['p10_ms']:.4f}, {stat['p90_ms']:.4f}]")
            result = "inconclusive (spread overlap)" if row["spread_overlap"] else f"{row['conclusion']}; {row['ratio']:.2f}x"
            name = row["case"] + (" (exp(log_softmax))" if row["case"].startswith("softmax-") else "")
            lines.append(f"| {row['device']} | {name} | {' | '.join(cells)} | {result} |")
        lines += ["", "CPU: intellect C JIT -O2, no -march, versus the tested PyTorch MKL/oneDNN build;",
                  "the actual PyTorch configuration is recorded in report.json. Default intellect schedule vs eager PyTorch.",
                  "Compilation, setup, input transfers, validation and pipe round trips are excluded. Each CUDA call synchronizes;",
                  "training includes forward, backward, SGD and scalar loss readback. PyTorch inference mode is entered once outside timing.",
                  "PyTorch matmul/softmax use preallocated out= buffers. Cross-entropy/layernorm allocate outputs; intellect reuses output storage.",
                  "Runtime scratch/intermediate allocation and loop/API dispatch are included. Graph capture is off.",
                  "Softmax compares intellect exp(log_softmax) with native torch.softmax. Spread overlap is a reporting filter, not a significance test.",
                  "", "Contention: " + report["contention_note"], ""]
        missing = sum("error" in snapshot for snapshot in report.get("gpu_snapshots", []))
        if missing:
            lines += [f"GPU telemetry unavailable for {missing} snapshots; affected cases were refused. Inspect report.json errors.", ""]
        return "\n".join(lines)


class Comparison:
    @staticmethod
    def configure_torch(torch):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_default_dtype(torch.float32)
        # New and old precision APIs must not be mixed.
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.mkldnn, "matmul"):
            torch.backends.mkldnn.matmul.fp32_precision = "ieee"

    @staticmethod
    def native_batch(worker, calls):
        response = worker.request(f"run {calls}")
        if response["calls"] != calls:
            raise ValueError("worker batch call count differs from requested count")
        mean, total = response["ms"], response["batch_ms"]
        if any(not math.isfinite(value) or value <= 0 for value in (mean, total)):
            raise ValueError("worker batch times must be finite and positive")
        if not math.isclose(mean, total / calls, rel_tol=1e-12):
            raise ValueError("worker batch duration differs from its per-call mean")
        return mean

    @staticmethod
    def run_case(args, torch, case, device, directory, report, baseline=None):
        with Worker(args, case, device, directory) as worker:
            meta = worker.metadata
            if (meta["case"] != case["name"] or meta["kind"] != case["kind"] or
                    meta["shape"] != case["shape"] or meta["device_index"] != args.device_index or
                    meta["device"] != device or meta["dtype"] != "float32" or
                    meta["schedule"] != "default" or meta["byte_order"] != "little"):
                raise ValueError("worker settings do not match requested comparison")
            torch_device = torch.device(f"cuda:{args.device_index}" if device == "cuda" else "cpu")
            # Enter inference mode once, including tensor allocation, outside all timers.
            with (nullcontext() if case["kind"] == "mlp" else torch.inference_mode()):
                workload = TorchWorkload(torch, meta, directory, torch_device)
                for _ in range(args.warmups):
                    Comparison.native_batch(worker, args.batch_calls)
                    workload.measure(args.batch_calls)
                warmup_errors = workload.verify(worker)
                if device == "cuda":
                    snapshot = GpuTelemetry.snapshot(args.device_index)
                    report["gpu_snapshots"].append(snapshot)
                    if reason := GpuTelemetry.busy(snapshot, (worker.process.pid,), baseline):
                        raise RuntimeError("timing refused after setup/warmup: " + reason)
                samples = {"intellect": [], "pytorch": []}
                for sample in range(args.samples):
                    # One pipe round trip per batch; alternate which engine runs first.
                    for engine in (("intellect", "pytorch") if sample % 2 == 0 else ("pytorch", "intellect")):
                        value = (Comparison.native_batch(worker, args.batch_calls) if engine == "intellect"
                                 else workload.measure(args.batch_calls))
                        samples[engine].append(value)
                errors = workload.verify(worker)
                if device == "cuda":
                    snapshot = GpuTelemetry.snapshot(args.device_index)
                    report["gpu_snapshots"].append(snapshot)
                    if reason := GpuTelemetry.busy(snapshot, (worker.process.pid,), baseline):
                        raise RuntimeError("results withheld: possible contention during samples: " + reason)
                measurements = {name: Report.stats(values) for name, values in samples.items()}
                return {"case": case["name"], "device": device, "status": "ok", "metadata": meta,
                        "batch_calls": args.batch_calls, "samples": samples, **measurements,
                        **Report.compare(measurements["intellect"], measurements["pytorch"]),
                        "max_abs_error_after_warmup": warmup_errors, "max_abs_error_final": errors}

    @staticmethod
    def capture_case(args, torch, case, device, directory, report, baseline=None):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if device == "cuda":
                if not torch.cuda.is_available() or args.device_index >= torch.cuda.device_count():
                    raise RuntimeError("PyTorch CUDA unavailable or device index out of range")
                baseline = baseline if baseline is not None else GpuTelemetry.snapshot(args.device_index)
                report["gpu_snapshots"].append(baseline)
                if reason := GpuTelemetry.busy(baseline):
                    raise RuntimeError("timing refused: " + reason)
            return Comparison.run_case(args, torch, case, device, directory, report, baseline)
        except Exception as error:
            # Preserve other cases and the report even for unexpected protocol/runtime errors.
            # KeyboardInterrupt and SystemExit deliberately propagate.
            return {"case": case["name"], "device": device, "status": "failed",
                    "batch_calls": args.batch_calls, "reason": f"{type(error).__name__}: {error}"}

    @staticmethod
    def main(argv=None):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--exe", type=Path, required=True, help="built examples/pytorch_bench executable")
        parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
        parser.add_argument("--device-index", type=int, default=0)
        parser.add_argument("--case", action="append", dest="cases", help="exact case name; repeat to select several")
        parser.add_argument("--list", action="store_true", help="list workloads without importing PyTorch")
        parser.add_argument("--warmups", type=int, default=3)
        parser.add_argument("--samples", type=int, default=15)
        parser.add_argument("--batch-calls", type=int, default=10,
                            help="back-to-back calls per warmup/measured batch (default: 10)")
        parser.add_argument("--timeout", type=int, default=300, help="seconds per worker response")
        parser.add_argument("--compiler", type=Path, help="optional GCC-compatible C JIT compiler")
        parser.add_argument("--output", type=Path, help="new directory for report.json and report.md")
        parser.add_argument("--contention-note", default="No contention reported by operator. GPU snapshots are recorded; "
                            "they cannot rule out activity between snapshots or WDDM graphics workloads.")
        args = parser.parse_args(argv)
        if (args.warmups < 1 or args.samples < 3 or args.timeout < 1 or args.device_index < 0 or
                not 1 <= args.batch_calls <= 100000):
            parser.error("require warmups >= 1, samples >= 3, timeout >= 1, device-index >= 0 and batch-calls in 1..100000")
        args.exe = args.exe.resolve(strict=True)
        cases = json.loads(subprocess.run([str(args.exe), "--list"], capture_output=True, text=True,
                                          check=True, timeout=args.timeout).stdout)
        if args.cases:
            unknown = set(args.cases) - {case["name"] for case in cases}
            if unknown:
                parser.error("unknown cases: " + ", ".join(sorted(unknown)))
            cases = [case for case in cases if case["name"] in args.cases]
        if args.list:
            print(json.dumps(cases, indent=2))
            return 0
        # These settings reach both the worker and PyTorch before runtime initialization.
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[variable] = "1"
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
        try:
            import torch
        except ImportError as error:
            parser.exit(2, f"Optional dependency PyTorch is unavailable: {error}\n"
                        "Install a compatible torch wheel in this Python environment; see docs/benchmarks.md.\n")
        Comparison.configure_torch(torch)
        try:
            gpu_name = (torch.cuda.get_device_name(args.device_index) if torch.cuda.is_available() and
                        args.device_index < torch.cuda.device_count() else "unavailable")
        except Exception as error:
            gpu_name = f"unavailable ({type(error).__name__}: {error})"
        report = {"schema_version": 2, "warmups": args.warmups, "sample_count": args.samples,
                  "batch_calls": args.batch_calls,
                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "contention_note": args.contention_note, "gpu_snapshots": [], "results": [],
                  "environment": {"pytorch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                                  "torch_configuration": torch.__config__.show(),
                                  "python": platform.python_version(), "platform": platform.platform(),
                                  "cpu": platform.processor(), "gpu": gpu_name, "threads": torch.get_num_threads(),
                                  "interop_threads": torch.get_num_interop_threads(),
                                  "executable_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest()}}
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(prefix="intellect-pytorch-") as scratch:
            for device in dict.fromkeys(args.devices):
                for case in cases:
                    print(f"{device}: {case['name']}", file=sys.stderr, flush=True)
                    directory = Path(scratch) / device / case["name"]
                    row = Comparison.capture_case(args, torch, case, device, directory, report)
                    report["results"].append(row)
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        text = Report.markdown(report)
        if args.output:
            (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            (args.output / "report.md").write_text(text, encoding="utf-8")
        print(text)
        return int(any(row["status"] != "ok" for row in report["results"]))


if __name__ == "__main__":
    sys.exit(Comparison.main())
