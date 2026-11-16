#!/usr/bin/env python3
"""Collect advisory CUDA A/A diagnostics with one binary and alternating pairs.

No performance result affects the exit code. Invalid artifacts, worker failures,
and incomplete collection remain operational errors. Run collection on lyrica;
unit tests use synthetic workers and do not initialize CUDA.
"""

import argparse
import copy
import csv
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


class AaArtifacts:
    ROOT = Path(__file__).resolve().parents[2]
    TINY = ("elementwise-256", "matmul-7x13x11")
    POLICIES = ("baseline", "default", "scalar32-reduction", "staged32-reduction", "tile16")
    _checks = None

    @staticmethod
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def checks():
        if not __debug__:
            raise ValueError("Python -O disables existing artifact checks; run without -O")
        if AaArtifacts._checks is None:
            spec = importlib.util.spec_from_file_location(
                "aa_artifact_checks", AaArtifacts.ROOT / "tests/examples/test_cuda_bench.py")
            AaArtifacts._checks = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(AaArtifacts._checks)
        return AaArtifacts._checks

    @staticmethod
    def read_csv(path):
        return AaArtifacts.checks().read_csv(Path(path))

    @staticmethod
    def finite(value, name, minimum=0):
        if type(value) not in (float, int) or not math.isfinite(value) or value < minimum:
            raise ValueError("invalid " + name)
        return value

    @staticmethod
    def states(rows, fast_max_us, slow_min_us):
        groups = {"fast": [], "intermediate": [], "slow": []}
        for row in rows:
            gpu_us = 1000 * AaArtifacts.finite(float(row["gpu_ms"]), "GPU time")
            state = "fast" if gpu_us <= fast_max_us else "slow" if gpu_us >= slow_min_us else "intermediate"
            groups[state].append(row)
        return {
            "state_metric": "gpu_ms", "fast_max_us": fast_max_us, "slow_min_us": slow_min_us,
            "counts": {state: len(values) for state, values in groups.items()},
            "state_medians_ms": {
                state: {metric: statistics.median(float(row[metric]) for row in values) if values else None
                        for metric in ("gpu_ms", "wall_ms")}
                for state, values in groups.items()},
        }

    @staticmethod
    def summary(raw, position, args):
        groups = {}
        for row in raw:
            groups.setdefault((row["case"], row["path"], row["mode"]), []).append(row)
        result = []
        for (case, path, mode), values in sorted(groups.items()):
            record = {"case": case, "path": path, "mode": mode, "position": position,
                      "sample_count": len(values), "measurement": "single_call",
                      "medians_ms": {metric: statistics.median(float(row[metric]) for row in values)
                                     for metric in ("gpu_ms", "wall_ms")}}
            if case in AaArtifacts.TINY and mode == "reuse":
                record["states"] = AaArtifacts.states(values, args.fast_max_us, args.slow_min_us)
                # Keep state occupancy alongside the original single-call medians.
                record["summary_kind"] = "state_counts"
            else:
                record["summary_kind"] = "median"
            result.append(record)
        return result

    @staticmethod
    def timestamp(record):
        if not isinstance(record, dict):
            raise ValueError("missing native timestamp")
        stamp = datetime.datetime.fromisoformat(record["utc"].replace("Z", "+00:00"))
        if stamp.tzinfo is None or stamp.utcoffset() != datetime.timedelta(0):
            raise ValueError("native timestamp must have UTC timezone")
        if type(record["monotonic_ns"]) is not int or record["monotonic_ns"] < 0:
            raise ValueError("invalid native monotonic timestamp")
        if record["core"] is not None and (type(record["core"]) is not int or record["core"] < 0):
            raise ValueError("invalid observed CPU core")
        return stamp

    @staticmethod
    def telemetry(directory, cases, args):
        runtime = json.loads((directory / "aa-runtime.json").read_text(encoding="utf-8"))
        if runtime["schema_version"] != 1 or runtime["status"] != "completed":
            raise ValueError("worker diagnostics did not complete")
        if runtime["requested_core"] != args.cpu_core or runtime["affinity_applied"] != (args.cpu_core is not None):
            raise ValueError("worker CPU affinity differs from request")
        available = runtime["available_cores"]
        if (not isinstance(available, list) or not available or len(set(available)) != len(available) or
                any(type(core) is not int or core < 0 for core in available) or
                (args.cpu_core is not None and args.cpu_core not in available)):
            raise ValueError("invalid native available-core list")
        start, end = runtime["start"], runtime["end"]
        if AaArtifacts.timestamp(end) < AaArtifacts.timestamp(start) or end["monotonic_ns"] < start["monotonic_ns"]:
            raise ValueError("worker timestamp order is invalid")
        load = runtime["cpu_load"]
        for field in ("interval_s", "background_busy_cores", "background_utilization_fraction", "process_cpu_s"):
            AaArtifacts.finite(load[field], "CPU load " + field)
        if type(load["logical_processors"]) is not int or load["logical_processors"] < 1:
            raise ValueError("invalid CPU load processor count")
        if load["background_utilization_fraction"] > 1 or load["background_busy_cores"] > load["logical_processors"]:
            raise ValueError("CPU load exceeds machine capacity")
        events = [json.loads(line) for line in (directory / "aa-events.jsonl").read_text(encoding="utf-8").splitlines()]
        tiny = [name for name in cases if name in AaArtifacts.TINY]
        expected = [(name, "normal") for name in cases] + [(name, "late") for name in tiny]
        if args.mode != "allocate":
            expected += [(name, "after_late") for name in tiny]
        if len(events) != 2 * len(expected):
            raise ValueError("case timestamp coverage differs from requested catalog")
        previous = start["monotonic_ns"]
        for index, (name, position) in enumerate(expected):
            for event, phase in zip(events[2 * index:2 * index + 2], ("start", "end")):
                AaArtifacts.timestamp(event)
                if (event["case"], event["position"], event["event"]) != (name, position, phase):
                    raise ValueError("case timestamp order or label mismatch")
                if not previous <= event["monotonic_ns"] <= end["monotonic_ns"]:
                    raise ValueError("case timestamp lies outside worker interval")
                previous = event["monotonic_ns"]
        spans = [json.loads(line) for line in (directory / "aa-case-spans.jsonl").read_text(encoding="utf-8").splitlines()]
        modes = ("allocate", "reuse") if args.mode == "both" else (args.mode,)
        expected_spans = {(name, path, mode, position) for name, position in expected
                          for path in args.schedules for mode in (("reuse",) if position == "after_late" else modes)}
        seen = set()
        for span in spans:
            key = span["case"], span["path"], span["mode"], span["position"]
            if key not in expected_spans or key in seen or not isinstance(span["scope"], str) or not span["scope"]:
                raise ValueError("case/path/mode timestamp coverage mismatch")
            seen.add(key)
            AaArtifacts.timestamp(span["start"])
            AaArtifacts.timestamp(span["end"])
            if not start["monotonic_ns"] <= span["start"]["monotonic_ns"] <= span["end"]["monotonic_ns"] <= end["monotonic_ns"]:
                raise ValueError("case/path/mode timestamp lies outside worker interval")
        if seen != expected_spans:
            raise ValueError("missing case/path/mode timestamp")
        if args.cpu_core is not None and any(event["core"] != args.cpu_core for event in [start, *events, end]):
            raise ValueError("worker ran on a core other than the requested affinity core")
        if args.cpu_core is not None and any(span[edge]["core"] != args.cpu_core for span in spans for edge in ("start", "end")):
            raise ValueError("case/path/mode ran on a core other than the requested affinity core")
        return runtime, events, spans

    @staticmethod
    def validate(directory, cases, args, samples):
        checks = AaArtifacts.checks()
        checks.validate(directory)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        expected = {"samples": samples, "warmups": args.warmups, "seed": args.seed, "device": args.device,
                    "mode": args.mode, "suite": "smoke" if args.smoke else "representative",
                    "schedules": args.schedules}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("native configuration differs from requested A/A configuration")
        if [case["name"] for case in config["cases"]] != cases:
            raise ValueError("worker omitted, added, or reordered catalog cases")
        normal = AaArtifacts.read_csv(directory / "samples.csv")
        late_cases = [case for case in config["cases"] if case["name"] in AaArtifacts.TINY]
        late = AaArtifacts.read_csv(directory / "late-samples.csv")
        late_summary = AaArtifacts.read_csv(directory / "late-summary.csv")
        if late_cases:
            # Reuse every existing plan/source/numeric/median check for the extra
            # position, with the same checked source artifacts and case metadata.
            with tempfile.TemporaryDirectory(prefix="aa-late-validation-") as temporary:
                validation = Path(temporary)
                metadata = copy.deepcopy(config)
                metadata["cases"] = late_cases
                metadata.update(verify_corpus=False, corpus_configurations=0)
                (validation / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
                shutil.copyfile(directory / "late-samples.csv", validation / "samples.csv")
                shutil.copyfile(directory / "late-summary.csv", validation / "summary.csv")
                for case in late_cases:
                    for plan in case["plans"].values():
                        source = Path(plan["source_file"])
                        (validation / source).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(directory / source, validation / source)
                checks.validate(validation)
        elif late or late_summary:
            raise ValueError("unexpected late cases")
        batch = AaArtifacts.read_csv(directory / "batch-samples.csv")
        modes = ("allocate", "reuse") if args.mode == "both" else (args.mode,)
        expected_batch = {(case["name"], path, "reuse", position, index)
                          for case in late_cases for path in args.schedules
                          for position in ("after_late",) for index in range(samples)
                          if "reuse" in modes}
        seen = set()
        for row in batch:
            key = (row["case"], row["path"], row["mode"], row["position"], int(row["sample"]))
            if key in seen or key not in expected_batch or row["correctness"] != "passed":
                raise ValueError("invalid batched diagnostic identity or correctness")
            seen.add(key)
            if int(row["launch_repetitions"]) != args.batch_launches:
                raise ValueError("batched repetition count differs from request")
            for metric in ("gpu", "wall"):
                total = AaArtifacts.finite(float(row[metric + "_total_ms"]), "batch total")
                per_launch = AaArtifacts.finite(float(row[metric + "_per_launch_ms"]), "batch per launch")
                if not math.isclose(total / args.batch_launches, per_launch, rel_tol=1e-6, abs_tol=2e-9):
                    raise ValueError("batched normalization mismatch")
            if float(row["gpu_total_ms"]) > float(row["wall_total_ms"]) + 2e-9:
                raise ValueError("batched GPU time exceeds wall time")
        if seen != expected_batch:
            raise ValueError("missing batched diagnostic samples")
        runtime, events, spans = AaArtifacts.telemetry(directory, cases, args)
        identity = [{key: case[key] for key in ("name", "kind", "expression", "seed", "inputs", "output", "reference")}
                    for case in config["cases"]]
        return {"case_identity": identity, "runtime": runtime, "case_events": events, "case_spans": spans,
                "single_call": AaArtifacts.summary(normal, "normal", args) + AaArtifacts.summary(late, "late", args),
                "batched_launch": batch}


class AaWorker:
    def __init__(self, args):
        self.args = args
        self.executable = args.exe.resolve(strict=True)
        self.executable_hash = AaArtifacts.digest(self.executable)
        self.cache = args.cache_dir.resolve()
        if (self.cache / "a/driver").resolve() == (self.cache / "b/driver").resolve():
            raise ValueError("A and B driver cache paths must be distinct")
        self.environment = os.environ.copy()
        self.identity = None

    @staticmethod
    def utc():
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    @staticmethod
    def environment_log(environment):
        # Preserve benchmark-relevant environment without copying credentials
        # from the launching shell into benchmark artifacts.
        names = {"PATH", "PATHEXT", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP", "LANG", "LC_ALL"}
        prefixes = ("CUDA_", "NVIDIA_", "OMP_", "MKL_", "OPENBLAS_", "INTELLECT_")
        secret = re.compile(r"TOKEN|PASSWORD|SECRET|CREDENTIAL|AUTH|COOKIE|(?:^|_)KEY(?:_|$)", re.I)
        return {key: "<redacted>" if secret.search(key) else value
                for key, value in sorted(environment.items())
                if key.upper() in names or key.upper().startswith(prefixes)}

    @staticmethod
    def environment_fingerprint(environment):
        secret = re.compile(r"TOKEN|PASSWORD|SECRET|CREDENTIAL|AUTH|COOKIE|(?:^|_)KEY(?:_|$)", re.I)
        logged = AaWorker.environment_log(environment)
        omitted = {key: "<redacted>" if secret.search(key) else value for key, value in sorted(environment.items())
                   if key not in logged}
        return hashlib.sha256(json.dumps(omitted, sort_keys=True).encode("utf-8")).hexdigest()

    def verify_binary(self):
        if AaArtifacts.digest(self.executable) != self.executable_hash:
            raise ValueError("the one A/A executable changed during collection")

    def command(self, directory, samples):
        args = self.args
        result = [str(self.executable), "--require", "--aa-diagnostics", "--output-dir", str(directory),
                  "--suite", "smoke" if args.smoke else "representative", "--schedule", ",".join(args.schedules),
                  "--mode", args.mode, "--warmups", str(args.warmups), "--samples", str(samples),
                  "--seed", str(args.seed), "--device", str(args.device),
                  "--batch-launches", str(args.batch_launches), "--cache-dir", str(self.cache / "nvrtc")]
        if args.case:
            result += ["--case", args.case]
        if args.cpu_core is not None:
            result += ["--cpu-core", str(args.cpu_core)]
        return result

    def catalog(self):
        self.verify_binary()
        process = subprocess.run([str(self.executable), "--list", "--suite",
                                  "smoke" if self.args.smoke else "representative", "--seed", str(self.args.seed)],
                                 capture_output=True, text=True, timeout=self.args.timeout_s, check=True)
        entries = json.loads(process.stdout)
        names = [entry["name"] for entry in entries]
        if (not names or len(set(names)) != len(names) or
                any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in names)):
            raise ValueError("invalid worker catalog")
        self.verify_binary()
        if self.args.case:
            if self.args.case not in names:
                raise ValueError("selected case is absent from worker catalog")
            return [self.args.case]
        return names

    def run(self, label, rep, directory, cases, *, prewarm=False):
        self.verify_binary()
        directory.mkdir(parents=True, exist_ok=False)
        cache = self.cache / label / "driver"
        cache.mkdir(parents=True, exist_ok=True)
        environment = {**self.environment, "CUDA_CACHE_PATH": str(cache), "CUDA_CACHE_DISABLE": "0",
                       "CUDA_CACHE_MAXSIZE": str(self.args.driver_cache_max_bytes)}
        samples = 1 if prewarm else self.args.samples
        command = self.command(directory / "results", samples)
        record = {"label": label, "rep": rep, "phase": "prewarm" if prewarm else "measurement",
                  "command": command, "executable": str(self.executable), "executable_sha256": self.executable_hash,
                  "environment": AaWorker.environment_log(environment),
                  "environment_scope": "benchmark-related allowlist; secret-like values redacted",
                  "environment_names": sorted(environment),
                  "environment_omitted_names": sorted(set(environment) - set(AaWorker.environment_log(environment))),
                  "environment_omitted_sha256": AaWorker.environment_fingerprint(environment),
                  "environment_fingerprint_note": "omitted values hashed together after secret-like keys are redacted",
                  "environment_redacted_names": [key for key, value in AaWorker.environment_log(environment).items()
                                                  if value == "<redacted>"],
                  "requested_core": self.args.cpu_core, "started_utc": AaWorker.utc(), "status": "running"}
        started = time.monotonic()
        try:
            with (directory / "stdout.csv").open("w", encoding="utf-8") as stdout, \
                    (directory / "stderr.txt").open("w", encoding="utf-8") as stderr:
                with subprocess.Popen(command, env=environment, stdout=stdout, stderr=stderr) as process:
                    record["pid"] = process.pid
                    try:
                        process.wait(timeout=self.args.timeout_s)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        record["timed_out"] = True
                        raise
                    finally:
                        record["returncode"] = process.returncode
            if process.returncode:
                raise RuntimeError(f"{label} worker exited {process.returncode}")
            self.verify_binary()
            artifacts = AaArtifacts.validate(directory / "results", cases, self.args, samples)
            if self.identity is not None and artifacts["case_identity"] != self.identity:
                raise ValueError("A/A worker input/reference identity changed")
            self.identity = artifacts.pop("case_identity")
            record.update(artifacts, status="completed")
            return record
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            record.update(ended_utc=AaWorker.utc(), elapsed_s=time.monotonic() - started)
            record["artifact_sha256"] = {path.relative_to(directory).as_posix(): AaArtifacts.digest(path)
                                         for path in sorted(directory.rglob("*")) if path.is_file()}
            (directory / "process.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class AaComparisons:
    _source = None

    @staticmethod
    def source():
        if AaComparisons._source is None:
            spec = importlib.util.spec_from_file_location(
                "aa_noise_advisory", AaArtifacts.ROOT / "examples/benchmarks/aa_noise_advisory.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            AaComparisons._source = module.AaNoiseAdvisory
        return AaComparisons._source

    @staticmethod
    def load(path):
        path = path.resolve()
        document = AaComparisons.source().load(path)
        if document.get("active") is not False or document.get("gates_pass_fail") is not False:
            raise ValueError("A/A floors must be inactive and advisory only")
        settings = document.get("provenance", {}).get("cuda", {})
        limits = {"cpu_core": (0, 63), "samples": (1, 1000), "warmups": (0, 100),
                  "batch_launches": (1, 1000000)}
        if not isinstance(settings, dict) or any(type(settings.get(key)) is not int or
                                                 not low <= settings[key] <= high
                                                 for key, (low, high) in limits.items()):
            raise ValueError("invalid advisory CUDA calibration settings")
        return {"path": str(path), "sha256": AaArtifacts.digest(path), "document": document,
                "calibration_settings": {key: settings[key] for key in limits},
                "applicability_note": "Settings are compared with the supplied calibration provenance. "
                                      "Matching settings alone does not establish matched hardware, executable, or load. "
                                      "The complete source document preserves provenance and applicability restrictions."}

    @staticmethod
    def floor(report, row, metric):
        measurement, position = row["measurement"], row["position"]
        diagnostic = (measurement, position) not in (("single_call", "normal"),
                                                     ("batched_per_launch", "after_late"))
        metadata = report.get("advisory_floors", {})
        document = metadata.get("document")
        entry = None
        if document is not None and not diagnostic:
            case = "/".join(row[key] for key in ("case", "path", "mode"))
            entry = AaComparisons.source().lookup(document, "cuda", case, metric, measurement)
        floor = None if entry is None else AaArtifacts.finite(entry["threshold_fraction"], "advisory floor")
        settings = {key: value for key, value in metadata.get("calibration_settings", {}).items()
                    if key != "batch_launches" or measurement == "batched_per_launch"}
        actual = {key: report.get("configuration", {}).get(key) for key in settings}
        differences = {key: {"calibration": value, "collected": actual[key]}
                       for key, value in settings.items() if actual[key] != value}
        return {"floor": floor, "threshold": copy.deepcopy(entry),
                "floor_status": "diagnostic_only" if diagnostic else "missing" if entry is None else "supplied_advisory",
                "applicability": {"status": "uncalibrated" if diagnostic or entry is None else
                                 "settings_differ" if differences else "settings_match_only",
                                  "calibration_settings": settings, "collected_settings": actual,
                                  "differences": differences},
                "advisory": True, "active": False, "gates_pass_fail": False}

    @staticmethod
    def process_rows(process):
        rows = [copy.deepcopy(row) for row in process.get("single_call", [])]
        groups = {}
        for row in process.get("batched_launch", []):
            key = tuple(row[field] for field in ("case", "path", "mode", "position", "launch_repetitions"))
            groups.setdefault(key, []).append(row)
        for (case, path, mode, position, launches), samples in sorted(groups.items()):
            rows.append({"case": case, "path": path, "mode": mode, "position": position,
                         "measurement": "batched_per_launch", "sample_count": len(samples),
                         "launch_repetitions": int(launches),
                         "medians_ms": {metric + "_ms": statistics.median(float(row[metric + "_per_launch_ms"])
                                                                         for row in samples)
                                        for metric in ("gpu", "wall")}})
        for row in rows:
            row.update(rep=process["rep"], label=process["label"])
        return rows

    @staticmethod
    def refresh(report):
        rows, groups = [], {}
        for process in report["repetitions"]:
            for row in AaComparisons.process_rows(process):
                row["advisory_floors"] = {metric: AaComparisons.floor(report, row, metric)
                                          for metric in ("gpu_ms", "wall_ms")}
                rows.append(row)
                key = tuple(row[field] for field in ("case", "path", "mode", "position", "measurement"))
                groups.setdefault(key, []).append(row)
        comparisons = []
        for key, processes in sorted(groups.items()):
            for metric in ("gpu_ms", "wall_ms"):
                values = {label: [AaArtifacts.finite(row["medians_ms"][metric], "process median")
                                  for row in processes if row["label"] == label] for label in ("a", "b")}
                medians = {label: statistics.median(samples) if samples else None for label, samples in values.items()}
                a, b = medians["a"], medians["b"]
                change = (b - a) / a if a is not None and a > 0 and b is not None else None
                if change is not None and not math.isfinite(change):
                    change = None
                floor = processes[0]["advisory_floors"][metric]
                comparisons.append({**dict(zip(("case", "path", "mode", "position", "measurement"), key)),
                                    "family": "cuda", "metric": metric, "unit": "ms",
                                    "n_a": len(values["a"]), "n_b": len(values["b"]),
                                    "median_a": a, "median_b": b, "relative_change": change,
                                    **copy.deepcopy(floor),
                                    "exceeds_floor": abs(change) > floor["floor"]
                                    if change is not None and floor["floor"] is not None else None})
        report["process_medians"] = rows
        report["advisory_comparisons"] = comparisons


class AaRunner:
    @staticmethod
    def pair_order(rep):
        if type(rep) is not int or rep < 1:
            raise ValueError("rep numbers start at one")
        return ("a", "b") if rep % 2 else ("b", "a")

    @staticmethod
    def write_report(directory, report):
        AaComparisons.refresh(report)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        temporary = directory / "report.json.tmp"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(directory / "report.json")
        lines = ["# CUDA A/A sampling diagnostics", "", report["warning"], "",
                 "Tiny reuse rows report state counts from individual GPU-event samples. "
                 "Wall times are summarized within the same GPU-labelled states. "
                 "Original per-process single-call medians and separate batch per-launch medians are shown below. "
                 "Late single-call rows are diagnostic only and have no calibrated floors.", "",
                 "| Rep | Label | Case | Path | Position | Fast | Intermediate | Slow |",
                 "|---:|---|---|---|---|---:|---:|---:|"]
        for process in report["repetitions"]:
            for row in process.get("single_call", []):
                if row["summary_kind"] == "state_counts":
                    count = row["states"]["counts"]
                    lines.append(f"| {process['rep']} | {process['label']} | {row['case']} | {row['path']} | "
                                 f"{row['position']} | {count['fast']} | {count['intermediate']} | {count['slow']} |")
        lines += ["", "## Per-process telemetry", "",
                  "Observed cores are sampled at worker and case boundaries. Background load is an interval average, not a peak.", "",
                  "| Rep | Label | Requested core | Observed cores | Background busy cores | Start UTC | End UTC |",
                  "|---:|---|---|---|---:|---|---|"]
        for process in report["repetitions"]:
            runtime = process.get("runtime", {})
            if runtime:
                cores = sorted({event["core"] for event in [runtime["start"], *process["case_events"], runtime["end"]]
                                if event["core"] is not None})
                cores = sorted(set(cores) | {span[edge]["core"] for span in process.get("case_spans", [])
                                            for edge in ("start", "end") if span[edge]["core"] is not None})
                lines.append(f"| {process['rep']} | {process['label']} | {runtime['requested_core']} | "
                             f"{', '.join(map(str, cores))} | {runtime['cpu_load']['background_busy_cores']:.6g} | "
                             f"{runtime['start']['utc']} | {runtime['end']['utc']} |")
        metadata = report.get("advisory_floors", {})
        lines += ["", "## Advisory floors and applicability", "",
                  f"Source: {metadata.get('path', 'missing')}. SHA256: {metadata.get('sha256', 'missing')}.", "",
                  metadata.get("applicability_note", "No advisory floor document loaded."), "",
                  "Floors are the supplied ci_frac fractions, independently selected for each metric and measurement. "
                  "Missing floors are explicit. Settings differences do not suppress measurements or stop collection.", "",
                  "A/B medians below are medians of collected process medians, excluding prewarm. "
                  "Relative change is (median_b - median_a) / median_a. Exceeds floor describes abs(relative change) > floor; "
                  "it is advisory only, with no pass/fail or exit effect. Undefined changes and comparisons are n/a."]
        if metadata:
            lines += ["", "| Setting | Calibration | Collected |", "|---|---:|---:|"]
            for key, value in metadata["calibration_settings"].items():
                lines.append(f"| {key} | {value} | {report['configuration'].get(key)} |")
        for title, measurement, position in (("Normal single-call", "single_call", "normal"),
                                              ("Batched per-launch", "batched_per_launch", "after_late"),
                                              ("Late single-call diagnostics only (uncalibrated)", "single_call", "late")):
            rows = [row for row in report["process_medians"]
                    if (row["measurement"], row["position"]) == (measurement, position)]
            lines += ["", "## " + title, "",
                      "Each process contributes its own median. Single-call and batch measurements remain independent.", "",
                      "| Rep | Label | Case/path/mode | Position | Launches per sample | GPU median ms | Wall median ms | GPU floor | Wall floor | Applicability |",
                      "|---:|---|---|---|---:|---:|---:|---|---|---|"]
            for row in rows:
                floors = row["advisory_floors"]
                name = "/".join(row[field] for field in ("case", "path", "mode"))
                lines.append(f"| {row['rep']} | {row['label']} | {name} | {position} | {row.get('launch_repetitions', 1)} | "
                             f"{row['medians_ms']['gpu_ms']:.9g} | {row['medians_ms']['wall_ms']:.9g} | "
                             f"{AaRunner.floor_text(floors['gpu_ms'])} | {AaRunner.floor_text(floors['wall_ms'])} | "
                             f"{floors['gpu_ms']['applicability']['status']} |")
            lines += ["", "### Advisory A/B comparison across process medians", "",
                      "| Case/path/mode | Metric | N A/B | Median A ms | Median B ms | Relative change | Floor | Exceeds floor (descriptive) | Applicability |",
                      "|---|---|---|---:|---:|---:|---|---|---|"]
            for row in report["advisory_comparisons"]:
                if (row["measurement"], row["position"]) != (measurement, position):
                    continue
                name = "/".join(row[field] for field in ("case", "path", "mode"))
                number = lambda value: "n/a" if value is None else f"{value:.9g}"
                change = "n/a" if row["relative_change"] is None else f"{row['relative_change']:+.6%}"
                exceeds = "n/a" if row["exceeds_floor"] is None else str(row["exceeds_floor"]).lower()
                lines.append(f"| {name} | {row['metric']} | {row['n_a']}/{row['n_b']} | "
                             f"{number(row['median_a'])} | {number(row['median_b'])} | {change} | "
                             f"{AaRunner.floor_text(row)} | {exceeds} | {row['applicability']['status']} |")
        lines += ["", f"Collection status: {report['status']}. This is operational status, not a performance verdict."]
        if report.get("error"):
            lines += ["", report["error"]]
        (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def floor_text(row):
        if row["floor"] is None:
            return "uncalibrated (diagnostic only)" if row["floor_status"] == "diagnostic_only" else "missing"
        return f"{row['floor']:.6%} (advisory)"

    @staticmethod
    def collect(args, worker=None):
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(parents=True, exist_ok=False)
        worker = AaWorker(args) if worker is None else worker
        report = {"schema_version": 2, "kind": "cuda_aa_sampling_diagnostics", "advisory": True,
                  "active": False, "gates_pass_fail": False, "status": "running", "prewarm": [], "repetitions": [],
                  "warning": "PROVISIONAL AND ADVISORY. Supplied floors are descriptive only, with no performance gates. "
                             "Fast/slow boundaries and batch count are diagnostic policy choices, not validated tolerances.",
                  "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  "host": {"platform": platform.platform(), "python": platform.python_version()},
                  "pair_order": "ab, ba, ab, ...", "started_utc": AaWorker.utc()}
        try:
            report["advisory_floors"] = AaComparisons.load(args.advisory_floors)
            cases = worker.catalog()
            report["selected_cases"] = cases
            # Both independent driver caches finish prewarming before A1 starts.
            for label in ("a", "b"):
                report["prewarm"].append(worker.run(label, 0, args.output_dir / "prewarm" / label, cases, prewarm=True))
                AaRunner.write_report(args.output_dir, report)
            for rep in range(1, args.reps + 1):
                for label in AaRunner.pair_order(rep):
                    record = worker.run(label, rep, args.output_dir / f"rep-{rep:03d}" / label, cases)
                    report["repetitions"].append(record)
                    AaRunner.write_report(args.output_dir, report)
            report["status"] = "completed"
        except Exception as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
        finally:
            report["ended_utc"] = AaWorker.utc()
            AaRunner.write_report(args.output_dir, report)
        return 0 if report["status"] == "completed" else 1

    @staticmethod
    def arguments(argv=None):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--exe", required=True, type=Path, help="one existing CUDA benchmark executable for both labels")
        parser.add_argument("--output-dir", required=True, type=Path, help="new artifact directory")
        parser.add_argument("--cache-dir", type=Path, default=AaArtifacts.ROOT / "build/aa-cache")
        parser.add_argument("--reps", required=True, type=int, help="fixed number of process pairs; no adaptive stopping")
        parser.add_argument("--samples", type=int, default=15)
        parser.add_argument("--warmups", type=int, default=3)
        parser.add_argument("--schedules", default=",".join(AaArtifacts.POLICIES))
        parser.add_argument("--mode", choices=("both", "allocate", "reuse"), default="both")
        parser.add_argument("--case", help="explicit one-workload subset; otherwise preserve the full native catalog")
        parser.add_argument("--smoke", action="store_true", help="retain every case; use --samples/--warmups to shorten")
        parser.add_argument("--device", type=int, default=0)
        parser.add_argument("--seed", type=int, default=20261029)
        parser.add_argument("--timeout-s", type=float, required=True, help="per-process safety cap, including cache prewarm")
        parser.add_argument("--driver-cache-max-bytes", type=int, default=1073741824)
        parser.add_argument("--batch-launches", type=int, default=100, help="provisional diagnostic batch size")
        parser.add_argument("--fast-max-us", type=float, default=8.0, help="observed fast-state upper edge, provisional")
        parser.add_argument("--slow-min-us", type=float, default=27.0, help="observed slow-state lower edge, provisional")
        parser.add_argument("--cpu-core", type=int, help="optional single core index; no affinity pin by default")
        parser.add_argument("--advisory-floors", type=Path, default=AaComparisons.source().OUTPUT,
                            help="validated inactive advisory floor document; never gates performance")
        args = parser.parse_args(argv)
        args.schedules = args.schedules.split(",")
        if not args.schedules or len(set(args.schedules)) != len(args.schedules) or set(args.schedules) - set(AaArtifacts.POLICIES):
            parser.error("--schedules must list distinct supported policies")
        for key, low, high in (("reps", 1, 1000000), ("samples", 1, 1000), ("warmups", 0, 100),
                               ("seed", 0, 2**32 - 1), ("device", 0, 2**31 - 1),
                               ("batch_launches", 1, 1000000), ("driver_cache_max_bytes", 1, 2**63 - 1)):
            if not low <= getattr(args, key) <= high:
                parser.error(f"--{key.replace('_', '-')} must be in {low}..{high}")
        if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
            parser.error("--timeout-s must be finite and positive")
        if not (math.isfinite(args.fast_max_us) and math.isfinite(args.slow_min_us) and 0 < args.fast_max_us < args.slow_min_us):
            parser.error("state edges must be finite and 0 < fast-max-us < slow-min-us")
        if args.cpu_core is not None and not 0 <= args.cpu_core < 64:
            parser.error("--cpu-core must be a plain index in 0..63; the worker validates available cores")
        return args

    @staticmethod
    def main(argv=None):
        args = AaRunner.arguments(argv)
        try:
            return AaRunner.collect(args)
        except (OSError, ValueError) as error:
            print(str(error), file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(AaRunner.main())
