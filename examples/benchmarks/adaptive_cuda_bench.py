#!/usr/bin/env python3
"""Compare CUDA benchmarks using fresh processes and predeclared statistical looks."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time

from benchmark_stopping import FixedCheckpointStopping, MedianInterval, StoppingConfig


class AdaptiveConfig:
    ROOT = Path(__file__).resolve().parents[2]
    DEFAULT = ROOT / "benchmarks/adaptive-defaults.json"
    FIELDS = {"description", "stopping", "warmups", "samples", "case_time_cap_s",
              "process_timeout_s", "listing_timeout_s", "order_seed", "driver_cache_max_bytes", "smoke",
              "suite_time_cap_s", "metric_floor_ms", "unresolvable_metrics", "provenance"}

    @staticmethod
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate config key: " + key)
            result[key] = value
        return result

    @staticmethod
    def load(path, smoke=False):
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=AdaptiveConfig.unique_object)
        if not isinstance(data, dict) or set(data) - AdaptiveConfig.FIELDS:
            raise ValueError("invalid or unknown adaptive configuration fields")
        profile = data.get("smoke", {})
        if not isinstance(profile, dict) or set(profile) - (AdaptiveConfig.FIELDS - {"smoke", "description", "provenance"}):
            raise ValueError("invalid or unknown smoke configuration fields")
        # Validate both profiles, including an unused smoke profile, before any launch.
        base = {key: value for key, value in data.items() if key not in ("description", "smoke")}
        AdaptiveConfig.validate(base)
        smoke_config = {**base, **profile}
        AdaptiveConfig.validate(smoke_config)
        return smoke_config if smoke else base

    @staticmethod
    def validate(data):
        expected = AdaptiveConfig.FIELDS - {"description", "smoke", "provenance"}
        if set(data) - {"provenance"} != expected:
            raise ValueError("missing adaptive config fields: " + ", ".join(sorted(expected - set(data))))
        StoppingConfig.from_dict(data["stopping"])
        if set(data["stopping"]) != {"checkpoints", "min_reps", "max_reps", "error_rate", "relative_band"}:
            raise ValueError("stopping config must explicitly set every threshold and repetition count")
        for key, low, high in (("warmups", 0, 100), ("samples", 1, 1000),
                               ("order_seed", 0, 2**32 - 1), ("driver_cache_max_bytes", 1, 2**63 - 1)):
            if type(data[key]) is not int or not low <= data[key] <= high:
                raise ValueError(f"{key} must be an integer in {low}..{high}")
        for key in ("case_time_cap_s", "suite_time_cap_s", "process_timeout_s", "listing_timeout_s"):
            if type(data[key]) not in (int, float) or not math.isfinite(data[key]) or data[key] <= 0:
                raise ValueError(key + " must be finite and positive")
        if (type(data["metric_floor_ms"]) not in (int, float) or
                not math.isfinite(data["metric_floor_ms"]) or data["metric_floor_ms"] < 0):
            raise ValueError("metric_floor_ms must be finite and nonnegative; zero disables it")
        if "provenance" in data and not isinstance(data["provenance"], dict):
            raise ValueError("provenance must be an object")
        if not isinstance(data["unresolvable_metrics"], list):
            raise ValueError("unresolvable_metrics must be a list")
        seen = set()
        for row in data["unresolvable_metrics"]:
            columns = {"case", "mode", "metric", "baseline_schedule", "candidate_schedule", "reason"}
            if (not isinstance(row, dict) or set(row) != columns or
                    any(not isinstance(v, str) or not v for v in row.values()) or
                    row["metric"] not in ("gpu_ms", "wall_ms") or row["mode"] not in ("allocate", "reuse")):
                raise ValueError("invalid unresolvable metric policy")
            identity = tuple(row[key] for key in sorted(columns - {"reason"}))
            if identity in seen:
                raise ValueError("duplicate unresolvable metric policy")
            seen.add(identity)


class Artifacts:
    _validator = None

    @staticmethod
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def validator():
        if not __debug__:
            raise ValueError("Python -O disables existing artifact assertions; run without -O")
        if Artifacts._validator is None:
            path = AdaptiveConfig.ROOT / "tests/examples/test_cuda_bench.py"
            spec = importlib.util.spec_from_file_location("adaptive_artifact_checks", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            Artifacts._validator = module
        return Artifacts._validator

    @staticmethod
    def read(directory, case, schedule, modes, config, seed, device):
        # Keep the existing checks for every raw sample, median, plan, and source.
        Artifacts.validator().validate(directory)
        metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        expected = {"warmups": config["warmups"], "samples": config["samples"],
                    "device": device, "schedules": [schedule]}
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("worker configuration differs from requested configuration")
        if [entry["name"] for entry in metadata["cases"]] != [case]:
            raise ValueError("worker omitted or added a case")
        if metadata["seed"] != seed:
            raise ValueError("worker changed the input seed")
        with (directory / "summary.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(modes) or {row["mode"] for row in rows} != set(modes):
            raise ValueError("worker omitted or added a mode")
        medians = {f"{row['mode']}/{metric}": float(row[metric])
                   for row in rows for metric in ("gpu_ms", "wall_ms")}
        if any(not math.isfinite(value) or value <= 0 for value in medians.values()):
            raise ValueError("process medians must be finite and positive")
        # Compare inputs/reference semantics across arms, while allowing plans to differ.
        workload = metadata["cases"][0]
        identity = {key: workload[key] for key in ("name", "kind", "expression", "seed", "inputs", "output", "reference")}
        return medians, identity

    @staticmethod
    def json_safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: Artifacts.json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Artifacts.json_safe(item) for item in value]
        return value

    @staticmethod
    def write_report(directory, report):
        text = json.dumps(Artifacts.json_safe(report), indent=2, allow_nan=False) + "\n"
        temporary = directory / "report.json.tmp"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(directory / "report.json")
        lines = ["# Adaptive CUDA benchmark", "", report["settings_note"], "",
                 "Ratios are candidate / baseline. Lower is faster. GPU events and wall time are separate.",
                 "A capped or incomplete comparison is unresolvable, never a pass.", "",
                 "| Case | Mode | Metric | Result | Reps per executable | Ratio interval |",
                 "|---|---|---|---|---:|---|"]
        for case in report["results"]:
            for key, result in case["metrics"].items():
                mode, metric = key.split("/")
                interval = result.get("interval")
                bounds = (" to ".join(f"{v:.6g}" if math.isfinite(v) else "unbounded" for v in interval)
                          if interval else "unavailable")
                lines.append(f"| {case['case']} | {mode} | {metric} | {result['status']} | "
                             f"{result['reps']} | {bounds} |")
        for case in report["results"]:
            lines.extend(["", f"{case['case']}: {case['status']}, {case['reason']}. "
                          f"Total elapsed wall time: {case['elapsed_s']:.3f} s.", ""])
        (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


class ProcessWorker:
    def __init__(self, candidate, baseline, cache_directory, config, *, seed, device, mode,
                 candidate_schedule, baseline_schedule, smoke=False):
        self.executables = {"candidate": Path(candidate).resolve(), "baseline": Path(baseline).resolve()}
        self.schedules = {"candidate": candidate_schedule, "baseline": baseline_schedule}
        self.hashes = {arm: Artifacts.digest(exe) for arm, exe in self.executables.items()}
        self.cache = Path(cache_directory).resolve()
        self.config, self.seed, self.device, self.mode = config, seed, device, mode
        self.modes = ("allocate", "reuse") if mode == "both" else (mode,)
        self.suite = "smoke" if smoke else "representative"
        self.environment = os.environ.copy()
        self.environment.update(CUDA_CACHE_PATH=str(self.cache / "driver"), CUDA_CACHE_DISABLE="0",
                                CUDA_CACHE_MAXSIZE=str(config["driver_cache_max_bytes"]))

    def catalog(self, arm):
        result = subprocess.run([str(self.executables[arm]), "--list", "--suite", self.suite,
                                 "--seed", str(self.seed)], env=self.environment,
                                capture_output=True, text=True, check=True,
                                timeout=self.config["listing_timeout_s"])
        entries = json.loads(result.stdout)
        if not isinstance(entries, list) or not entries:
            raise ValueError("worker returned an empty or invalid case catalog")
        names = []
        for entry in entries:
            name = entry.get("name") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                raise ValueError("worker returned an invalid case name")
            names.append(name)
        if len(set(names)) != len(names):
            raise ValueError("worker returned duplicate cases")
        return names

    def run(self, arm, case, directory, timeout):
        if Artifacts.digest(self.executables[arm]) != self.hashes[arm]:
            raise ValueError(arm + " executable changed during run")
        directory.mkdir(parents=True, exist_ok=False)
        (self.cache / "driver").mkdir(parents=True, exist_ok=True)
        command = [str(self.executables[arm]), "--require", "--case", case, "--suite", self.suite,
                   "--schedule", self.schedules[arm], "--mode", self.mode,
                   "--device", str(self.device), "--seed", str(self.seed),
                   "--warmups", str(self.config["warmups"]), "--samples", str(self.config["samples"]),
                   "--cache-dir", str(self.cache / "nvrtc"), "--output-dir", str(directory / "results")]
        started = time.monotonic()
        record = {"arm": arm, "command": command, "timeout_s": timeout}
        try:
            with (directory / "stdout.csv").open("w", encoding="utf-8") as stdout, \
                    (directory / "stderr.txt").open("w", encoding="utf-8") as stderr:
                with subprocess.Popen(command, stdout=stdout, stderr=stderr, env=self.environment) as process:
                    record["pid"] = process.pid
                    try:
                        process.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        record["timed_out"] = True
                        raise
                    finally:
                        record["returncode"] = process.returncode
            if process.returncode:
                raise RuntimeError(f"{arm} worker exited {process.returncode}; see {directory / 'stderr.txt'}")
            medians, identity = Artifacts.read(directory / "results", case, self.schedules[arm], self.modes,
                                              self.config, self.seed, self.device)
            if Artifacts.digest(self.executables[arm]) != self.hashes[arm]:
                raise ValueError(arm + " executable changed during run")
            record["medians"] = medians
            return medians, identity
        finally:
            record["elapsed_s"] = time.monotonic() - started
            record["artifact_sha256"] = {str(path.relative_to(directory)): Artifacts.digest(path)
                                         for path in sorted(directory.rglob("*")) if path.is_file()}
            (directory / "process.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


class AdaptiveRunner:
    DECIDED = {"equivalent", "faster", "slower"}

    @staticmethod
    def case(worker, name, directory, config, available=True, *, deadline=None, calibration=False):
        started = time.monotonic()
        stopping = StoppingConfig.from_dict(config["stopping"])
        keys = [f"{mode}/{metric}" for mode in worker.modes for metric in ("gpu_ms", "wall_ms")]
        samples = {arm: {key: [] for key in keys} for arm in ("candidate", "baseline")}
        result = {"case": name, "status": "running", "reason": "", "reps": 0,
                  "metrics": {}, "looks": [], "process_order": [], "process_medians": samples}
        rng = random.Random(config["order_seed"])
        reason, failure = "rep_cap", False
        identities = {}
        suppressed = {}
        if not calibration:
            for row in config["unresolvable_metrics"]:
                if (row["case"] == name and row["baseline_schedule"] == worker.schedules["baseline"] and
                        row["candidate_schedule"] == worker.schedules["candidate"]):
                    key = row["mode"] + "/" + row["metric"]
                    if key in keys:
                        suppressed[key] = "configured unresolvable: " + row["reason"]
        if not available:
            reason = "case missing from one executable's catalog; no baseline comparison"
        elif len(suppressed) == len(keys):
            reason = "all metrics configured unresolvable"
        else:
            for rep in range(1, stopping.max_reps + 1):
                pair = {}
                order = ["candidate", "baseline"]
                rng.shuffle(order)
                result["process_order"].append(order)
                try:
                    for arm in order:
                        remaining = config["case_time_cap_s"] - (time.monotonic() - started)
                        if deadline is not None:
                            remaining = min(remaining, deadline - time.monotonic())
                        if remaining <= 0:
                            raise TimeoutError("case_time_cap")
                        timeout = min(remaining, config["process_timeout_s"])
                        pair[arm], identity = worker.run(arm, name, directory / f"rep-{rep:04d}" / arm, timeout)
                        if set(pair[arm]) != set(keys):
                            raise ValueError("worker omitted or added a metric")
                        if any(not math.isfinite(v) or v <= 0 for v in pair[arm].values()):
                            raise ValueError("invalid process median")
                        if identities and identity != next(iter(identities.values())):
                            raise ValueError("input/reference identity changed between processes")
                        identities[arm] = identity
                    if (time.monotonic() - started >= config["case_time_cap_s"] or
                            (deadline is not None and time.monotonic() >= deadline)):
                        raise TimeoutError("case_time_cap")
                except subprocess.TimeoutExpired:
                    reason = "case_time_cap" if timeout == remaining else "process_timeout"
                    break
                except TimeoutError:
                    reason = "case_time_cap"
                    break
                except Exception as error:
                    # Malformed artifacts can raise exceptions such as IndexError
                    # inside the existing validator. Preserve all later case rows.
                    # KeyboardInterrupt and SystemExit deliberately propagate.
                    reason, failure = f"{type(error).__name__}: {error}", True
                    break
                # A repetition contributes exactly one checked median per arm/metric.
                # Incomplete pairs never enter the statistical sample.
                for arm in pair:
                    for key in keys:
                        samples[arm][key].append(pair[arm][key])
                result["reps"] = rep
                if rep not in stopping.checkpoints:
                    continue
                look = {"reps": rep, "metrics": {}}
                for key in keys:
                    if not calibration and (key in suppressed or
                            result["metrics"].get(key, {}).get("status") in AdaptiveRunner.DECIDED):
                        continue
                    if (not calibration and config["metric_floor_ms"] > 0 and
                            MedianInterval.median(samples["baseline"][key]) < config["metric_floor_ms"]):
                        suppressed[key] = "baseline process median below configured metric_floor_ms"
                        result["metrics"][key] = {"status": "unresolvable", "reps": rep, "interval": None,
                                                   "baseline_median": MedianInterval.median(samples["baseline"][key])}
                        continue
                    decision = FixedCheckpointStopping.evaluate(samples["candidate"][key], samples["baseline"][key],
                                                                 stopping, metric_count=len(keys))
                    look["metrics"][key] = decision
                    result["metrics"][key] = decision
                result["looks"].append(look)
                statuses = [entry["status"] for entry in result["metrics"].values()]
                # A demonstrated regression resolves the case immediately. An improvement
                # in one metric still needs the others checked for a regression.
                pending = set(keys) - set(suppressed) - {
                    key for key, entry in result["metrics"].items() if entry.get("status") in AdaptiveRunner.DECIDED}
                if not calibration and ("slower" in statuses or not pending):
                    reason = "checkpoint_decision"
                    break
        if (deadline is not None and time.monotonic() >= deadline and not failure and
                reason != "checkpoint_decision"):
            reason = "suite_time_cap"
        if calibration and result["reps"] == stopping.max_reps:
            reason = "calibration_rep_cap"
        for key in keys:
            entry = result["metrics"].get(key, {"reps": result["reps"], "interval": None})
            if (failure or entry.get("status") not in AdaptiveRunner.DECIDED or
                    (calibration and result["reps"] < stopping.max_reps)):
                entry = {**entry, "status": "failed" if failure else "unresolvable",
                         "reason": reason if failure else suppressed.get(key, reason)}
            result["metrics"][key] = entry
        statuses = {entry["status"] for entry in result["metrics"].values()}
        result["status"] = ("failed" if failure else "slower" if "slower" in statuses else
                            "unresolvable" if "unresolvable" in statuses else
                            "faster" if "faster" in statuses else "equivalent")
        result["reason"], result["elapsed_s"] = reason, time.monotonic() - started
        return result

    @staticmethod
    def main(argv=None):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--exe", type=Path, required=True, help="candidate cuda_bench executable")
        parser.add_argument("--baseline-exe", type=Path, help="defaults to --exe for a schedule comparison")
        schedules = ("baseline", "default", "tile16", "scalar-reduction", "scalar32-reduction", "staged32-reduction")
        parser.add_argument("--schedule", choices=schedules, default="default")
        parser.add_argument("--baseline-schedule", choices=schedules,
                            help="default baseline, or match --schedule in A/A calibration")
        parser.add_argument("--mode", choices=("both", "allocate", "reuse"), default="both")
        parser.add_argument("--case", action="append", dest="cases", help="explicit subset; repeat for several cases")
        parser.add_argument("--device", type=int, default=0)
        parser.add_argument("--seed", type=int, default=20261017, help="fixed native input seed")
        parser.add_argument("--config", type=Path, default=AdaptiveConfig.DEFAULT)
        parser.add_argument("--smoke", action="store_true", help="smaller configured budgets, same case catalog")
        parser.add_argument("--list", action="store_true", help="list case coverage without timing or requiring a GPU")
        parser.add_argument("--cache-dir", type=Path, default=AdaptiveConfig.ROOT / "build/benchmark-cache")
        parser.add_argument("--output-dir", type=Path, help="new report directory; required unless --list")
        parser.add_argument("--calibrate", action="store_true",
                            help="same binary/schedule A/A, fixed max-rep pilot; never stops on timing decisions")
        parser.add_argument("--calibration-source-revision", help="operator-declared SHA for the A/A binary")
        parser.add_argument("--write-config", type=Path, help="write pilot-derived config after --calibrate")
        args = parser.parse_args(argv)
        try:
            if args.device < 0 or not 0 <= args.seed <= 2**32 - 1:
                raise ValueError("require device >= 0 and seed in 0..4294967295")
            config = AdaptiveConfig.load(args.config, args.smoke)
            if args.write_config and not args.calibrate:
                raise ValueError("--write-config requires --calibrate")
            if args.write_config and args.write_config.exists():
                raise ValueError("--write-config must name a new file")
            if args.calibration_source_revision and (not args.calibrate or
                    not re.fullmatch(r"[0-9a-fA-F]{7,40}", args.calibration_source_revision)):
                raise ValueError("--calibration-source-revision requires --calibrate and a Git SHA")
            baseline_schedule = args.baseline_schedule or (args.schedule if args.calibrate else "baseline")
            worker = ProcessWorker(args.exe, args.baseline_exe or args.exe, args.cache_dir, config,
                                   seed=args.seed, device=args.device, mode=args.mode,
                                   candidate_schedule=args.schedule, baseline_schedule=baseline_schedule,
                                   smoke=args.smoke)
            if args.calibrate and (worker.hashes["candidate"] != worker.hashes["baseline"] or
                                   worker.schedules["candidate"] != worker.schedules["baseline"]):
                raise ValueError("A/A calibration requires identical executable hashes and schedules")
            suite_started = time.monotonic()
            catalogs = {arm: worker.catalog(arm) for arm in ("candidate", "baseline")}
            names = list(dict.fromkeys(catalogs["candidate"] + catalogs["baseline"]))
            if args.cases:
                unknown = set(args.cases) - set(names)
                if unknown:
                    raise ValueError("unknown cases: " + ", ".join(sorted(unknown)))
                names = [name for name in names if name in args.cases]
            if args.list:
                print(json.dumps({"selected_cases": names, "catalogs": catalogs}, indent=2))
                return 0
            if args.output_dir is None:
                raise ValueError("--output-dir is required unless --list")
            Artifacts.validator()
            args.output_dir.mkdir(parents=True, exist_ok=False)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            parser.error(str(error))
        report = {"schema_version": 1, "status": "running", "config": config, "smoke": args.smoke,
                  "calibration": args.calibrate, "calibration_source_revision": args.calibration_source_revision,
                  "settings_note": "PROVISIONAL settings. The lyrica revision comparison is not A/A calibration. "
                                   "Pilot-derived settings require a fresh independent confirmation run.",
                  "method": "Fixed checkpoints; exact order-statistic median intervals; Bonferroni split per case "
                            "over looks, timing metrics/modes, and both executables. No suite-wide guarantee.",
                  "interval_note": "Null interval endpoints mean unbounded; null intervals mean no completed look.",
                  "sample_unit": "One fresh process per executable per rep; median of checked inner samples.",
                  "catalogs": catalogs, "selected_cases": names, "explicit_case_selection": args.cases,
                  "executables": {arm: {"path": str(exe), "sha256": worker.hashes[arm],
                                         "schedule": worker.schedules[arm]} for arm, exe in worker.executables.items()},
                  "environment": {"platform": platform.platform(), "python": platform.python_version(),
                                  "device": args.device, "input_seed": args.seed,
                                  "cuda": {key: value for key, value in worker.environment.items()
                                           if key.startswith("CUDA_")}},
                  "cache_directory": str(worker.cache), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "harness_sha256": {str(path.relative_to(AdaptiveConfig.ROOT)): Artifacts.digest(path)
                                      for path in (Path(__file__), AdaptiveConfig.ROOT / "examples/benchmarks/benchmark_stopping.py",
                                                   AdaptiveConfig.ROOT / "examples/benchmarks/benchmark_calibration.py",
                                                   AdaptiveConfig.ROOT / "tests/examples/test_cuda_bench.py")},
                  "results": []}
        Artifacts.write_report(args.output_dir, report)
        deadline = suite_started + config["suite_time_cap_s"]
        for name in names:
            print(name, file=sys.stderr, flush=True)
            available = all(name in catalog for catalog in catalogs.values())
            result = AdaptiveRunner.case(worker, name, args.output_dir / name, config, available,
                                         deadline=deadline, calibration=args.calibrate)
            report["results"].append(result)
            Artifacts.write_report(args.output_dir, report)
        report["status"] = "complete"
        report["elapsed_s"] = time.monotonic() - suite_started
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        Artifacts.write_report(args.output_dir, report)
        if args.write_config:
            from benchmark_calibration import Calibration
            recommendation = Calibration.recommend(report)
            # Validate the exact emitted config before publishing it. Loading it
            # later starts a new run; this pilot is never confirmatory evidence.
            adaptive = {key: value for key, value in recommendation.items() if key not in ("description", "smoke")}
            AdaptiveConfig.validate(adaptive)
            with args.write_config.open("x", encoding="utf-8") as stream:
                json.dump(recommendation, stream, indent=2, allow_nan=False)
                stream.write("\n")
        print(args.output_dir / "report.md")
        statuses = {case["status"] for case in report["results"]}
        # Uncertainty is a non-success exit, distinct from a detected regression/failure.
        return 1 if statuses & {"failed", "slower"} else 2 if "unresolvable" in statuses else 0


if __name__ == "__main__":
    sys.exit(AdaptiveRunner.main())
