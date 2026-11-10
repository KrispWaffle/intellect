#!/usr/bin/env python3
"""Synthetic adaptive runner tests. The fake worker never loads CUDA."""

import argparse
from contextlib import redirect_stdout
import copy
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/benchmarks"))
import adaptive_cuda_bench as adaptive


class FakeWorker:
    @staticmethod
    def write(directory, case="small", schedule="default", modes=("allocate", "reuse"),
              samples=3, warmups=1, seed=42, device=0):
        checks = adaptive.Artifacts.validator()
        directory.mkdir(parents=True, exist_ok=False)
        plan = checks.schedule_plan(case, schedule, [17, 31], [31, 33], None)
        (directory / plan["source_file"]).write_bytes(b"code")
        config = {"schema_version": 2, "status": "passed", "schedule": schedule, "schedules": [schedule],
                  "warmups": warmups, "samples": samples, "mode": "both" if len(modes) == 2 else modes[0],
                  "suite": "representative", "seed": seed, "device": device,
                  "verify_corpus": False, "corpus_configurations": 0,
                  "cases": [{"name": case, "kind": "matmul", "size_class": "small", "seed": seed,
                             "expression": "matmul(a,b)",
                             "reference": "strict_matmul", "inputs": [[17, 31], [31, 33]],
                             "output": [17, 33], "plans": {schedule: plan}}]}
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        summary, raw = [], []
        for mode in modes:
            gpu, wall = (1.0, 2.0) if schedule == "baseline" else (1.001, 2.001)
            row = {"case": case, "kind": "matmul", "size_class": "small", "seed": seed,
                   "path": schedule, "mode": mode, "input_shapes": "[17,31];[31,33]",
                   "output_shape": "[17,33]", "warmups": warmups, "samples": samples,
                   "output_elements": 17 * 33, "launch_count": plan["launch_count"],
                   "logical_scratch_bytes": plan["logical_scratch_bytes"], "source_bytes": 4,
                   "correctness": "passed", "stage_schedules": plan["stage_schedules"],
                   "tiled_stages": plan["tiled_stages"], "fused_stages": plan["fused_stages"],
                   **{key: 0.01 for key in checks.SUMMARY_TIMINGS},
                   "compile_wall_ms": 0.1, "first_wall_ms": 0.1, "gpu_ms": gpu, "wall_ms": wall}
            summary.append(row)
            for index in range(samples):
                raw.append({"case": case, "path": schedule, "mode": mode, "sample": index,
                            **{key: 0.01 for key in checks.CALL_TIMINGS},
                            "gpu_ms": gpu, "wall_ms": wall, "order": 0})
        for name, rows in (("summary.csv", summary), ("samples.csv", raw)):
            with (directory / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    @staticmethod
    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--list", action="store_true")
        parser.add_argument("--require", action="store_true")
        for option in ("case", "suite", "schedule", "mode", "device", "seed", "warmups", "samples",
                       "cache-dir", "output-dir"):
            parser.add_argument("--" + option)
        args = parser.parse_args(sys.argv[2:])
        if args.list:
            print(json.dumps([{"name": "small"}, {"name": "second"}]))
            return 0
        directory = Path(args.output_dir)
        record = {"pid": os.getpid(), "driver_cache": os.environ["CUDA_CACHE_PATH"],
                  "cache_disabled": os.environ["CUDA_CACHE_DISABLE"], "nvrtc_cache": args.cache_dir}
        (directory.parent / "fake-process.json").write_text(json.dumps(record), encoding="utf-8")
        if os.environ.get("ADAPTIVE_FAKE_TIMEOUT"):
            time.sleep(60)
        if os.environ.get("ADAPTIVE_FAKE_FAIL"):
            return 3
        modes = ("allocate", "reuse") if args.mode == "both" else (args.mode,)
        FakeWorker.write(directory, args.case, args.schedule, modes, int(args.samples), int(args.warmups),
                         int(args.seed), int(args.device))
        return 0


class MemoryWorker:
    modes = ("reuse",)
    schedules = {"baseline": "baseline", "candidate": "default"}

    def __init__(self, candidate=1.0, baseline=1.0, error=None):
        self.values = {"candidate": candidate, "baseline": baseline}
        self.calls, self.error = [], error

    def run(self, arm, case, directory, timeout):
        self.calls.append((arm, case, directory, timeout))
        if self.error:
            raise self.error
        value = self.values[arm]
        if callable(value):
            value = value(len(self.calls))
        return {"reuse/gpu_ms": value, "reuse/wall_ms": value * 2}, {"name": case}


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="adaptive-tests-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = adaptive.AdaptiveConfig.load(adaptive.AdaptiveConfig.DEFAULT)
        self.config.update(case_time_cap_s=120, process_timeout_s=10, warmups=1, samples=3)
        self.config["stopping"].update(checkpoints=[12, 24], min_reps=12, max_reps=24)

    def run_case(self, worker, config=None):
        return adaptive.AdaptiveRunner.case(worker, "small", self.directory / "case", config or self.config)

    def test_early_equivalence_and_both_outside_directions(self):
        for value, status in ((1.001, "equivalent"), (0.8, "faster"), (1.2, "slower")):
            worker = MemoryWorker(candidate=value)
            result = self.run_case(worker)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["reps"], 12)
            self.assertEqual(len(worker.calls), 24)
            self.assertEqual([look["reps"] for look in result["looks"]], [12])
            self.assertEqual(len({str(call[2]) for call in worker.calls}), 24)
            self.assertTrue(all(len(v) == 12 for arm in result["process_medians"].values() for v in arm.values()))

    def test_boundary_hits_rep_cap_without_pass(self):
        result = self.run_case(MemoryWorker(candidate=1.05))
        self.assertEqual(result["status"], "unresolvable")
        self.assertEqual(result["reps"], 24)
        self.assertEqual([look["reps"] for look in result["looks"]], [12, 24])

    def test_tiny_metrics_are_unresolvable_without_lowering_other_error_budgets(self):
        worker = MemoryWorker(candidate=0.009, baseline=0.010)
        result = self.run_case(worker)
        self.assertEqual(result["metrics"]["reuse/gpu_ms"]["status"], "unresolvable")
        self.assertIn("metric_floor_ms", result["metrics"]["reuse/gpu_ms"]["reason"])
        self.assertEqual(result["metrics"]["reuse/wall_ms"]["status"], "faster")
        self.assertEqual(result["status"], "unresolvable")
        self.assertEqual(result["reps"], 12)

    def test_pilot_exclusions_remain_visible_without_launching_workers(self):
        self.config["unresolvable_metrics"] = [
            {"case": "small", "mode": "reuse", "metric": metric, "baseline_schedule": "baseline",
             "candidate_schedule": "default", "reason": "A/A pilot did not resolve"}
            for metric in ("gpu_ms", "wall_ms")]
        worker = MemoryWorker()
        result = self.run_case(worker)
        self.assertEqual(result["status"], "unresolvable")
        self.assertEqual(result["reps"], 0)
        self.assertFalse(worker.calls)
        self.assertEqual(len(result["metrics"]), 2)

    def test_calibration_collects_fixed_maximum_even_after_clear_early_decision(self):
        worker = MemoryWorker(candidate=1.001)
        result = adaptive.AdaptiveRunner.case(worker, "small", self.directory / "pilot", self.config, calibration=True)
        self.assertEqual(result["reps"], 24)
        self.assertEqual(len(worker.calls), 48)
        self.assertEqual([look["reps"] for look in result["looks"]], [12, 24])
        self.assertTrue(all(len(look["metrics"]) == 2 for look in result["looks"]))
        self.assertEqual(result["reason"], "calibration_rep_cap")

    def test_calibration_cap_after_early_equivalence_cannot_pass(self):
        worker = MemoryWorker(candidate=1.001)
        original = worker.run

        def run(*args):
            if len(worker.calls) >= 24:
                raise subprocess.TimeoutExpired("fake", 0.01)
            return original(*args)

        with patch.object(worker, "run", side_effect=run):
            result = adaptive.AdaptiveRunner.case(worker, "small", self.directory, self.config, calibration=True)
        self.assertEqual(result["reps"], 12)
        self.assertEqual(result["status"], "unresolvable")
        self.assertTrue(all(row["status"] == "unresolvable" for row in result["metrics"].values()))
        self.assertTrue(all(row["status"] == "equivalent" for row in result["looks"][0]["metrics"].values()))

    def test_exhausted_suite_keeps_later_cases_without_launches(self):
        worker = MemoryWorker()
        for name in ("first", "second"):
            result = adaptive.AdaptiveRunner.case(worker, name, self.directory / name, self.config, deadline=0)
            self.assertEqual(result["status"], "unresolvable")
            self.assertEqual(result["reason"], "suite_time_cap")
            self.assertEqual(result["case"], name)
            self.assertEqual(len(result["metrics"]), 2)
        self.assertFalse(worker.calls)

    def test_unexpected_artifact_exception_fails_case_without_aborting_next_case(self):
        worker = MemoryWorker(error=IndexError("malformed stage"))
        self.assertEqual(self.run_case(worker)["status"], "failed")
        worker.error = None
        self.assertEqual(self.run_case(worker)["status"], "equivalent")

    def test_config_budget_derivation_from_provisional_digest(self):
        evidence = json.loads((ROOT / "benchmarks/lyrica-provisional.json").read_text())
        config = adaptive.AdaptiveConfig.load(adaptive.AdaptiveConfig.DEFAULT)
        self.assertFalse(evidence["same_sha_aa_had_run_at_this_digest"])
        self.assertEqual(config["stopping"]["min_reps"], evidence["reps_per_side"])
        self.assertEqual(config["stopping"]["max_reps"], 2 * evidence["reps_per_side"])
        self.assertEqual(config["stopping"]["checkpoints"], [10, 20])
        self.assertEqual(config["suite_time_cap_s"], evidence["total_wall_s"] / 2)
        maximum = evidence["timed_processes"]["full_suite_isolation"]["max_s"]
        self.assertEqual(config["process_timeout_s"], maximum)
        self.assertEqual(config["case_time_cap_s"], 2 * maximum)

    def test_time_cap_before_first_look_is_unresolvable(self):
        self.config["case_time_cap_s"] = 0.1
        worker = MemoryWorker()
        with patch.object(adaptive.time, "monotonic", side_effect=[0, 1, 2]):
            result = self.run_case(worker)
        self.assertEqual(result["status"], "unresolvable")
        self.assertEqual(result["reps"], 0)
        self.assertFalse(worker.calls)

    def test_partial_pair_and_timeout_are_not_observations(self):
        worker = MemoryWorker()
        original = worker.run

        def run(*args):
            if worker.calls:
                raise subprocess.TimeoutExpired("fake", 0.01)
            return original(*args)

        with patch.object(worker, "run", side_effect=run):
            result = self.run_case(worker)
        self.assertEqual(result["status"], "unresolvable")
        self.assertEqual(result["reps"], 0)
        self.assertFalse(result["process_medians"]["candidate"]["reuse/gpu_ms"])

    def test_failure_missing_case_and_nonfinite_samples_are_explicit(self):
        for worker in (MemoryWorker(error=RuntimeError("incorrect result")), MemoryWorker(candidate=float("nan")),
                       MemoryWorker(candidate=0)):
            result = self.run_case(worker)
            self.assertEqual(result["status"], "failed")
            self.assertTrue(all(entry["status"] == "failed" for entry in result["metrics"].values()))
        worker = MemoryWorker()
        result = adaptive.AdaptiveRunner.case(worker, "missing", self.directory, self.config, available=False)
        self.assertEqual(result["status"], "unresolvable")
        self.assertFalse(worker.calls)

    def test_input_identity_mismatch_fails(self):
        worker = MemoryWorker()
        original = worker.run

        def run(arm, *args):
            medians, identity = original(arm, *args)
            return medians, {**identity, "seed": arm}

        with patch.object(worker, "run", side_effect=run):
            self.assertEqual(self.run_case(worker)["status"], "failed")

    def test_config_rejects_unknown_invalid_and_duplicate_fields(self):
        original = json.loads(adaptive.AdaptiveConfig.DEFAULT.read_text())
        for key, value in (("max_repps", 9), ("samples", 0), ("case_time_cap_s", float("inf")),
                           ("warmups", True), ("process_timeout_s", -1), ("stopping", {"checkponts": [2]})):
            data = copy.deepcopy(original)
            data[key] = value
            path = self.directory / "config.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                adaptive.AdaptiveConfig.load(path)
        path.write_text('{"samples":3,"samples":4}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            adaptive.AdaptiveConfig.load(path)

    def test_artifact_checks_and_inner_medians_are_preserved(self):
        directory = self.directory / "artifacts"
        FakeWorker.write(directory)
        medians, _ = adaptive.Artifacts.read(directory, "small", "default", ("allocate", "reuse"), self.config, 42, 0)
        self.assertEqual(medians["reuse/gpu_ms"], 1.001)
        # The original validator rejects a summary that disagrees with its raw samples.
        path = directory / "summary.csv"
        path.write_text(path.read_text().replace("1.001", "1.002"))
        with self.assertRaises(AssertionError):
            adaptive.Artifacts.read(directory, "small", "default", ("allocate", "reuse"), self.config, 42, 0)

    @staticmethod
    def fake_popen(original):
        def start(command, *args, **kwargs):
            return original([sys.executable, str(Path(__file__).resolve()), "--fake-worker", *command[1:]],
                            *args, **kwargs)
        return start

    def test_smoke_cli_uses_real_fresh_processes_and_shared_cache_for_every_case(self):
        config = json.loads(adaptive.AdaptiveConfig.DEFAULT.read_text())
        config["smoke"].update(case_time_cap_s=120, process_timeout_s=10)
        path = self.directory / "settings.json"
        path.write_text(json.dumps(config))
        output = self.directory / "report"
        with patch.object(adaptive.subprocess, "Popen", side_effect=self.fake_popen(subprocess.Popen)), \
                redirect_stdout(io.StringIO()):
            code = adaptive.AdaptiveRunner.main(["--exe", sys.executable, "--config", str(path), "--smoke",
                                                "--output-dir", str(output), "--cache-dir", str(self.directory / "cache")])
        self.assertEqual(code, 0)
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(report["selected_cases"], ["small", "second"])
        self.assertEqual([row["case"] for row in report["results"]], ["small", "second"])
        records = [json.loads(path.read_text()) for path in output.rglob("fake-process.json")]
        self.assertEqual(len(records), 40)
        self.assertTrue(all(record["pid"] != os.getpid() for record in records))
        # PID reuse by the OS is allowed; every process has its own Popen and artifact directory.
        for row in report["results"]:
            self.assertEqual(row["reps"], 10)
            for rep in (output / row["case"]).glob("rep-*"):
                a, b = [json.loads((rep / arm / "process.json").read_text()) for arm in ("candidate", "baseline")]
                self.assertEqual(a["returncode"], 0)
                self.assertEqual(b["returncode"], 0)
                self.assertTrue(a["artifact_sha256"])
        self.assertEqual({record["cache_disabled"] for record in records}, {"0"})
        self.assertEqual(len({record["driver_cache"] for record in records}), 1)
        self.assertEqual(len({record["nvrtc_cache"] for record in records}), 1)

    def test_real_timed_out_process_is_reaped_and_recorded(self):
        worker = adaptive.ProcessWorker(sys.executable, sys.executable, self.directory / "cache", self.config,
                                        seed=42, device=0, mode="reuse", candidate_schedule="default",
                                        baseline_schedule="baseline")
        worker.environment["ADAPTIVE_FAKE_TIMEOUT"] = "1"
        with patch.object(adaptive.subprocess, "Popen", side_effect=self.fake_popen(subprocess.Popen)):
            with self.assertRaises(subprocess.TimeoutExpired):
                worker.run("candidate", "small", self.directory / "process", 0.5)
        record = json.loads((self.directory / "process/process.json").read_text())
        self.assertTrue(record["timed_out"])
        self.assertIsNotNone(record["returncode"])

    def test_real_process_aa_writes_a_loadable_pilot_config(self):
        output = self.directory / "aa-report"
        emitted = self.directory / "aa-policy.json"
        config = json.loads(adaptive.AdaptiveConfig.DEFAULT.read_text())
        config.update(case_time_cap_s=120, process_timeout_s=10)
        path = self.directory / "aa-input.json"
        path.write_text(json.dumps(config))
        with patch.object(adaptive.subprocess, "Popen", side_effect=self.fake_popen(subprocess.Popen)), \
                redirect_stdout(io.StringIO()):
            code = adaptive.AdaptiveRunner.main([
                "--exe", sys.executable, "--config", str(path), "--case", "small", "--calibrate",
                "--calibration-source-revision", "cffc13c", "--output-dir", str(output),
                "--write-config", str(emitted), "--cache-dir", str(self.directory / "cache")])
        self.assertEqual(code, 0)
        report = json.loads((output / "report.json").read_text())
        self.assertTrue(report["calibration"])
        self.assertEqual(report["executables"]["candidate"]["sha256"], report["executables"]["baseline"]["sha256"])
        self.assertEqual(report["executables"]["candidate"]["schedule"], report["executables"]["baseline"]["schedule"])
        self.assertEqual(report["results"][0]["reps"], 20)
        self.assertEqual(len(list(output.rglob("process.json"))), 40)
        policy = adaptive.AdaptiveConfig.load(emitted)
        self.assertEqual(policy["provenance"]["status"], "aa_pilot_derived")
        self.assertEqual(policy["provenance"]["completed_case_count"], 1)
        self.assertEqual(policy["stopping"]["error_rate"], config["stopping"]["error_rate"])
        self.assertEqual(policy["stopping"]["relative_band"], config["stopping"]["relative_band"])

    def test_aa_rejects_unequal_schedules_before_any_launch(self):
        with patch.object(adaptive.subprocess, "Popen") as process, \
                redirect_stdout(io.StringIO()), patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as error:
                adaptive.AdaptiveRunner.main(["--exe", sys.executable, "--calibrate",
                                             "--baseline-schedule", "baseline", "--schedule", "default", "--list"])
        self.assertEqual(error.exception.code, 2)
        process.assert_not_called()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fake-worker"]:
        sys.exit(FakeWorker.main())
    unittest.main()
