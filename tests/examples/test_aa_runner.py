#!/usr/bin/env python3
"""Synthetic A/A diagnostics, including real subprocess isolation without CUDA."""

import argparse
import copy
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("aa_run", ROOT / "benchmarks/aa/run.py")
aa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aa)


class SyntheticWorker:
    @staticmethod
    def csv(path, rows, fields=None):
        with Path(path).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def write(directory, args):
        sys.path.insert(0, str(ROOT / "tests/examples"))
        from test_adaptive_bench import FakeWorker
        FakeWorker.write(directory, "elementwise-256", "default", ("reuse",), args.samples,
                         args.warmups, args.seed, args.device)
        raw = aa.AaArtifacts.read_csv(directory / "samples.csv")
        summary = aa.AaArtifacts.read_csv(directory / "summary.csv")
        for index, row in enumerate(raw):
            row.update(gpu_ms=(.0075, .029, .015)[index % 3], wall_ms=.1)
        summary[0].update(gpu_ms=statistics.median(float(row["gpu_ms"]) for row in raw), wall_ms=.1)
        for name, rows in (("samples.csv", raw), ("summary.csv", summary),
                           ("late-samples.csv", raw), ("late-summary.csv", summary)):
            SyntheticWorker.csv(directory / name, rows)
        batch = [{"case": "elementwise-256", "path": "default", "mode": "reuse", "position": "after_late",
                  "sample": index, "launch_repetitions": args.batch_launches, "gpu_total_ms": .003 * args.batch_launches,
                  "wall_total_ms": .005 * args.batch_launches, "gpu_per_launch_ms": .003,
                  "wall_per_launch_ms": .005, "correctness": "passed"} for index in range(args.samples)]
        SyntheticWorker.csv(directory / "batch-samples.csv", batch)
        core = 2 if args.cpu_core is None else args.cpu_core
        stamp = lambda ns: {"utc": "2026-10-29T18:21:00Z", "monotonic_ns": ns, "core": core}
        events = [{**stamp(index + 1), "case": "elementwise-256", "position": position, "event": phase}
                  for index, (position, phase) in enumerate((position, phase)
                      for position in ("normal", "late", "after_late") for phase in ("start", "end"))]
        (directory / "aa-events.jsonl").write_text("\n".join(json.dumps(row) for row in events) + "\n", encoding="utf-8")
        spans = [{"case": "elementwise-256", "path": "default", "mode": "reuse", "position": position,
                  "start": stamp(2 * index + 1), "end": stamp(2 * index + 2), "scope": "synthetic measurement span"}
                 for index, position in enumerate(("normal", "late", "after_late"))]
        (directory / "aa-case-spans.jsonl").write_text("\n".join(json.dumps(row) for row in spans) + "\n", encoding="utf-8")
        runtime = {"schema_version": 1, "status": "completed", "requested_core": args.cpu_core,
                   "available_cores": list(range(8)), "affinity_applied": args.cpu_core is not None,
                   "start": stamp(0), "end": stamp(7),
                   "cpu_load": {"interval_s": 1, "background_busy_cores": .5,
                                "background_utilization_fraction": .0625, "logical_processors": 8, "process_cpu_s": .1}}
        (directory / "aa-runtime.json").write_text(json.dumps(runtime), encoding="utf-8")

    @staticmethod
    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--require", action="store_true")
        parser.add_argument("--aa-diagnostics", action="store_true")
        for name in ("output-dir", "suite", "schedule", "mode", "cache-dir", "case"):
            parser.add_argument("--" + name)
        for name in ("samples", "warmups", "device", "seed", "batch-launches", "cpu-core"):
            parser.add_argument("--" + name, type=int)
        args = parser.parse_args(sys.argv[2:])
        if os.environ.get("AA_TEST_TIMEOUT"):
            time.sleep(10)
        if os.environ.get("AA_TEST_FAIL"):
            return 3
        directory = Path(args.output_dir)
        cache = Path(os.environ["CUDA_CACHE_PATH"])
        record = {"pid": os.getpid(), "cache": str(cache), "cache_previously_warmed": (cache / "warm").exists()}
        (cache / "warm").write_text("synthetic cache marker", encoding="utf-8")
        (directory.parent / "fake-process.json").write_text(json.dumps(record), encoding="utf-8")
        SyntheticWorker.write(directory, args)
        return 0


class MemoryWorker:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def catalog(self):
        return ["elementwise-256", "matmul-7x13x11", "large"]

    def run(self, label, rep, directory, cases, *, prewarm=False):
        self.calls.append((label, rep, prewarm, cases))
        if self.fail:
            raise RuntimeError("synthetic worker failure")
        return {"label": label, "rep": rep, "phase": "prewarm" if prewarm else "measurement", "status": "completed"}


class ComparisonWorker(MemoryWorker):
    def __init__(self, args):
        super().__init__()
        self.args = args

    def catalog(self):
        return list(aa.AaArtifacts.TINY)

    def run(self, label, rep, directory, cases, *, prewarm=False):
        record = super().run(label, rep, directory, cases, prewarm=prewarm)
        gpu = 50 if prewarm else (.01, .02, 1)[rep - 1] * (4 if label == "b" else 1)
        raw = [{"case": case, "path": "default", "mode": "reuse", "gpu_ms": gpu, "wall_ms": 10}
               for case in cases for _ in range(self.args.samples)]
        late = [{**row, "gpu_ms": 5, "wall_ms": 20} for row in raw]
        record["single_call"] = (aa.AaArtifacts.summary(raw, "normal", self.args) +
                                 aa.AaArtifacts.summary(late, "late", self.args))
        record["batched_launch"] = [{"case": case, "path": "default", "mode": "reuse", "position": "after_late",
                                      "sample": index, "launch_repetitions": self.args.batch_launches,
                                      "gpu_per_launch_ms": value,
                                      "wall_per_launch_ms": .005 * (2 if label == "b" else 1)}
                                     for case in cases for index, value in enumerate((.002, .003, .008))]
        return record


class AaRunnerTests(unittest.TestCase):
    @staticmethod
    def args(directory, *extra):
        return aa.AaRunner.arguments(["--exe", sys.executable, "--output-dir", str(Path(directory) / "output"),
                                      "--cache-dir", str(Path(directory) / "cache"), "--reps", "3", "--timeout-s", "10",
                                      "--samples", "3", "--warmups", "1", "--schedules", "default",
                                      "--case", "elementwise-256", "--mode", "reuse", *extra])

    def test_required_rep_and_time_caps_and_default_affinity_off(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory)
            self.assertIsNone(args.cpu_core)
            self.assertEqual((args.fast_max_us, args.slow_min_us), (8, 27))
            self.assertEqual(args.batch_launches, 100)
            self.assertEqual(args.advisory_floors, aa.AaComparisons.source().OUTPUT)
            self.assertFalse(hasattr(args, "baseline_exe"))

    def test_schedules_are_the_benchmark_policies(self):
        with tempfile.TemporaryDirectory() as directory:
            required = ["--exe", sys.executable, "--output-dir", str(Path(directory) / "output"),
                        "--reps", "1", "--timeout-s", "10"]
            self.assertEqual(aa.AaRunner.arguments(required).schedules,
                             ["baseline", "default", "tile16", "scalar-reduction"])
            for removed in ("scalar32-reduction", "staged32-reduction"):
                with self.subTest(removed=removed), self.assertRaises(SystemExit), \
                        patch("sys.stderr", new=io.StringIO()):
                    aa.AaRunner.arguments([*required, "--schedules", removed])

    def test_prewarms_both_labels_then_strictly_alternates_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory)
            worker = MemoryWorker()
            self.assertEqual(aa.AaRunner.collect(args, worker), 0)
            self.assertEqual([call[:3] for call in worker.calls],
                             [("a", 0, True), ("b", 0, True), ("a", 1, False), ("b", 1, False),
                              ("b", 2, False), ("a", 2, False), ("a", 3, False), ("b", 3, False)])
            self.assertTrue(all(call[3] == worker.catalog() for call in worker.calls))
            report = json.loads((args.output_dir / "report.json").read_text())
            self.assertFalse(report["gates_pass_fail"])
            self.assertEqual(len(report["prewarm"]), 2)
            self.assertEqual(len(report["repetitions"]), 6)

    def test_operational_failure_is_not_hidden_by_advisory_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory)
            self.assertEqual(aa.AaRunner.collect(args, MemoryWorker(fail=True)), 1)
            report = json.loads((args.output_dir / "report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("synthetic worker failure", report["error"])

    def test_counts_states_alongside_original_tiny_medians(self):
        rows = [{"case": "elementwise-256", "path": "default", "mode": "reuse", "gpu_ms": value,
                 "wall_ms": .1} for value in (.007, .008, .012, .027, .032)]
        with tempfile.TemporaryDirectory() as directory:
            result = aa.AaArtifacts.summary(rows, "late", self.args(directory))[0]
        self.assertEqual(result["summary_kind"], "state_counts")
        self.assertEqual(result["states"]["counts"], {"fast": 2, "intermediate": 1, "slow": 2})
        self.assertEqual(result["medians_ms"], {"gpu_ms": .012, "wall_ms": .1})
        self.assertAlmostEqual(result["states"]["state_medians_ms"]["fast"]["gpu_ms"], .0075)
        self.assertEqual(result["position"], "late")

    def test_single_call_and_batch_floors_are_independent_and_never_gate_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, "--cpu-core", "2", "--samples", "15", "--warmups", "3")
            worker = ComparisonWorker(args)
            self.assertEqual(aa.AaRunner.collect(args, worker), 0)
            report = json.loads((args.output_dir / "report.json").read_text())
            markdown = (args.output_dir / "report.md").read_text()
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["status"], "completed")
        self.assertFalse(report["active"])
        self.assertFalse(report["gates_pass_fail"])
        self.assertEqual(len(worker.calls), 8)
        self.assertEqual(len(report["process_medians"]), 36)
        self.assertEqual(len(report["advisory_comparisons"]), 12)
        expected = {"elementwise-256": (.0174, .0062, .0273, .0193),
                    "matmul-7x13x11": (.0349, .0070, .0208, .0343)}
        for case, floors in expected.items():
            comparisons = {(row["measurement"], row["position"], row["metric"]): row
                           for row in report["advisory_comparisons"] if row["case"] == case}
            single = comparisons["single_call", "normal", "gpu_ms"]
            batch = comparisons["batched_per_launch", "after_late", "gpu_ms"]
            wall_single = comparisons["single_call", "normal", "wall_ms"]
            wall_batch = comparisons["batched_per_launch", "after_late", "wall_ms"]
            self.assertEqual((single["median_a"], single["median_b"]), (.02, .08))
            self.assertEqual((single["n_a"], single["n_b"]), (3, 3))
            self.assertEqual(single["relative_change"], 3)
            self.assertTrue(single["exceeds_floor"])
            self.assertEqual((batch["median_a"], batch["median_b"]), (.003, .003))
            self.assertEqual(batch["relative_change"], 0)
            self.assertFalse(batch["exceeds_floor"])
            self.assertFalse(wall_single["exceeds_floor"])
            self.assertTrue(wall_batch["exceeds_floor"])
            self.assertEqual(tuple(row["floor"] for row in (single, wall_single, batch, wall_batch)), floors)
            for row in (single, wall_single, batch, wall_batch):
                self.assertEqual(row["floor"], row["threshold"]["ci_frac"])
                self.assertEqual(row["applicability"]["status"], "settings_match_only")
                self.assertFalse(row["active"])
                self.assertFalse(row["gates_pass_fail"])
            for metric in ("gpu_ms", "wall_ms"):
                late = comparisons["single_call", "late", metric]
                self.assertIsNone(late["floor"])
                self.assertIsNone(late["exceeds_floor"])
                self.assertEqual(late["floor_status"], "diagnostic_only")
                self.assertEqual(late["applicability"]["status"], "uncalibrated")
        self.assertIn("## Normal single-call", markdown)
        self.assertIn("## Batched per-launch", markdown)
        self.assertIn("## Late single-call diagnostics only (uncalibrated)", markdown)
        self.assertIn("| 2 | b | elementwise-256/default/reuse | normal | 1 | 0.08 | 10 |", markdown)
        self.assertIn("| 2 | b | elementwise-256/default/reuse | after_late | 100 | 0.003 | 0.01 |", markdown)
        self.assertIn("| elementwise-256/default/reuse | gpu_ms | 3/3 | 0.02 | 0.08 | +300.000000% | 1.740000% (advisory) | true |", markdown)
        self.assertIn("| elementwise-256/default/reuse | gpu_ms | 3/3 | 0.003 | 0.003 | +0.000000% | 2.730000% (advisory) | false |", markdown)
        self.assertIn("| 2 | b | elementwise-256 | default | normal | 0 | 0 | 15 |", markdown)
        self.assertIn("no pass/fail or exit effect", markdown)

    def comparison_report(self, directory, *extra):
        args = self.args(directory, *extra)
        worker = ComparisonWorker(args)
        return {"warning": "Synthetic advisory data", "status": "completed", "configuration": vars(args),
                "advisory_floors": aa.AaComparisons.load(args.advisory_floors),
                "repetitions": [worker.run(label, rep, None, worker.catalog())
                                for rep in range(1, 4) for label in aa.AaRunner.pair_order(rep)]}

    def test_settings_differences_and_provenance_remain_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.comparison_report(directory, "--batch-launches", "17")
            aa.AaComparisons.refresh(report)
        self.assertEqual(report["advisory_floors"]["document"], aa.AaComparisons.source().load())
        self.assertEqual(report["advisory_floors"]["calibration_settings"],
                         {"cpu_core": 2, "samples": 15, "warmups": 3, "batch_launches": 100})
        for row in report["advisory_comparisons"]:
            if row["position"] == "late":
                continue
            self.assertIsNotNone(row["floor"])
            self.assertEqual(row["applicability"]["status"], "settings_differ")
            differences = row["applicability"]["differences"]
            self.assertEqual(differences["cpu_core"], {"calibration": 2, "collected": None})
            self.assertEqual(differences["samples"], {"calibration": 15, "collected": 3})
            self.assertEqual(differences["warmups"], {"calibration": 3, "collected": 1})
            if row["measurement"] == "batched_per_launch":
                self.assertEqual(differences["batch_launches"], {"calibration": 100, "collected": 17})
            else:
                self.assertNotIn("batch_launches", differences)

    def test_missing_floor_does_not_fall_back_to_other_metric_or_measurement(self):
        source = aa.AaComparisons.source()
        lookup = source.lookup
        def missing(document, family, case, metric, measurement="single_call"):
            if metric == "gpu_ms" and measurement == "single_call":
                return None
            return lookup(document, family, case, metric, measurement)
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "lookup", side_effect=missing):
            report = self.comparison_report(directory)
            aa.AaComparisons.refresh(report)
        for row in report["advisory_comparisons"]:
            if row["position"] == "normal" and row["metric"] == "gpu_ms":
                self.assertIsNone(row["floor"])
                self.assertIsNone(row["exceeds_floor"])
                self.assertEqual(row["floor_status"], "missing")
                self.assertEqual(aa.AaRunner.floor_text(row), "missing")
                self.assertEqual(row["relative_change"], 3)
            elif row["position"] != "late":
                self.assertIsNotNone(row["floor"])

    def test_partial_collection_and_zero_baseline_are_descriptive_only(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.comparison_report(directory)
        report["repetitions"] = report["repetitions"][:1]
        aa.AaComparisons.refresh(report)
        self.assertTrue(all(row["median_b"] is None and row["relative_change"] is None and
                            row["exceeds_floor"] is None for row in report["advisory_comparisons"]))
        second = copy.deepcopy(report["repetitions"][0])
        second["label"] = "b"
        report["repetitions"].append(second)
        for row in report["repetitions"][0]["single_call"]:
            row["medians_ms"]["gpu_ms"] = 0
        aa.AaComparisons.refresh(report)
        for row in report["advisory_comparisons"]:
            if row["measurement"] == "single_call" and row["metric"] == "gpu_ms":
                self.assertEqual(row["median_a"], 0)
                self.assertIsNone(row["relative_change"])
                self.assertIsNone(row["exceeds_floor"])

    def test_custom_advisory_path_and_invalid_metadata(self):
        original = aa.AaComparisons.source().load()
        for mutation in (None, "schema_version", "active", "gates_pass_fail", "floor", "settings"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                document = copy.deepcopy(original)
                if mutation == "schema_version":
                    document["schema_version"] = 100
                elif mutation in ("active", "gates_pass_fail"):
                    document[mutation] = True
                elif mutation == "floor":
                    document["thresholds"][0]["threshold_fraction"] = -1
                elif mutation == "settings":
                    document["provenance"]["cuda"]["samples"] = "15"
                path = Path(directory) / "custom-floors.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                args = self.args(directory, "--advisory-floors", str(path))
                worker = MemoryWorker()
                self.assertEqual(args.advisory_floors, path)
                self.assertEqual(aa.AaRunner.collect(args, worker), 0 if mutation is None else 1)
                report = json.loads((args.output_dir / "report.json").read_text())
                if mutation is None:
                    self.assertEqual(report["advisory_floors"]["document"], original)
                    self.assertEqual(report["advisory_floors"]["path"], str(path.resolve()))
                    self.assertEqual(report["advisory_floors"]["sha256"], aa.AaArtifacts.digest(path))
                else:
                    self.assertEqual(report["status"], "failed")
                    self.assertEqual(worker.calls, [])

    def test_single_call_allocations_retain_original_metric(self):
        row = {"case": "elementwise-256", "path": "default", "mode": "allocate", "gpu_ms": .007, "wall_ms": .1}
        with tempfile.TemporaryDirectory() as directory:
            result = aa.AaArtifacts.summary([row], "normal", self.args(directory))[0]
        self.assertEqual(result["summary_kind"], "median")
        self.assertEqual(result["medians_ms"], {"gpu_ms": .007, "wall_ms": .1})

    def test_environment_scope_and_secret_redaction(self):
        environment = {"CUDA_CACHE_PATH": "cache-a", "CUDA_API_KEY": "sensitive", "PATH": "programs",
                       "GITHUB_TOKEN": "secret", "UNRELATED": "value", "OMP_NUM_THREADS": "1"}
        logged = aa.AaWorker.environment_log(environment)
        self.assertEqual(logged["CUDA_CACHE_PATH"], "cache-a")
        self.assertEqual(logged["CUDA_API_KEY"], "<redacted>")
        self.assertNotIn("GITHUB_TOKEN", logged)
        fingerprint = aa.AaWorker.environment_fingerprint(environment)
        self.assertEqual(fingerprint, aa.AaWorker.environment_fingerprint({**environment, "GITHUB_TOKEN": "other-secret"}))
        self.assertNotEqual(fingerprint, aa.AaWorker.environment_fingerprint({**environment, "UNRELATED": "changed"}))

    def test_report_includes_cores_observed_only_in_case_spans(self):
        report = {"warning": "Synthetic advisory data", "status": "completed", "repetitions": [{
            "rep": 1, "label": "a", "case_events": [],
            "runtime": {"requested_core": None, "cpu_load": {"background_busy_cores": .5},
                        "start": {"core": 2, "utc": "2026-10-29T18:21:00Z"},
                        "end": {"core": 2, "utc": "2026-10-29T18:22:00Z"}},
            "case_spans": [{"start": {"core": 3}, "end": {"core": 4}}],
        }]}
        with tempfile.TemporaryDirectory() as directory:
            aa.AaRunner.write_report(Path(directory), report)
            self.assertIn("| 1 | a | None | 2, 3, 4 | 0.5 |", (Path(directory) / "report.md").read_text())

    def test_binary_change_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory)
            args.exe = Path(directory) / "binary"
            args.exe.write_bytes(b"original")
            worker = aa.AaWorker(args)
            args.exe.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "executable changed"):
                worker.verify_binary()

    def test_real_processes_share_one_binary_and_use_prewarmed_distinct_caches(self):
        original = aa.AaWorker.command
        def command(worker, path, samples):
            return [sys.executable, str(Path(__file__).resolve()), "--fake-worker", *original(worker, path, samples)[1:]]
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, "--cpu-core", "3")
            with patch.object(aa.AaWorker, "catalog", return_value=["elementwise-256"]), \
                    patch.object(aa.AaWorker, "command", command):
                self.assertEqual(aa.AaRunner.collect(args), 0)
            report = json.loads((args.output_dir / "report.json").read_text())
            records = report["prewarm"] + report["repetitions"]
            self.assertEqual({row["executable"] for row in records}, {str(Path(sys.executable).resolve())})
            self.assertEqual(len({row["executable_sha256"] for row in records}), 1)
            self.assertEqual(len({row["pid"] for row in records}), 8)
            caches = {label: {row["environment"]["CUDA_CACHE_PATH"] for row in records if row["label"] == label}
                      for label in ("a", "b")}
            self.assertEqual([len(paths) for paths in caches.values()], [1, 1])
            self.assertFalse(caches["a"] & caches["b"])
            for row in report["repetitions"]:
                self.assertEqual(row["runtime"]["requested_core"], 3)
                self.assertEqual(row["runtime"]["cpu_load"]["background_busy_cores"], .5)
                self.assertTrue(all(event["core"] == 3 for event in row["case_events"]))
                self.assertEqual(len(row["case_spans"]), 3)
                self.assertEqual([entry["position"] for entry in row["single_call"]], ["normal", "late"])
                self.assertTrue(all(entry["states"]["counts"] == {"fast": 1, "intermediate": 1, "slow": 1}
                                    for entry in row["single_call"]))
                self.assertEqual({entry["position"] for entry in row["batched_launch"]}, {"after_late"})
                artifact = args.output_dir / f"rep-{row['rep']:03d}" / row["label"] / "fake-process.json"
                self.assertTrue(json.loads(artifact.read_text())["cache_previously_warmed"])

    def test_timeout_kills_worker_and_preserves_failure_log(self):
        original = aa.AaWorker.command
        def command(worker, path, samples):
            return [sys.executable, str(Path(__file__).resolve()), "--fake-worker", *original(worker, path, samples)[1:]]
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, "--timeout-s", "0.1")
            with patch.object(aa.AaWorker, "catalog", return_value=["elementwise-256"]), \
                    patch.object(aa.AaWorker, "command", command), patch.dict(os.environ, AA_TEST_TIMEOUT="1"):
                self.assertEqual(aa.AaRunner.collect(args), 1)
            record = json.loads((args.output_dir / "prewarm/a/process.json").read_text())
            self.assertTrue(record["timed_out"])
            self.assertIsNotNone(record["returncode"])
            self.assertEqual(record["status"], "failed")

    def test_diagnostic_artifact_failures_are_rejected(self):
        mutations = ("missing_late", "missing_batch", "incorrect_batch", "bad_core", "missing_timestamp", "wrong_order",
                     "missing_span")
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                args = self.args(directory, "--cpu-core", "3")
                target = Path(directory) / "results"
                SyntheticWorker.write(target, args)
                if mutation == "missing_late":
                    rows = aa.AaArtifacts.read_csv(target / "late-samples.csv")
                    SyntheticWorker.csv(target / "late-samples.csv", rows[:-1], list(rows[0]))
                elif mutation in ("missing_batch", "incorrect_batch"):
                    rows = aa.AaArtifacts.read_csv(target / "batch-samples.csv")
                    if mutation == "missing_batch":
                        rows.pop()
                    else:
                        rows[0]["correctness"] = "failed"
                    SyntheticWorker.csv(target / "batch-samples.csv", rows)
                elif mutation == "missing_span":
                    path = target / "aa-case-spans.jsonl"
                    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
                else:
                    path = target / "aa-events.jsonl"
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    if mutation == "bad_core":
                        rows[0]["core"] = 2
                    elif mutation == "missing_timestamp":
                        rows.pop()
                    else:
                        rows[0], rows[2] = rows[2], rows[0]
                    path.write_text("\n".join(json.dumps(row) for row in rows))
                with self.assertRaises((ValueError, AssertionError)):
                    aa.AaArtifacts.validate(target, ["elementwise-256"], args, args.samples)

    def test_catalog_smoke_preserves_all_cases_without_explicit_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, "--smoke")
            args.case = None
            names = [f"workload-{i}" for i in range(42)]
            completed = type("Completed", (), {"stdout": json.dumps([{"name": name} for name in names])})()
            with patch.object(aa.subprocess, "run", return_value=completed) as run:
                self.assertEqual(aa.AaWorker(args).catalog(), names)
                self.assertIn("smoke", run.call_args.args[0])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-worker":
        raise SystemExit(SyntheticWorker.main())
    unittest.main()
