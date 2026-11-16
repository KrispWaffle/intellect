#!/usr/bin/env python3
"""Verify the second supplied A/A report using only stored data and mutations."""

import builtins
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import copy
import hashlib
import importlib.util
import io
import itertools
import json
from pathlib import Path
import statistics
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/benchmarks"))
from aa_noise_advisory import AaNoiseAdvisory
from adaptive_cuda_bench import AdaptiveConfig

SOURCE = ROOT / "benchmarks/calibration/2026-10-29-aa2-ef53906c-supplied-floors.txt"
GENERATED = SOURCE.with_name("2026-10-29-aa2-ef53906c-noise-floors.json")
SOURCE_SHA256 = "306a43eec67fe75ed203441ef0f090eaba4eb9bbe885f36038aa3a7558a924d6"
SUPPLIED_PATHS = ("baseline", "default", "scalar32-reduction", "staged32-reduction", "tile16")
PATHS = ("baseline", "default", "tile16")
TINY = ("elementwise-256", "matmul-7x13x11")


class SuppliedFloors:
    @staticmethod
    def identity(row):
        return tuple(row[field] for field in ("family", "case", "metric", "measurement"))


    @staticmethod
    def current(identity):
        family, case = identity[:2]
        return family != "cuda" or case.split("/")[1] in PATHS

    @staticmethod
    def supplied_values(text):
        """Read the fixture independently of the production parser and entry builder.

        Values are (ci_frac, supplied median_a or None), indexed by full identity.
        Literal spot checks below also pin representative values and units.
        """
        result = {}
        cuda, short = text.split("CPU-SCHEDULE FLOORS (", 1)
        cpu, residency = short.split("RESIDENCY FLOORS (", 1)
        for line in cuda.splitlines()[1:]:
            if not line.strip():
                continue
            case, gpu, wall, median = line.split()
            measurement = "batched_per_launch" if case.startswith("B:") else "single_call"
            case = case.removeprefix("B:")
            result["cuda", case, "gpu_ms", measurement] = (float(gpu[2:]), float(median[4:]))
            result["cuda", case, "wall_ms", measurement] = (float(wall[2:]), None)
        for family, section in (("cpu_schedule", cpu), ("cuda_residency", residency)):
            for line in section.splitlines()[1:]:
                if not line.strip():
                    continue
                case, values = line.split(": ", 1)
                for cell in values.split("; "):
                    suffix, first, second = cell.split()
                    if family == "cpu_schedule":
                        result[family, case + "/" + suffix, "call_ms", "single_call"] = (
                            float(first), float(second))
                    else:
                        for metric, value in (("gpu_ms", first), ("wall_ms", second)):
                            result[family, case + "/" + suffix, metric, "single_call"] = (float(value[1:]), None)
        return result

class AaNoiseAdvisoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_text = SOURCE.read_text(encoding="utf-8")
        cls.expected = SuppliedFloors.supplied_values(cls.source_text)
        cls.rows = AaNoiseAdvisory.read_rows(SOURCE)
        cls.document = AaNoiseAdvisory.generate(SOURCE)

    def temporary_directory(self):
        directory = tempfile.TemporaryDirectory(prefix="aa-advisory-test-", dir=ROOT)
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def write_source(self, text):
        path = self.temporary_directory() / "supplied.txt"
        path.write_bytes(text.encode("utf-8"))
        return path

    def load_mutation(self, mutate):
        document = copy.deepcopy(self.document)
        mutate(document)
        path = self.temporary_directory() / "advisory.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return AaNoiseAdvisory.load(path)

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["aa_noise_advisory.py", *map(str, args)]), \
                redirect_stdout(output), redirect_stderr(errors):
            try:
                code = AaNoiseAdvisory.main()
            except SystemExit as error:
                code = error.code
        return code, output.getvalue(), errors.getvalue()

    def test_supplied_floors_and_medians_survive_import_generation_and_load(self):
        self.assertEqual(len(self.expected), 1078)
        current = {key: values for key, values in self.expected.items() if SuppliedFloors.current(key)}
        self.assertEqual(len(current), 734)
        for label, rows, expected in (("parsed", self.rows, self.expected),
                                      ("generated", self.document["thresholds"], current),
                                      ("loaded", AaNoiseAdvisory.load(GENERATED)["thresholds"], current)):
            with self.subTest(stage=label):
                self.assertEqual(len(rows), len(expected))
                self.assertEqual(len({SuppliedFloors.identity(row) for row in rows}), len(expected))
                self.assertEqual({SuppliedFloors.identity(row): (row["ci_frac"], row["median_a_ms"]) for row in rows},
                                 expected)
                self.assertEqual({SuppliedFloors.identity(row): row["threshold_fraction"] for row in rows},
                                 {key: values[0] for key, values in expected.items()})

    def test_floors_cover_only_current_benchmark_policies(self):
        spec = importlib.util.spec_from_file_location("cuda_bench_checks", ROOT / "tests/examples/test_cuda_bench.py")
        checks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checks)
        self.assertEqual(AaNoiseAdvisory.PATHS, PATHS)
        self.assertEqual(set(checks.POLICIES) - set(PATHS), {"scalar-reduction"})
        self.assertEqual({row["case"].split("/")[1] for row in self.document["thresholds"] if row["family"] == "cuda"},
                         set(PATHS))

    def test_complete_family_measurement_metric_matrix(self):
        counts = Counter((r["family"], r["measurement"], r["metric"]) for r in self.rows)
        self.assertEqual(counts, {
            ("cuda", "single_call", "gpu_ms"): 420, ("cuda", "single_call", "wall_ms"): 420,
            ("cuda", "batched_per_launch", "gpu_ms"): 10, ("cuda", "batched_per_launch", "wall_ms"): 10,
            ("cpu_schedule", "single_call", "call_ms"): 90,
            ("cuda_residency", "single_call", "gpu_ms"): 64,
            ("cuda_residency", "single_call", "wall_ms"): 64})
        cuda = {key[1].split("/")[0] for key in self.expected if key[0] == "cuda"}
        cpu = {key[1].split("/")[0] for key in self.expected if key[0] == "cpu_schedule"}
        self.assertEqual(len(cuda), 42)
        self.assertEqual(len(cpu), 15)
        expected = {("cuda", f"{case}/{path}/{mode}", metric, "single_call")
                    for case, path, mode, metric in itertools.product(
                        cuda, SUPPLIED_PATHS, ("allocate", "reuse"), ("gpu_ms", "wall_ms"))}
        expected.update(("cuda", f"{case}/{path}/reuse", metric, "batched_per_launch")
                        for case, path, metric in itertools.product(TINY, SUPPLIED_PATHS, ("gpu_ms", "wall_ms")))
        expected.update(("cpu_schedule", f"{case}/{backend}/{schedule}", "call_ms", "single_call")
                        for case, backend, schedule in itertools.product(cpu, ("c", "llvm"),
                                                                         ("block4", "block8", "scalar")))
        policies = ("device-chain/baseline", "elementwise/baseline", "matmul-bias/baseline",
                    "matmul-bias/fused-scalar", "matmul-bias/tile16", "nested-sums/baseline",
                    "row-sum/baseline", "row-sum/staged32")
        expected.update(("cuda_residency", f"{case}/{a}/{b}/{api}", metric, "single_call")
                        for case, a, b, api, metric in itertools.product(
                            policies, (0, 1), (0, 1), ("host", "resident"), ("gpu_ms", "wall_ms")))
        self.assertEqual({SuppliedFloors.identity(row) for row in self.rows}, expected)

    def test_literal_floors_and_ms_units(self):
        fixtures = [
            ("cuda", "elementwise-256/baseline/reuse", "gpu_ms", "single_call", .0396, .00728),
            ("cuda", "elementwise-256/baseline/reuse", "wall_ms", "single_call", .0094, None),
            ("cuda", "elementwise-256/baseline/reuse", "gpu_ms", "batched_per_launch", .0222, .0061),
            ("cuda", "elementwise-256/baseline/reuse", "wall_ms", "batched_per_launch", .0162, None),
            ("cuda", "matmul-7x13x11/default/reuse", "gpu_ms", "single_call", .0349, .00728),
            ("cuda", "matmul-7x13x11/default/reuse", "gpu_ms", "batched_per_launch", .0208, .00617),
            ("cpu_schedule", "sum-17x33-axis1/c/block8", "call_ms", "single_call", .0141, .000236),
            ("cuda_residency", "matmul-bias/fused-scalar/1/0/host", "gpu_ms", "single_call", 1.8405, None),
            ("cuda_residency", "matmul-bias/fused-scalar/1/0/host", "wall_ms", "single_call", .2751, None),
        ]
        for family, case, metric, measurement, floor, median in fixtures:
            with self.subTest(family=family, case=case, metric=metric, measurement=measurement):
                row = AaNoiseAdvisory.lookup(self.document, family, case, metric, measurement)
                self.assertEqual((row["ci_frac"], row["threshold_fraction"], row["median_a_ms"]),
                                 (floor, floor, median))

    def test_tiny_reuse_has_independent_single_and_batched_floors_without_exclusion(self):
        for case, path, metric in itertools.product(TINY, PATHS, ("gpu_ms", "wall_ms")):
            with self.subTest(case=case, path=path, metric=metric):
                key = f"{case}/{path}/reuse"
                single = AaNoiseAdvisory.lookup(self.document, "cuda", key, metric)
                batched = AaNoiseAdvisory.lookup(self.document, "cuda", key, metric, "batched_per_launch")
                self.assertIsNot(single, batched)
                self.assertNotEqual(single["threshold_fraction"], batched["threshold_fraction"])
                for row in (single, batched):
                    self.assertEqual(row["status"], "advisory")
                    self.assertGreater(row["threshold_fraction"], 0)
                    self.assertNotIn("unresolvable", row)
                    self.assertNotIn("excluded", row)

    def test_no_unsupplied_medians_differences_or_raw_observations_are_fabricated(self):
        for row in self.rows:
            with self.subTest(identity=SuppliedFloors.identity(row)):
                has_median = row["family"] == "cpu_schedule" or (
                    row["family"] == "cuda" and row["metric"] == "gpu_ms")
                self.assertEqual(row["median_a_ms"] is not None, has_median)
                for key in ("median_b", "median_b_ms", "pct_diff", "abs_diff", "process_medians"):
                    self.assertNotIn(key, row)

    def test_ci_frac_is_exact_full_width_without_abs_difference_or_clamping(self):
        for floor, (metric, median) in itertools.product(
                (0, .001, .05, .050000001, 1.8405), (("wall_ms", None), ("gpu_ms", .000001), ("gpu_ms", 1000))):
            with self.subTest(floor=floor, metric=metric, median=median):
                row = AaNoiseAdvisory.entry("cuda", "elementwise-256/default/reuse", metric, floor, median_a=median)
                self.assertEqual(row["threshold_fraction"], floor)
                self.assertEqual(row["ci_frac"], floor)
                self.assertEqual(row["above_5_percent_band"], floor > .05)
                self.assertEqual(row["status"], "advisory")
                self.assertIs(row["active"], False)
                self.assertIs(row["gates_pass_fail"], False)

    def test_above_five_percent_rows_are_retained_as_inactive_advisories(self):
        self.assertEqual(self.document["status"], "measured_advisory")
        self.assertIs(self.document["active"], False)
        self.assertIs(self.document["gates_pass_fail"], False)
        self.assertEqual(sum(row["ci_frac"] > .05 for row in self.rows), 137)
        for row in self.rows:
            with self.subTest(identity=SuppliedFloors.identity(row)):
                self.assertEqual(row["status"], "advisory")
                self.assertIs(row["active"], False)
                self.assertIs(row["gates_pass_fail"], False)
                self.assertEqual(row["above_5_percent_band"], row["ci_frac"] > .05)
                self.assertEqual(row["threshold_fraction"], row["ci_frac"])

    def test_noisy_short_run_flags_and_provenance(self):
        short = self.document["provenance"]["short_rerun"]
        self.assertEqual(set(short["families"]), {"cuda_residency", "cpu_schedule"})
        self.assertEqual(short["ab_ba_pairs_per_suite"], 4)
        self.assertEqual(short["cpu_core"], 2)
        self.assertEqual(short["logger_cpu_core"], 2)
        self.assertEqual(short["nonzero_0x4_throttle_mask_samples"], 132)
        self.assertEqual(short["throttle_sample_alignment"], "all aligned to cpu-schedule processes")
        self.assertIs(short["noisy"], True)
        for text in ("core 2", "132", "0x4", "cpu-schedule", "no cause is inferred"):
            self.assertIn(text, short["warning"])
        for row in self.rows:
            noisy = row["family"] in ("cuda_residency", "cpu_schedule")
            with self.subTest(identity=SuppliedFloors.identity(row)):
                self.assertIs(row["noisy"], noisy)
                self.assertEqual(row["noise_warning"], short["warning"] if noisy else None)
                self.assertEqual((row["n_a"], row["n_b"]), (4, 4) if noisy else (8, 8))

    def test_cuda_recovery_and_bootstrap_provenance_are_preserved(self):
        provenance = self.document["provenance"]
        self.assertEqual(provenance["host"], "lyrica")
        self.assertEqual(provenance["revision"], "ef53906c6974c9e743a897910ea49fd79ca39c1e")
        self.assertEqual(provenance["run_directory"], "C:\\junk\\intellect-perf\\2026-10-29-aa2-ef53906c")
        self.assertEqual((provenance["date"], provenance["run_number"]), ("2026-10-29", 2))
        cuda = provenance["cuda"]
        self.assertEqual((cuda["balanced_ab_ba_pairs"], cuda["cpu_core"], cuda["samples"],
                          cuda["warmups"], cuda["batch_launches"]), (8, 2, 15, 3, 100))
        self.assertIs(cuda["each_rep_separate_process"], True)
        self.assertIn("original pairs 1-6 plus two recovery pairs", cuda["included"])
        self.assertIn("B7", cuda["excluded"])
        self.assertIn("A7", cuda["excluded"])
        bootstrap = provenance["bootstrap"]
        self.assertEqual((bootstrap["confidence_level"], bootstrap["resamples"], bootstrap["seed"]),
                         (.95, 10000, 20261029))
        self.assertIs(bootstrap["recomputed_here"], False)
        self.assertIn("full width", bootstrap["definition"])

    def test_headline_difference_counts_are_distinct_from_ci_width_counts(self):
        reported = self.document["provenance"]["reported_cuda_headline"]
        self.assertEqual(reported, {"cases_per_metric": 420, "count_definition": "abs(pct_diff) > 5",
                                    "gpu_median_ci_frac": .016551745763204884,
                                    "gpu_abs_pct_diff_over_5_percent": 16,
                                    "wall_median_ci_frac": .01831879226015405,
                                    "wall_abs_pct_diff_over_5_percent": 3})
        self.assertEqual(self.document["provenance"]["reported_short_headline"], {
            "count_definition": "abs(pct_diff) > 5",
            "residency": {"cases_per_metric": 64, "gpu": 7, "wall": 6},
            "cpu_schedule": {"cases_per_metric": 90, "wall": 3}})
        self.assertIn("ci_frac > 0.05", self.document["summary_count_definition"])
        expected_counts = {"cuda/single_call/gpu_ms": 51, "cuda/single_call/wall_ms": 21,
                           "cuda/batched_per_launch/gpu_ms": 0, "cuda/batched_per_launch/wall_ms": 0,
                           "cpu_schedule/single_call/call_ms": 10,
                           "cuda_residency/single_call/gpu_ms": 30, "cuda_residency/single_call/wall_ms": 25}
        summary = self.document["summary_from_supplied_rows"]
        self.assertEqual(set(summary), set(expected_counts))
        for key, above in expected_counts.items():
            family, measurement, metric = key.split("/")
            values = [v[0] for k, v in self.expected.items() if (k[0], k[3], k[2]) ==
                      (family, measurement, metric)]
            self.assertEqual(summary[key], {"rows": len(values), "median_ci_frac": statistics.median(values),
                                            "over_5_percent": above})
        self.assertAlmostEqual(summary["cuda/single_call/gpu_ms"]["median_ci_frac"], .01655)
        self.assertEqual(summary["cuda/single_call/wall_ms"]["median_ci_frac"], .0183)
        reconciliation = self.document["provenance"]["headline_reconciliation"]
        for fact in ("abs(pct_diff) > 5", "16 GPU and 3 wall", "7 GPU and 6 wall",
                     "CPU-schedule 3 wall", "51 GPU and 21 wall", "30 GPU and 25 wall",
                     "CPU-schedule 10 wall", "1,078 imported floors match"):
            self.assertIn(fact, reconciliation)

    def test_pytorch_remains_a_placeholder_with_no_floors(self):
        self.assertEqual(self.document["family_status"], {
            "cuda": "measured_advisory", "cpu_schedule": "measured_noisy_advisory",
            "cuda_residency": "measured_noisy_advisory", "pytorch": "placeholder_no_aa_data"})
        self.assertEqual(self.document["pytorch"]["status"], "placeholder")
        self.assertIn("ModuleNotFoundError", self.document["pytorch"]["reason"])
        self.assertFalse(any(row["family"] == "pytorch" for row in self.rows))

    def test_lookup_uses_full_identity_and_does_not_infer_fallbacks(self):
        before = copy.deepcopy(self.document)
        for row in self.rows:
            identity = SuppliedFloors.identity(row)
            self.assertEqual(AaNoiseAdvisory.lookup(self.document, *identity),
                             row if SuppliedFloors.current(identity) else None)
        misses = [
            ("pytorch", "elementwise-256/baseline/reuse", "gpu_ms", "single_call"),
            ("cuda", "elementwise-256/baseline/allocate", "gpu_ms", "batched_per_launch"),
            ("cuda", "sum-4096x256-axis1/default/reuse", "gpu_ms", "batched_per_launch"),
            ("cuda", "elementwise-256/baseline/reuse", "gpu_ms", "late"),
            ("cpu_schedule", "sum-17x33-axis1/c/block8", "wall_ms", "single_call"),
            ("cpu_schedule", "sum-17x33-axis1/c/block8", "gpu_ms", "single_call"),
            ("cuda_residency", "row-sum/staged32/0/0/host", "call_ms", "single_call"),
            ("cuda", "missing/default/reuse", "gpu_ms", "single_call"),
        ]
        for key in misses:
            with self.subTest(identity=key):
                self.assertIsNone(AaNoiseAdvisory.lookup(self.document, *key))
        self.assertEqual(self.document, before)

    def test_source_hash_and_generated_output_are_current(self):
        digest = hashlib.sha256(self.source_text.encode("utf-8")).hexdigest()
        self.assertEqual(digest, SOURCE_SHA256)
        self.assertEqual(self.document["provenance"]["supplied_text_sha256_utf8_lf"], SOURCE_SHA256)
        self.assertEqual(self.document["provenance"]["source"], SOURCE.name)
        self.assertEqual(AaNoiseAdvisory.load(GENERATED), self.document)
        self.assertEqual(GENERATED.read_text(encoding="utf-8"), AaNoiseAdvisory.render(self.document))
        code, output, error = self.run_cli("--check")
        self.assertEqual(code, 0, error)
        self.assertIn("734 inactive advisory floors", output)

    def test_crlf_source_uses_the_same_normalized_hash(self):
        path = self.write_source(self.source_text)
        path.write_bytes(self.source_text.replace("\n", "\r\n").encode("utf-8"))
        self.assertEqual(AaNoiseAdvisory.generate(path), self.document)

    def test_generator_rejects_changed_values_under_historical_provenance(self):
        path = self.write_source(self.source_text.replace("g=0.0222", "g=0.0223", 1))
        with self.assertRaisesRegex(ValueError, "changed|provenance"):
            AaNoiseAdvisory.generate(path)

    def test_check_rejects_stale_json_without_rewriting_and_generate_round_trips(self):
        path = self.temporary_directory() / "advisory.json"
        path.write_text("{}\n", encoding="utf-8")
        before = path.read_bytes()
        code, _, error = self.run_cli("--check", "--output", path)
        self.assertEqual(code, 2)
        self.assertIn("stale", error)
        self.assertEqual(path.read_bytes(), before)
        code, _, error = self.run_cli("--output", path)
        self.assertEqual(code, 0, error)
        self.assertEqual(AaNoiseAdvisory.load(path), self.document)
        before = path.read_bytes()
        code, _, error = self.run_cli("--check", "--output", path)
        self.assertEqual(code, 0, error)
        self.assertEqual(path.read_bytes(), before)

    def test_cli_rejects_source_overwrite_and_bad_source_without_touching_output(self):
        source = self.write_source(self.source_text)
        before = source.read_bytes()
        code, _, error = self.run_cli("--source", source, "--output", source)
        self.assertEqual(code, 2)
        self.assertIn("overwrite", error)
        self.assertEqual(source.read_bytes(), before)
        output = source.with_suffix(".json")
        output.write_text("existing output", encoding="utf-8")
        source.write_text(self.source_text.replace("g=0.0222", "g=0.0223", 1), encoding="utf-8")
        code, _, _ = self.run_cli("--source", source, "--output", output)
        self.assertEqual(code, 2)
        self.assertEqual(output.read_text(encoding="utf-8"), "existing output")

    def test_parser_rejects_malformed_missing_duplicate_and_unknown_rows(self):
        lines = self.source_text.splitlines()
        mutations = {
            "before heading": "unexpected\n" + self.source_text,
            "missing heading": "\n".join(lines[1:]),
            "missing batch": self.source_text.replace(lines[1] + "\n", "", 1),
            "duplicate": self.source_text.replace(lines[1], lines[1] + "\n" + lines[1], 1),
            "cuda syntax": self.source_text.replace("g=0.0222", "g:0.0222", 1),
            "unknown path": self.source_text.replace("B:elementwise-256/baseline", "B:elementwise-256/unknown", 1),
            "wrong batch mode": self.source_text.replace("B:elementwise-256/baseline/reuse",
                                                        "B:elementwise-256/baseline/allocate", 1),
            "cpu syntax": self.source_text.replace("c/block4 0.0162 0.07362", "c/block4 0.0162", 1),
            "cpu metric identity": self.source_text.replace("c/block4 0.0162", "unknown/block4 0.0162", 1),
            "residency syntax": self.source_text.replace("0/0/host g0.0274 w0.0279", "0/0/host g0.0274", 1),
            "residency identity": self.source_text.replace("0/0/host g0.0274", "2/0/host g0.0274", 1),
        }
        for label, text in mutations.items():
            with self.subTest(mutation=label), self.assertRaises(ValueError):
                AaNoiseAdvisory.read_rows(self.write_source(text))

    def test_parser_rejects_invalid_numbers_in_every_supplied_column(self):
        columns = ("g=0.0222", "w=0.0162", "med=0.0061", "c/block4 0.0162", "0.07362",
                   "g0.0274", "w0.0279")
        for token, invalid in itertools.product(columns, ("nan", "inf", "-inf", "-1", "invalid")):
            original = token.split()[-1].split("=")[-1].lstrip("gw")
            replacement = token[:len(token) - len(original)] + invalid
            with self.subTest(column=token, value=invalid), self.assertRaises(ValueError):
                AaNoiseAdvisory.read_rows(self.write_source(self.source_text.replace(token, replacement, 1)))
        for original in ("med=0.0061", "0.07362"):
            with self.subTest(zero_median=original), self.assertRaises(ValueError):
                AaNoiseAdvisory.read_rows(self.write_source(self.source_text.replace(
                    original, "med=0" if original.startswith("med=") else "0", 1)))

    def test_load_rejects_active_flags_wrong_schema_and_wrong_kind(self):
        mutations = [(field, value) for field in ("active", "gates_pass_fail") for value in (True, 0, None)]
        mutations += [("schema_version", 2), ("schema_version", True), ("kind", "adaptive_config")]
        for field, value in mutations:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.load_mutation(lambda d: d.update({field: value}))

    def test_load_rejects_mutated_row_contract(self):
        mutations = {
            "active": True, "gates_pass_fail": True, "status": "unresolvable", "n_a": 4, "n_b": 7,
            "noisy": True, "noise_warning": "invented", "above_5_percent_band": True,
            "threshold_fraction": .05, "pct_diff": 99, "family": "pytorch", "metric": "call_ms",
            "measurement": "late", "case": "unknown/baseline/reuse",
        }
        for field, value in mutations.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load_mutation(lambda d: d["thresholds"][0].update({field: value}))
        for label, mutate in (("missing", lambda d: d["thresholds"].pop()),
                              ("duplicate", lambda d: d["thresholds"].append(copy.deepcopy(d["thresholds"][0])))):
            with self.subTest(mutation=label), self.assertRaises(ValueError):
                self.load_mutation(mutate)

    def test_load_rejects_fabricated_or_removed_medians(self):
        for family, metric, median in (("cuda", "wall_ms", .001), ("cuda_residency", "gpu_ms", .001),
                                       ("cuda_residency", "wall_ms", .001), ("cuda", "gpu_ms", None),
                                       ("cpu_schedule", "call_ms", None)):
            def mutate(document):
                row = next(r for r in document["thresholds"] if (r["family"], r["metric"]) == (family, metric))
                row["median_a_ms"] = median
            with self.subTest(family=family, metric=metric, median=median), self.assertRaises(ValueError):
                self.load_mutation(mutate)

    def test_load_rejects_nonfinite_negative_and_boolean_measurements(self):
        for value in (float("nan"), float("inf"), -1, True, False):
            with self.subTest(ci_frac=value), self.assertRaises(ValueError):
                self.load_mutation(lambda d: d["thresholds"][0].update(
                    ci_frac=value, threshold_fraction=value, above_5_percent_band=value > .05))
        for value in (float("nan"), float("inf"), -1, 0, True):
            with self.subTest(median=value), self.assertRaises(ValueError):
                self.load_mutation(lambda d: d["thresholds"][0].update(median_a_ms=value))

    def test_load_rejects_unknown_workload_even_when_its_entire_matrix_is_renamed(self):
        for family, case in (("cuda", "sum-4096x256-axis1"), ("cpu_schedule", "sum-17x33-axis1")):
            def mutate(document):
                for row in document["thresholds"]:
                    if row["family"] == family and row["case"].startswith(case + "/"):
                        row["case"] = "invented-workload" + row["case"][len(case):]
            with self.subTest(family=family), self.assertRaises(ValueError):
                self.load_mutation(mutate)

    def test_load_rejects_changed_floor_and_stale_provenance_or_summary(self):
        mutations = {
            "floor": lambda d: d["thresholds"][0].update(ci_frac=.0223, threshold_fraction=.0223),
            "hash": lambda d: d["provenance"].update(supplied_text_sha256_utf8_lf="0" * 64),
            "revision": lambda d: d["provenance"].update(revision="0" * 40),
            "summary": lambda d: d["summary_from_supplied_rows"]["cuda/single_call/gpu_ms"].update(over_5_percent=16),
            "status": lambda d: d.update(status="active"),
            "pytorch": lambda d: d["pytorch"].update(status="measured"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label), self.assertRaises(ValueError):
                self.load_mutation(mutate)

    def test_load_rejects_malformed_document_shapes_with_value_error(self):
        for document in ([], None, {}, {"schema_version": 1, "kind": "aa_noise_advisory",
                                       "active": False, "gates_pass_fail": False}):
            path = self.temporary_directory() / "bad.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.subTest(document=document), self.assertRaises(ValueError):
                AaNoiseAdvisory.load(path)
        for thresholds in (None, {}, [None], [{}]):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                self.load_mutation(lambda d: d.update(thresholds=thresholds))

    def test_load_rejects_invalid_json_and_missing_required_row_fields(self):
        path = self.temporary_directory() / "invalid.json"
        path.write_text("{", encoding="utf-8")
        with self.assertRaises(ValueError):
            AaNoiseAdvisory.load(path)
        for field in ("case", "measurement", "ci_frac", "median_a_ms", "gates_pass_fail"):
            with self.subTest(missing=field), self.assertRaises(ValueError):
                self.load_mutation(lambda d: d["thresholds"][0].pop(field))

    def test_load_rejects_duplicate_json_keys(self):
        text = GENERATED.read_text(encoding="utf-8")
        for original, replacement in (("\"active\": false", "\"active\": true, \"active\": false"),
                                      ("\"ci_frac\": 0.0222", "\"ci_frac\": 99, \"ci_frac\": 0.0222")):
            self.assertIn(original, text)
            path = self.temporary_directory() / "duplicate.json"
            path.write_text(text.replace(original, replacement, 1), encoding="utf-8")
            with self.subTest(field=original), self.assertRaises(ValueError):
                AaNoiseAdvisory.load(path)

    def test_advisory_is_not_runtime_configuration_and_does_not_change_gates(self):
        before = {smoke: AdaptiveConfig.load(AdaptiveConfig.DEFAULT, smoke=smoke) for smoke in (False, True)}
        for smoke in (False, True):
            with self.subTest(smoke=smoke), self.assertRaises(ValueError):
                AdaptiveConfig.load(GENERATED, smoke=smoke)
        AaNoiseAdvisory.load(GENERATED)
        for smoke, original in before.items():
            self.assertEqual(AdaptiveConfig.load(AdaptiveConfig.DEFAULT, smoke=smoke), original)
            self.assertEqual(original["stopping"]["relative_band"], .05)
            self.assertEqual(original["stopping"]["error_rate"], .05)
            self.assertEqual(original["unresolvable_metrics"], [])

    def test_advisory_and_runtime_modules_do_not_import_each_other(self):
        real_import = builtins.__import__
        checks = [("aa_noise_advisory", {"adaptive_cuda_bench", "benchmark_stopping", "benchmark_calibration",
                                        "torch"})]
        checks += [(name, {"aa_noise_advisory"})
                   for name in ("adaptive_cuda_bench", "benchmark_stopping", "benchmark_calibration")]
        for name, forbidden in checks:
            def guarded_import(module, *args, **kwargs):
                if module.split(".")[0] in forbidden:
                    raise AssertionError(f"{name} must not import {module}")
                return real_import(module, *args, **kwargs)
            spec = importlib.util.spec_from_file_location(name, ROOT / "examples/benchmarks" / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            with self.subTest(module=name), patch("builtins.__import__", side_effect=guarded_import), \
                    patch.dict(sys.modules, {name: module}):
                spec.loader.exec_module(module)


if __name__ == "__main__":
    unittest.main()
