#!/usr/bin/env python3
"""Verify the imported CUDA A/A evidence without collecting timings."""

import copy
import csv
import itertools
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/benchmarks"))
from adaptive_cuda_bench import AdaptiveConfig
from cuda_noise_advisory import CudaNoiseAdvisory


class CudaNoiseAdvisoryTests(unittest.TestCase):
    SOURCE = ROOT / "benchmarks/calibration/2026-10-29-aa-cffc13cc54-cuda-provisional-noise-floor.csv"
    GENERATED = SOURCE.with_suffix(".json")

    @classmethod
    def setUpClass(cls):
        with cls.SOURCE.open(encoding="utf-8", newline="") as source:
            cls.raw_rows = list(csv.DictReader(source))
        cls.rows = CudaNoiseAdvisory.read_rows(cls.SOURCE)
        cls.document = CudaNoiseAdvisory.generate(cls.SOURCE)

    @staticmethod
    def write_rows(directory, rows):
        path = Path(directory) / "input.csv"
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=[
                "case", "metric", "median_a", "median_b", "pct_diff", "spread", "ci_frac", "n_a", "n_b"])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_complete_workload_path_mode_metric_matrix(self):
        identities = [(row["case"], row["metric"]) for row in self.rows]
        self.assertEqual(len(identities), 840)
        self.assertEqual(len(set(identities)), 840)
        workloads = {row["case"].split("/")[0] for row in self.rows}
        self.assertEqual(len(workloads), 42)
        expected = {(f"{workload}/{path}/{mode}", metric)
                    for workload, path, mode, metric in itertools.product(
                        workloads, ("baseline", "default", "scalar32-reduction", "staged32-reduction", "tile16"),
                        ("allocate", "reuse"), ("gpu_ms", "wall_ms"))}
        self.assertEqual(set(identities), expected)
        self.assertTrue(all((row["n_a"], row["n_b"]) == (8, 7) for row in self.rows))

    def test_import_matches_scout_headline_statistics(self):
        expected = {"gpu_ms": (122, [188, 110, 122], 46, 2.48),
                    "wall_ms": (68, [159, 193, 68], 16, 2.57)}
        for metric, (flagged, bins, differences, median_percent) in expected.items():
            with self.subTest(metric=metric):
                rows = [row for row in self.rows if row["metric"] == metric]
                widths = [row["ci_frac"] for row in rows]
                self.assertEqual(len(rows), 420)
                self.assertEqual(sum(row["ci_frac"] > .05 or abs(row["pct_diff"]) > 5 for row in rows), flagged)
                self.assertEqual([sum(width < .02 for width in widths),
                                  sum(.02 <= width <= .05 for width in widths),
                                  sum(width > .05 for width in widths)], bins)
                self.assertEqual(sum(abs(row["pct_diff"]) > 5 for row in rows), differences)
                self.assertAlmostEqual(statistics.median(widths) * 100, median_percent, places=2)

    def test_all_thresholds_are_explicitly_inactive_and_provisional(self):
        self.assertEqual(self.document["status"], "provisional_possibly_too_loose")
        self.assertIs(self.document["active"], False)
        self.assertIs(self.document["gates_pass_fail"], False)
        entries = self.document["thresholds"]
        self.assertEqual(len(entries), 840)
        self.assertEqual({(row["case"], row["metric"]) for row in self.rows},
                         {(row["case"], row["metric"]) for row in entries})
        for entry in entries:
            with self.subTest(case=entry["case"], metric=entry["metric"]):
                self.assertIs(entry["active"], False)
                self.assertIs(entry["provisional"], True)
                self.assertIs(entry["possibly_too_loose"], True)

    def test_biased_reuse_cases_have_no_threshold_for_either_metric(self):
        biased = [entry for entry in self.document["thresholds"]
                  if entry["case"].split("/")[0] in ("elementwise-256", "matmul-7x13x11")
                  and entry["case"].endswith("/reuse")]
        self.assertEqual(len(biased), 20)
        for entry in biased:
            self.assertEqual(entry["status"], "unresolvable")
            self.assertIsNone(entry["threshold_fraction"])
            self.assertTrue(entry["reason"])

    def test_over_band_floor_is_unresolvable_without_a_threshold(self):
        indexed = {(row["case"], row["metric"]): row for row in self.document["thresholds"]}
        for row in self.rows:
            if max(row["ci_frac"], abs(row["pct_diff"]) / 100) > .05:
                entry = indexed[row["case"], row["metric"]]
                self.assertEqual(entry["status"], "unresolvable")
                self.assertIsNone(entry["threshold_fraction"])
                self.assertTrue(entry["reason"])

    def test_eligible_threshold_uses_full_width_and_absolute_difference(self):
        source = {(row["case"], row["metric"]): row for row in self.rows}
        difference_dominated = 0
        for entry in self.document["thresholds"]:
            if entry["status"] != "advisory":
                continue
            row = source[entry["case"], entry["metric"]]
            expected = max(row["ci_frac"], abs(row["pct_diff"]) / 100)
            self.assertEqual(entry["threshold_fraction"], expected)
            self.assertLessEqual(entry["threshold_fraction"], .05)
            difference_dominated += abs(row["pct_diff"]) / 100 > row["ci_frac"]
        self.assertGreater(difference_dominated, 0)

    def test_floor_at_band_is_advisory_and_above_band_is_unresolvable(self):
        for floor, expected in ((.05, "advisory"), (.05000001, "unresolvable")):
            row = {**self.rows[0], "pct_diff": 0, "ci_frac": floor}
            with self.subTest(floor=floor):
                entry = CudaNoiseAdvisory.entry(row)
                self.assertEqual(entry["status"], expected)
                self.assertEqual(entry["threshold_fraction"], floor if expected == "advisory" else None)

    def test_generator_rejects_changed_data_under_historical_provenance(self):
        rows = copy.deepcopy(self.raw_rows)
        rows[0]["ci_frac"] = "0.01"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "differs from the supplied historical data"):
                CudaNoiseAdvisory.generate(self.write_rows(directory, rows))

    def test_provenance_and_other_families_remain_explicit(self):
        provenance = self.document["provenance"]
        self.assertEqual(provenance["source_file"], self.SOURCE.name)
        self.assertEqual(provenance["source_path"], "C:\\junk\\intellect-perf\\" + self.SOURCE.name)
        self.assertEqual(provenance["source_script"], "2026-10-29-aa-cffc13cc54-provisional-analysis-v1.py")
        self.assertEqual(provenance["source_revision_a"], "cffc13c")
        self.assertEqual(provenance["source_revision_b"], "cffc13c")
        self.assertEqual(provenance["repetitions_a"], [f"A{i}" for i in range(1, 9)])
        self.assertEqual(provenance["repetitions_b"], [f"B{i}" for i in range(1, 8)])
        self.assertTrue(provenance["each_rep_separate_process"])
        self.assertEqual(provenance["samples_per_case_per_process"], 15)
        self.assertEqual(provenance["window_start"], "2026-10-29T11:21:00-07:00")
        self.assertEqual(provenance["window_end"], "2026-10-29T11:33:00-07:00")
        self.assertEqual(provenance["timezone"], "America/Los_Angeles")
        self.assertEqual(provenance["background_load_cores"]["min"], .3)
        self.assertEqual(provenance["background_load_cores"]["max"], .7)
        self.assertFalse(provenance["bootstrap"]["bootstrap_recomputed_here"])
        self.assertEqual(self.document["other_family_defaults"], {
            family: "placeholder_pending_perf_scout_rerun"
            for family in ("cuda_residency", "cpu_schedule", "pytorch")})

    def test_import_rejects_missing_duplicate_and_unknown_identity(self):
        mutations = {"missing": self.raw_rows[:-1], "duplicate": self.raw_rows[:-1] + [self.raw_rows[0]]}
        for field, value in (("metric", "cpu_ms"), ("case", "unknown/default/reuse"),
                             ("case", "elementwise-256/unknown/reuse")):
            rows = copy.deepcopy(self.raw_rows)
            rows[0][field] = value
            mutations[value] = rows
        for label, rows in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    CudaNoiseAdvisory.read_rows(self.write_rows(directory, rows))

    def test_import_rejects_invalid_numeric_data(self):
        invalid = [(field, value) for field in ("median_a", "median_b", "pct_diff", "spread", "ci_frac")
                   for value in ("nan", "inf", "-inf", "invalid")]
        invalid += [(field, "-1") for field in ("median_a", "median_b", "spread", "ci_frac")]
        invalid += [(field, "0") for field in ("median_a", "median_b")]
        invalid += [(field, value) for field in ("n_a", "n_b") for value in ("0", "8.5", "invalid", "9")]
        invalid += [("pct_diff", "999")]
        for field, value in invalid:
            rows = copy.deepcopy(self.raw_rows)
            rows[0][field] = value
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    CudaNoiseAdvisory.read_rows(self.write_rows(directory, rows))

    def test_committed_advisory_is_reproducible(self):
        self.assertEqual(self.GENERATED.read_text(encoding="utf-8"), CudaNoiseAdvisory.render(self.document))
        result = subprocess.run([sys.executable, str(ROOT / "examples/benchmarks/cuda_noise_advisory.py"), "--check"],
                                capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_check_mode_rejects_stale_output_without_rewriting(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "stale.json"
            target.write_text("{}\n", encoding="utf-8")
            result = subprocess.run([sys.executable, str(ROOT / "examples/benchmarks/cuda_noise_advisory.py"),
                                     "--output", str(target), "--check"],
                                    capture_output=True, text=True, timeout=30, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(target.read_text(encoding="utf-8"), "{}\n")

    def test_advisory_cannot_be_loaded_as_active_runtime_configuration(self):
        with self.assertRaises(ValueError):
            AdaptiveConfig.load(self.GENERATED)
        # The A/A import must not widen the band, reduce the error control, or
        # turn advisory exclusions into active pass/fail eligibility policies.
        normal = AdaptiveConfig.load(AdaptiveConfig.DEFAULT)
        smoke = AdaptiveConfig.load(AdaptiveConfig.DEFAULT, smoke=True)
        self.assertEqual(normal["stopping"], {"checkpoints": [10, 20], "min_reps": 10,
                                           "max_reps": 20, "error_rate": .05, "relative_band": .05})
        self.assertEqual(smoke["stopping"], {"checkpoints": [10], "min_reps": 10,
                                          "max_reps": 10, "error_rate": .05, "relative_band": .05})
        for config, case_cap, suite_cap in ((normal, 40.08, 1545.4), (smoke, 20.04, 772.7)):
            self.assertEqual(config["unresolvable_metrics"], [])
            self.assertEqual(config["metric_floor_ms"], .020)
            self.assertEqual(config["case_time_cap_s"], case_cap)
            self.assertEqual(config["suite_time_cap_s"], suite_cap)
            self.assertEqual(config["process_timeout_s"], 20.04)


if __name__ == "__main__":
    unittest.main()
