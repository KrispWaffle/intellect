#!/usr/bin/env python3
"""Test policy recommendations from synthetic A/A pilots without a GPU."""

import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/benchmarks"))
from benchmark_calibration import Calibration
from benchmark_stopping import FixedCheckpointStopping, StoppingConfig


class CalibrationTests(unittest.TestCase):
    @staticmethod
    def report():
        return {
            "calibration": True, "status": "complete", "calibration_source_revision": "a" * 40,
            "executables": {arm: {"sha256": "b" * 64, "schedule": "default"}
                            for arm in ("candidate", "baseline")},
            "config": {"stopping": {"checkpoints": [10, 20, 40], "min_reps": 10, "max_reps": 40,
                                    "error_rate": 0.05, "relative_band": 0.05},
                       "warmups": 3, "samples": 15, "metric_floor_ms": 0.02,
                       "case_time_cap_s": 300, "suite_time_cap_s": 3600,
                       "process_timeout_s": 120, "listing_timeout_s": 60,
                       "order_seed": 100, "driver_cache_max_bytes": 1073741824,
                       "unresolvable_metrics": []},
            "results": [],
        }

    @staticmethod
    def add_case(report, name="case", *, candidate=None, baseline=None, reps=None, failed=False):
        stop = StoppingConfig.from_dict(report["config"]["stopping"])
        reps = stop.max_reps if reps is None else reps
        candidate = {"reuse/gpu_ms": [1] * reps, "reuse/wall_ms": [2] * reps} if candidate is None else candidate
        baseline = copy.deepcopy(candidate) if baseline is None else baseline
        keys = list(candidate)
        looks = [{"reps": n, "metrics": {key: FixedCheckpointStopping.evaluate(candidate[key][:n],
                                                                                 baseline[key][:n], stop,
                                                                                 metric_count=len(keys))
                                          for key in keys}}
                 for n in stop.checkpoints if n <= reps]
        case = {"case": name, "reps": reps, "status": "failed" if failed else "equivalent",
                "reason": "fixture failure" if failed else "calibration_rep_cap", "elapsed_s": 50,
                "metrics": {key: {} for key in keys}, "looks": looks,
                "process_medians": {"candidate": candidate, "baseline": baseline}}
        report["results"].append(case)
        return case

    def test_recommends_observed_looks_without_relaxing_policy(self):
        report = self.report()
        self.add_case(report)
        before = copy.deepcopy(report)
        result = Calibration.recommend(report)
        self.assertEqual(result["stopping"]["checkpoints"], [10, 40])
        self.assertEqual(result["stopping"]["min_reps"], 10)
        self.assertEqual(result["stopping"]["max_reps"], 40)
        self.assertEqual(result["stopping"]["error_rate"], 0.05)
        self.assertEqual(result["stopping"]["relative_band"], 0.05)
        for key in report["config"].keys() - {"stopping", "unresolvable_metrics"}:
            self.assertEqual(result[key], report["config"][key])
        self.assertEqual(result["provenance"]["status"], "aa_pilot_derived")
        self.assertEqual(result["provenance"]["completed_case_count"], 1)
        self.assertEqual(result["provenance"]["eligible_metric_count"], 2)
        self.assertEqual(result["provenance"]["excluded_metric_count"], 0)
        self.assertIn("independent fresh run", result["description"])
        self.assertEqual(report, before)

    def test_first_equivalence_must_persist_at_later_looks(self):
        report = self.report()
        values = [1] * 10 + [0.8, 1.2] * 5 + [1] * 20
        baseline = {"reuse/gpu_ms": [1] * 40, "reuse/wall_ms": [1] * 40}
        self.add_case(report, candidate={key: values for key in baseline}, baseline=baseline)
        result = Calibration.recommend(report)
        self.assertEqual(result["stopping"]["checkpoints"], [40])
        self.assertEqual(result["stopping"]["min_reps"], 40)

    def test_keeps_union_of_metric_resolution_counts(self):
        report = self.report()
        late = [0.8, 1.2] * 2 + [1] * 36
        self.add_case(report, candidate={"reuse/gpu_ms": late, "reuse/wall_ms": [1] * 40},
                      baseline={"reuse/gpu_ms": [1] * 40, "reuse/wall_ms": [1] * 40})
        result = Calibration.recommend(report)
        self.assertEqual(result["stopping"]["checkpoints"], [10, 20, 40])

    def test_tiny_metric_is_explicitly_excluded_and_schedule_bound(self):
        report = self.report()
        self.add_case(report, candidate={"reuse/gpu_ms": [0.01] * 40, "reuse/wall_ms": [1] * 40})
        result = Calibration.recommend(report)
        self.assertEqual(len(result["unresolvable_metrics"]), 1)
        entry = result["unresolvable_metrics"][0]
        self.assertEqual((entry["case"], entry["mode"], entry["metric"]), ("case", "reuse", "gpu_ms"))
        self.assertEqual(entry["candidate_schedule"], "default")
        self.assertEqual(entry["baseline_schedule"], "default")
        self.assertIn("below", entry["reason"])
        self.assertNotIn("executable_sha256", entry)
        self.assertEqual(result["provenance"]["excluded_metric_count"], 1)

    def test_floor_is_strict_and_uses_baseline_not_candidate(self):
        report = self.report()
        self.add_case(report, candidate={"reuse/gpu_ms": [0.02] * 40, "reuse/wall_ms": [1] * 40})
        self.assertEqual(Calibration.recommend(report)["unresolvable_metrics"], [])
        report["results"][0]["process_medians"]["candidate"]["reuse/gpu_ms"] = [0.0199] * 40
        self.assertEqual(Calibration.recommend(report)["unresolvable_metrics"], [])

    def test_subset_mode_pilot_preserves_unmeasured_mode_exclusion(self):
        report = self.report()
        self.add_case(report)
        entry = {"case": "case", "mode": "allocate", "metric": "gpu_ms",
                 "baseline_schedule": "default", "candidate_schedule": "default",
                 "reason": "previous allocate pilot was unresolvable"}
        report["config"]["unresolvable_metrics"] = [entry]
        recommendation = Calibration.recommend(report)
        self.assertEqual(recommendation["unresolvable_metrics"], [entry])

    def test_noisy_final_look_is_not_certified(self):
        report = self.report()
        self.add_case(report, candidate={"reuse/gpu_ms": [0.8, 1.2] * 20,
                                         "reuse/wall_ms": [0.8, 1.2] * 20},
                      baseline={"reuse/gpu_ms": [1] * 40, "reuse/wall_ms": [1] * 40})
        result = Calibration.recommend(report)
        self.assertEqual(result["provenance"]["status"], "insufficient_aa")
        self.assertEqual(result["stopping"], report["config"]["stopping"])
        self.assertEqual(len(result["unresolvable_metrics"]), 2)
        self.assertTrue(all("insufficient evidence" in entry["reason"]
                            for entry in result["unresolvable_metrics"]))

    def test_failed_and_capped_cases_remain_explicit(self):
        report = self.report()
        self.add_case(report, "timeout", reps=13)
        self.add_case(report, "error", reps=0, failed=True)
        result = Calibration.recommend(report)
        self.assertEqual(result["provenance"]["completed_case_count"], 0)
        self.assertEqual(result["provenance"]["excluded_metric_count"], 4)
        self.assertEqual(result["provenance"]["observed_case_elapsed_s"], {"timeout": 50, "error": 50})
        self.assertTrue(any("13/40" in entry["reason"] for entry in result["unresolvable_metrics"]))
        self.assertTrue(any("failed" in entry["reason"] for entry in result["unresolvable_metrics"]))

    def test_stored_conclusions_cannot_override_raw_samples(self):
        report = self.report()
        case = self.add_case(report)
        for look in case["looks"]:
            for key in look["metrics"]:
                look["metrics"][key] = {"status": "slower", "interval": [5, 10]}
        self.assertEqual(Calibration.recommend(report)["unresolvable_metrics"], [])

    def test_unmeasured_exclusions_are_preserved(self):
        report = self.report()
        entry = {"case": "unmeasured", "mode": "reuse", "metric": "gpu_ms",
                 "candidate_schedule": "default", "baseline_schedule": "default", "reason": "prior pilot"}
        same_case = {**entry, "case": "case"}
        other_schedule = {**same_case, "candidate_schedule": "tile16"}
        report["config"]["unresolvable_metrics"] = [entry, same_case, other_schedule]
        self.add_case(report)
        result = Calibration.recommend(report)
        self.assertEqual(result["unresolvable_metrics"], [entry, other_schedule])
        self.assertEqual(result["provenance"]["retained_exclusion_count"], 2)

    def test_requires_true_complete_aa_and_identical_worker_settings(self):
        for mutate in (lambda r: r.update(calibration=False), lambda r: r.update(calibration=1),
                       lambda r: r.update(status="running"),
                       lambda r: r["executables"]["baseline"].update(sha256="c" * 64),
                       lambda r: r["executables"]["baseline"].update(schedule="baseline"),
                       lambda r: r["executables"]["baseline"].update(sha256="bad"),
                       lambda r: r.update(calibration_source_revision="not-a-sha")):
            report = self.report()
            self.add_case(report)
            mutate(report)
            with self.assertRaises(ValueError):
                Calibration.recommend(report)

    def test_rejects_invalid_or_missing_samples_and_looks(self):
        for mutate in (lambda c: c.update(reps=41), lambda c: c.update(reps=True),
                       lambda c: c["process_medians"]["candidate"]["reuse/gpu_ms"].pop(),
                       lambda c: c["process_medians"]["baseline"].pop("reuse/wall_ms"),
                       lambda c: c["metrics"].pop("reuse/gpu_ms"), lambda c: c["looks"].pop(),
                       lambda c: c["looks"][0]["metrics"].pop("reuse/gpu_ms"),
                       lambda c: c.update(elapsed_s=math.nan),
                       lambda c: c["process_medians"]["baseline"]["reuse/gpu_ms"].__setitem__(0, math.nan),
                       lambda c: c["process_medians"]["baseline"]["reuse/gpu_ms"].__setitem__(0, 0),
                       lambda c: c["process_medians"]["baseline"]["reuse/gpu_ms"].__setitem__(0, math.inf)):
            report = self.report()
            case = self.add_case(report)
            mutate(case)
            with self.assertRaises(ValueError):
                Calibration.recommend(report)

    def test_rejects_duplicate_case_and_empty_report(self):
        report = self.report()
        with self.assertRaises(ValueError):
            Calibration.recommend(report)
        self.add_case(report)
        self.add_case(report)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            Calibration.recommend(report)

    def test_rejects_silently_missing_selected_case(self):
        report = self.report()
        self.add_case(report)
        report["selected_cases"] = ["case", "omitted"]
        with self.assertRaisesRegex(ValueError, "every selected case"):
            Calibration.recommend(report)

    def test_recommendation_is_accepted_by_driver_config_loader(self):
        # Import only in the test; the calibration module has no runner import cycle.
        from adaptive_cuda_bench import AdaptiveConfig
        import json
        import tempfile
        report = self.report()
        self.add_case(report)
        result = Calibration.recommend(report)
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "recommended.json"
            path.write_text(json.dumps(result), encoding="utf-8")
            loaded = AdaptiveConfig.load(path)
        self.assertEqual(loaded["stopping"], result["stopping"])
        self.assertEqual(loaded["provenance"], result["provenance"])


if __name__ == "__main__":
    unittest.main()
