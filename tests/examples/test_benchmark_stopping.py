#!/usr/bin/env python3
"""Synthetic process-median tests, requiring neither CUDA nor PyTorch."""

from fractions import Fraction
import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/benchmarks"))
from benchmark_stopping import FixedCheckpointStopping, MedianInterval, StoppingConfig


class ConfigTests(unittest.TestCase):
    def test_defaults_and_json_style_config(self):
        config = StoppingConfig.from_dict({"checkpoints": [10, 20]})
        self.assertEqual(config, StoppingConfig())
        self.assertEqual(config.checkpoints, (10, 20))

    def test_invalid_configs(self):
        for change in ({"min_reps": 0}, {"min_reps": True}, {"max_reps": 2},
                       {"max_reps": 22}, {"checkpoints": []}, {"checkpoints": "10,20"},
                       {"checkpoints": [10, 10, 20]}, {"checkpoints": [20, 10, 20]},
                       {"checkpoints": [9, 20]}, {"checkpoints": [10]},
                       {"checkpoints": [10.0, 20]}, {"checkpoints": [10, 21]},
                       {"error_rate": 0}, {"error_rate": 1}, {"error_rate": math.nan},
                       {"error_rate": math.inf}, {"error_rate": True},
                       {"relative_band": 0}, {"relative_band": -0.1},
                       {"relative_band": 1}, {"relative_band": math.nan},
                       {"maximum_reps": 20}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                StoppingConfig.from_dict(change)


class MedianIntervalTests(unittest.TestCase):
    def test_known_exact_order_statistics(self):
        # P(Binomial(10,.5) < 2) = 11/1024, giving coverage 1002/1024.
        values = list(range(1, 11))
        self.assertEqual(MedianInterval.tail_probability(10, 1), 11 / 1024)
        self.assertEqual(MedianInterval.bounds(values, 0.05), (2, 9))
        self.assertEqual(MedianInterval.bounds(values, 0.01), (1, 10))
        self.assertEqual(MedianInterval.bounds(values, 0.001), (0, math.inf))
        self.assertEqual(MedianInterval.bounds([], 0.05), (0, math.inf))

    def test_exact_boundary_is_included_without_rounding_up(self):
        boundary = 22 / 1024
        self.assertEqual(MedianInterval.order_index(10, boundary), 2)
        self.assertEqual(MedianInterval.order_index(10, math.nextafter(boundary, 0)), 1)

    def test_tail_endpoints(self):
        self.assertEqual(MedianInterval.tail_probability(10, -1), 0)
        self.assertEqual(MedianInterval.tail_probability(10, 10), 1)
        self.assertEqual(MedianInterval.tail_probability(0, 0), 1)

    def test_nonfinite_nonpositive_and_nonnumeric_samples_fail(self):
        for bad in (0, -1, math.nan, math.inf, -math.inf, True, "1", None):
            with self.subTest(sample=bad), self.assertRaises(ValueError):
                MedianInterval.bounds([1, bad], 0.05)

    def test_median_uses_process_observations_and_avoids_overflow(self):
        self.assertEqual(MedianInterval.median([4, 1, 2]), 2)
        self.assertEqual(MedianInterval.median([4, 1, 2, 3]), 2.5)
        self.assertEqual(MedianInterval.median([1e308, 1e308]), 1e308)

    def test_exact_coverage_for_all_sign_patterns(self):
        # Enumerate signs about a fixed median, rather than simulating coverage.
        # Every sign pattern has mass 2^-n under a continuous median-zero law.
        for n in range(1, 11):
            for alpha in (0.05, 0.2, 0.4):
                misses = 0
                for signs in itertools.product((0, 1), repeat=n):
                    samples = [1 if sign == 0 else 3 for sign in signs]
                    lower, upper = MedianInterval.bounds(samples, alpha)
                    misses += not lower <= 2 <= upper
                self.assertLessEqual(Fraction(misses, 1 << n), Fraction(alpha))

    def test_each_checkpoint_and_joint_union_bound(self):
        config = StoppingConfig()
        for metric_count in (1, 2, 4, 20):
            result = FixedCheckpointStopping.evaluate([], [], config, metric_count)
            alpha = result["per_interval_error_rate"]
            total = Fraction(0)
            for n in config.checkpoints:
                r = MedianInterval.order_index(n, alpha)
                miss = Fraction(2 * sum(math.comb(n, k) for k in range(r)), 1 << n)
                self.assertLessEqual(miss, Fraction(alpha))
                total += miss * metric_count * 2
            self.assertLessEqual(total, Fraction(config.error_rate))


class StoppingTests(unittest.TestCase):
    def setUp(self):
        self.config = StoppingConfig()

    def evaluate(self, candidate, baseline, metric_count=2):
        return FixedCheckpointStopping.evaluate(candidate, baseline, self.config, metric_count)

    def test_clear_results_stop_at_first_checkpoint(self):
        for ratio, status in ((1.0, "equivalent"), (1.2, "slower"), (0.8, "faster")):
            with self.subTest(ratio=ratio):
                result = self.evaluate([ratio] * 10, [1] * 10)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["interval"], (ratio, ratio))

    def test_no_stopping_between_checkpoints_or_below_minimum(self):
        for n in (0, 1, 9, 11, 19):
            result = self.evaluate([2] * n, [1] * n)
            self.assertEqual(result["status"], "continue")
            self.assertFalse(result["checkpoint"])
            self.assertIsNone(result["interval"])

    def test_touching_either_boundary_is_unresolved(self):
        for ratio in (0.95, 1.05):
            with self.subTest(ratio=ratio):
                self.assertEqual(self.evaluate([ratio] * 10, [1] * 10)["status"], "continue")
                self.assertEqual(self.evaluate([ratio] * 20, [1] * 20)["status"], "unresolvable")

    def test_each_band_interval_geometry(self):
        for interval, status in (((0.96, 1.04), "equivalent"), ((0.9, 0.94), "faster"),
                                 ((1.06, 1.1), "slower"), ((0.95, 1.04), "continue"),
                                 ((0.96, 1.05), "continue"), ((0.9, 0.95), "continue"),
                                 ((1.05, 1.1), "continue"), ((0.9, 1.1), "continue")):
            with self.subTest(interval=interval):
                self.assertEqual(FixedCheckpointStopping.classify(interval, 0.05), status)

    def test_baseline_uncertainty_prevents_false_resolution(self):
        result = self.evaluate([1] * 20, [0.8, 1.2] * 10)
        self.assertEqual(result["status"], "unresolvable")
        self.assertLess(result["interval"][0], 0.95)
        self.assertGreater(result["interval"][1], 1.05)

    def test_cap_can_end_before_finite_interval_is_possible(self):
        config = StoppingConfig(checkpoints=(2, 4), min_reps=2, max_reps=4)
        first = FixedCheckpointStopping.evaluate([1] * 2, [1] * 2, config)
        last = FixedCheckpointStopping.evaluate([1] * 4, [1] * 4, config)
        self.assertEqual(first["status"], "continue")
        self.assertEqual(last["status"], "unresolvable")
        self.assertEqual(last["interval"], (0, math.inf))

    def test_configurable_band_minimum_and_error_budget(self):
        config = StoppingConfig(checkpoints=(20, 40), min_reps=20, max_reps=40,
                                relative_band=0.1, error_rate=0.1)
        result = FixedCheckpointStopping.evaluate([1.08] * 20, [1] * 20, config, metric_count=4)
        self.assertEqual(result["status"], "equivalent")
        self.assertLessEqual(result["per_interval_error_rate"], 0.1 / (2 * 4 * 2))

    def test_resolves_at_a_later_checkpoint(self):
        candidate = [0.8, 1.2] * 2 + [1] * 6
        self.assertEqual(self.evaluate(candidate, [1] * 10)["status"], "continue")
        candidate += [1] * 10
        self.assertEqual(self.evaluate(candidate, [1] * 20)["status"], "equivalent")

    def test_first_default_look_supports_all_four_metrics(self):
        result = self.evaluate([1] * 10, [1] * 10, metric_count=4)
        self.assertEqual(result["status"], "equivalent")
        self.assertEqual(MedianInterval.order_index(10, result["per_interval_error_rate"]), 1)

    def test_invalid_process_counts_and_metric_counts(self):
        with self.assertRaises(ValueError):
            self.evaluate([1], [])
        with self.assertRaises(ValueError):
            self.evaluate([1] * 21, [1] * 21)
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.evaluate([], [], count)


if __name__ == "__main__":
    unittest.main()
