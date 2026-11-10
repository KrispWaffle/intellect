"""Fixed-look inference over medians from independent benchmark processes.

The observations here must each be a single process's median, never its inner
timing samples. Within each arm, process observations must be independent and
identically distributed with a positive population median. Drift or contention
violates that assumption. Independence between arms or metrics is not needed
for the union bound.
"""

from dataclasses import dataclass, fields
from fractions import Fraction
import math
from numbers import Real


@dataclass(frozen=True)
class StoppingConfig:
    """Provisional defaults pending an independent same-build A/A pilot.

    Checkpoints are fixed before any measurements. The error rate covers all
    looks, both arms, and every configured metric within one case. It does not
    correct across cases. A case needs a separate multiple-case allocation if a
    suite-wide error guarantee is required.
    """

    checkpoints: tuple = (10, 20)
    min_reps: int = 10
    max_reps: int = 20
    error_rate: float = 0.05
    relative_band: float = 0.05

    def __post_init__(self):
        if (type(self.min_reps) is not int or type(self.max_reps) is not int or
                not 1 <= self.min_reps <= self.max_reps):
            raise ValueError("require integer 1 <= min_reps <= max_reps")
        if not isinstance(self.checkpoints, (tuple, list)) or not self.checkpoints:
            raise ValueError("checkpoints must be a nonempty list or tuple")
        checkpoints = tuple(self.checkpoints)
        if (any(type(n) is not int for n in checkpoints) or
                any(not self.min_reps <= n <= self.max_reps for n in checkpoints) or
                any(a >= b for a, b in zip(checkpoints, checkpoints[1:])) or
                checkpoints[-1] != self.max_reps):
            raise ValueError("checkpoints must increase within min_reps..max_reps and end at max_reps")
        for name in ("error_rate", "relative_band"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real) or
                    not math.isfinite(value) or not 0 < value < 1):
                raise ValueError(f"{name} must be finite and strictly between zero and one")
        object.__setattr__(self, "checkpoints", checkpoints)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("stopping config must be an object")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError("unknown stopping config keys: " + ", ".join(sorted(unknown)))
        return cls(**values)


class MedianInterval:
    """Exact, distribution-free order-statistic intervals for positive medians.

    If B ~ Binomial(n, 1/2), use [X_(r), X_(n-r+1)] with the largest r for which
    2 P(B < r) <= alpha. For a continuous distribution this is the exact
    noncoverage probability; ties make it conservative. If no finite order
    statistics satisfy the budget, positivity supplies [0, infinity].

    Reference: Philip B. Stark, SticiGui, "Confidence Intervals for Population
    Percentiles", https://www.stat.berkeley.edu/pub/users/stark/SticiGui/Text/confidenceIntervals.htm
    """

    @staticmethod
    def checked_samples(samples):
        values = tuple(samples)
        if any(isinstance(value, bool) or not isinstance(value, Real) or
               not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("process medians must be finite positive numbers")
        return tuple(sorted(values))

    @staticmethod
    def tail_probability(n, k):
        """Return P(Binomial(n, 1/2) <= k), with exact integer summation."""
        if type(n) is not int or n < 0 or type(k) is not int:
            raise ValueError("binomial n must be a nonnegative integer and k an integer")
        if k < 0:
            return 0.0
        if k >= n:
            return 1.0
        return sum(math.comb(n, j) for j in range(k + 1)) / (1 << n)

    @staticmethod
    def order_index(n, error_rate):
        """Return the one-based lower order index, or zero for [0, infinity]."""
        if type(n) is not int or n < 0:
            raise ValueError("sample count must be a nonnegative integer")
        if (isinstance(error_rate, bool) or not isinstance(error_rate, Real) or
                not math.isfinite(error_rate) or not 0 < error_rate < 1):
            raise ValueError("interval error rate must be finite and strictly between zero and one")
        # Compare integers, so rounding cannot spend more than the supplied
        # floating-point error budget at a binomial boundary.
        budget = Fraction(error_rate)
        tail = 0
        selected = 0
        for r in range(1, (n + 1) // 2 + 1):
            tail += math.comb(n, r - 1)
            if 2 * tail * budget.denominator > budget.numerator * (1 << n):
                break
            selected = r
        return selected

    @staticmethod
    def bounds(samples, error_rate):
        values = MedianInterval.checked_samples(samples)
        r = MedianInterval.order_index(len(values), error_rate)
        return (values[r - 1], values[-r]) if r else (0.0, math.inf)

    @staticmethod
    def median(samples):
        values = MedianInterval.checked_samples(samples)
        if not values:
            return None
        middle = len(values) // 2
        if len(values) % 2:
            return values[middle]
        # Avoid overflowing when two large positive finite observations agree.
        return values[middle - 1] + (values[middle] - values[middle - 1]) / 2


class FixedCheckpointStopping:
    """Classify the ratio of population medians only at predeclared looks."""

    @staticmethod
    def classify(interval, relative_band):
        lower, upper = interval
        band_lower, band_upper = 1 - relative_band, 1 + relative_band
        if lower > band_lower and upper < band_upper:
            return "equivalent"
        if lower > band_upper:
            return "slower"
        if upper < band_lower:
            return "faster"
        return "continue"

    @staticmethod
    def evaluate(candidate_medians, baseline_medians, config, metric_count=2):
        if not isinstance(config, StoppingConfig):
            raise ValueError("config must be a StoppingConfig")
        if type(metric_count) is not int or metric_count < 1:
            raise ValueError("metric_count must be a positive integer fixed before sampling")
        candidate = MedianInterval.checked_samples(candidate_medians)
        baseline = MedianInterval.checked_samples(baseline_medians)
        if len(candidate) != len(baseline):
            raise ValueError("candidate and baseline must have equal process repetition counts")
        n = len(candidate)
        if n > config.max_reps:
            raise ValueError("process repetition count exceeds max_reps")
        candidate_median, baseline_median = MedianInterval.median(candidate), MedianInterval.median(baseline)
        ratio = candidate_median / baseline_median if n else None
        if ratio is not None and not math.isfinite(ratio):
            ratio = None
        # Round the floating budget downward if division rounded upward.
        exact_budget = Fraction(config.error_rate) / (len(config.checkpoints) * metric_count * 2)
        interval_error_rate = float(exact_budget)
        if Fraction(interval_error_rate) > exact_budget:
            interval_error_rate = math.nextafter(interval_error_rate, 0.0)
        if interval_error_rate == 0:
            raise ValueError("error_rate is too small for the configured number of intervals")
        result = {
            "status": "continue", "reason": "not a configured checkpoint", "reps": n,
            "checkpoint": n in config.checkpoints, "ratio": ratio, "interval": None,
            "candidate_median": candidate_median, "baseline_median": baseline_median,
            "candidate_interval": None, "baseline_interval": None,
            "per_interval_error_rate": interval_error_rate,
        }
        if n not in config.checkpoints:
            return result
        candidate_interval = MedianInterval.bounds(candidate, interval_error_rate)
        baseline_interval = MedianInterval.bounds(baseline, interval_error_rate)
        interval = (candidate_interval[0] / baseline_interval[1],
                    candidate_interval[1] / baseline_interval[0] if baseline_interval[0] else math.inf)
        status = FixedCheckpointStopping.classify(interval, config.relative_band)
        result.update(status=status, interval=interval, candidate_interval=candidate_interval,
                      baseline_interval=baseline_interval,
                      reason="interval overlaps or touches a band boundary" if status == "continue"
                      else "interval strictly inside band" if status == "equivalent"
                      else "interval strictly outside band")
        if status == "continue" and n == config.max_reps:
            result.update(status="unresolvable", reason="max_reps reached without a resolved interval")
        return result
