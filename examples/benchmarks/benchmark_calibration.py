"""Recommend a policy from a fixed-budget A/A pilot, never confirm performance.

The recommendation uses only checkpoints measured in the pilot. It does not
extrapolate repetition counts, enlarge error budgets, relax the comparison band,
or claim that noisy metrics have become resolvable. Use a separate fresh run
after fixing the recommended policy.
"""

import copy
import math
import re

from benchmark_stopping import FixedCheckpointStopping, MedianInterval, StoppingConfig


class Calibration:
    @staticmethod
    def recommend(report):
        config, stopping, executable, schedule = Calibration.validate_report(report)
        results = report["results"]
        resolution_counts = set()
        exclusions = []
        completed = 0
        eligible_metrics = 0
        durations = {}
        measured = set()
        measured_metrics = set()
        for case in results:
            name, keys, medians, reps = Calibration.validate_case(case, stopping)
            if name in measured:
                raise ValueError("duplicate calibration case: " + name)
            measured.add(name)
            durations[name] = case["elapsed_s"]
            complete = reps == stopping.max_reps and case["status"] != "failed"
            completed += complete
            for key in keys:
                mode, metric = key.split("/")
                measured_metrics.add((name, mode, metric, schedule, schedule))
                candidate, baseline = medians["candidate"][key], medians["baseline"][key]
                baseline_median = MedianInterval.median(baseline)
                reason = None
                if case["status"] == "failed":
                    reason = "A/A pilot case failed; no usable calibration result: " + case["reason"]
                elif not complete:
                    reason = (f"A/A pilot completed {reps}/{stopping.max_reps} process pairs; "
                              "insufficient calibration data")
                elif baseline_median < config["metric_floor_ms"]:
                    reason = (f"A/A pilot baseline median {baseline_median:.9g} ms is below the "
                              f"configured {config['metric_floor_ms']:.9g} ms floor; resolution is not claimed")
                else:
                    # Recompute every look from the raw per-process medians. Stored
                    # conclusions are report output, not calibration input authority.
                    decisions = [FixedCheckpointStopping.evaluate(candidate[:n], baseline[:n], stopping,
                                                                  metric_count=len(keys))
                                 for n in stopping.checkpoints]
                    if decisions[-1]["status"] != "equivalent":
                        reason = (f"A/A pilot final interval is {decisions[-1]['status']} at {reps} reps; "
                                  "insufficient evidence for equivalence under the configured band and error rate")
                    else:
                        earliest = next(n for index, n in enumerate(stopping.checkpoints)
                                        if all(look["status"] == "equivalent" for look in decisions[index:]))
                        resolution_counts.add(earliest)
                        eligible_metrics += 1
                if reason is not None:
                    exclusions.append({"case": name, "mode": mode, "metric": metric,
                                       "baseline_schedule": schedule, "candidate_schedule": schedule,
                                       "reason": reason})
        selected = report.get("selected_cases")
        if selected is not None and (not isinstance(selected, list) or
                                     any(not isinstance(name, str) for name in selected) or
                                     len(set(selected)) != len(selected) or set(selected) != measured):
            raise ValueError("calibration results do not cover every selected case")
        recommendation = copy.deepcopy(config)
        if resolution_counts:
            checkpoints = sorted(resolution_counts | {stopping.max_reps})
            recommendation["stopping"].update(checkpoints=checkpoints, min_reps=checkpoints[0])
        # A subset pilot must not silently remove exclusions for unmeasured cases
        # or for other schedule comparisons from the supplied policy.
        retained = [entry for entry in recommendation["unresolvable_metrics"]
                    if (entry["case"], entry["mode"], entry["metric"], entry["baseline_schedule"],
                        entry["candidate_schedule"]) not in measured_metrics]
        recommendation["unresolvable_metrics"] = retained + exclusions
        warning = ("A/A pilot-derived policy only. The pilot does not certify future comparisons. "
                   "Fix this policy before an independent fresh run; do not reuse pilot observations "
                   "as confirmatory evidence. Unmeasured cases retain provisional settings.")
        recommendation["description"] = warning
        recommendation["provenance"] = {
            "status": "aa_pilot_derived" if eligible_metrics else "insufficient_aa",
            "source_revision": report.get("calibration_source_revision"),
            "executable_sha256": executable,
            "candidate_schedule": schedule,
            "baseline_schedule": schedule,
            "measured_case_count": len(results),
            "completed_case_count": completed,
            "eligible_metric_count": eligible_metrics,
            "excluded_metric_count": len(exclusions),
            "retained_exclusion_count": len(retained),
            "observed_case_elapsed_s": durations,
            "warning": warning,
        }
        return recommendation

    @staticmethod
    def validate_report(report):
        if (not isinstance(report, dict) or report.get("calibration") is not True or
                report.get("status") != "complete"):
            raise ValueError("recommendation requires a completed A/A calibration report")
        executables = report.get("executables")
        if not isinstance(executables, dict) or set(executables) != {"candidate", "baseline"}:
            raise ValueError("calibration must identify both executables")
        identities = []
        for arm in ("candidate", "baseline"):
            record = executables[arm]
            if (not isinstance(record, dict) or not isinstance(record.get("sha256"), str) or
                    not re.fullmatch(r"[0-9a-fA-F]{64}", record["sha256"]) or
                    not isinstance(record.get("schedule"), str) or not record["schedule"]):
                raise ValueError("invalid calibration executable identity")
            identities.append((record["sha256"].lower(), record["schedule"]))
        if identities[0] != identities[1]:
            raise ValueError("A/A calibration requires identical executable hashes and schedules")
        revision = report.get("calibration_source_revision")
        if revision is not None and (not isinstance(revision, str) or
                                     not re.fullmatch(r"[0-9a-fA-F]{7,40}", revision)):
            raise ValueError("calibration_source_revision must be a Git SHA when supplied")
        config = report.get("config")
        if not isinstance(config, dict):
            raise ValueError("calibration report must include its complete policy config")
        required = {"stopping", "warmups", "samples", "case_time_cap_s", "suite_time_cap_s",
                    "process_timeout_s", "listing_timeout_s", "order_seed", "driver_cache_max_bytes",
                    "metric_floor_ms", "unresolvable_metrics"}
        if not required <= config.keys() or config.keys() - required - {"description", "provenance"}:
            raise ValueError("incomplete calibration policy config")
        stopping = StoppingConfig.from_dict(config["stopping"])
        if set(config["stopping"]) != {"checkpoints", "min_reps", "max_reps", "error_rate", "relative_band"}:
            raise ValueError("calibration policy must explicitly declare every stopping setting")
        if "provenance" in config and not isinstance(config["provenance"], dict):
            raise ValueError("calibration policy provenance must be an object")
        floor = config["metric_floor_ms"]
        if type(floor) not in (int, float) or not math.isfinite(floor) or floor < 0:
            raise ValueError("metric_floor_ms must be finite and nonnegative")
        for name in ("case_time_cap_s", "suite_time_cap_s", "process_timeout_s", "listing_timeout_s"):
            value = config[name]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        for name, lower, upper in (("warmups", 0, 100), ("samples", 1, 1000),
                                   ("order_seed", 0, 2**32 - 1),
                                   ("driver_cache_max_bytes", 1, 2**63 - 1)):
            if type(config[name]) is not int or not lower <= config[name] <= upper:
                raise ValueError("invalid calibration setting: " + name)
        existing = config["unresolvable_metrics"]
        fields = {"case", "mode", "metric", "baseline_schedule", "candidate_schedule", "reason"}
        if not isinstance(existing, list) or any(not isinstance(entry, dict) or set(entry) != fields or
                                               any(not isinstance(value, str) or not value
                                                   for value in entry.values()) for entry in existing):
            raise ValueError("invalid existing unresolvable_metrics entries")
        identities_seen = set()
        for entry in existing:
            identity = tuple(entry[key] for key in sorted(fields - {"reason"}))
            if (entry["mode"] not in ("allocate", "reuse") or entry["metric"] not in ("gpu_ms", "wall_ms") or
                    identity in identities_seen):
                raise ValueError("invalid or duplicate existing unresolvable_metrics entry")
            identities_seen.add(identity)
        results = report.get("results")
        if not isinstance(results, list) or not results:
            raise ValueError("calibration report must contain at least one explicit case result")
        return config, stopping, *identities[0]

    @staticmethod
    def validate_case(case, stopping):
        if (not isinstance(case, dict) or not isinstance(case.get("case"), str) or not case["case"] or
                case.get("status") not in {"equivalent", "faster", "slower", "unresolvable", "failed"} or
                not isinstance(case.get("reason"), str)):
            raise ValueError("invalid calibration case result")
        reps = case.get("reps")
        if type(reps) is not int or not 0 <= reps <= stopping.max_reps:
            raise ValueError("calibration repetition count must be within the configured cap")
        elapsed = case.get("elapsed_s")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("calibration elapsed_s must be finite and nonnegative")
        medians = case.get("process_medians")
        if not isinstance(medians, dict) or set(medians) != {"candidate", "baseline"}:
            raise ValueError("calibration requires process medians from both arms")
        if any(not isinstance(values, dict) or not values for values in medians.values()):
            raise ValueError("calibration requires a nonempty metric catalog")
        keys = list(medians["candidate"])
        allowed = {f"{mode}/{metric}" for mode in ("allocate", "reuse") for metric in ("gpu_ms", "wall_ms")}
        if set(keys) != set(medians["baseline"]) or not set(keys) <= allowed:
            raise ValueError("calibration metric catalogs differ or contain unknown metrics")
        modes = {key.split("/")[0] for key in keys}
        if set(keys) != {f"{mode}/{metric}" for mode in modes for metric in ("gpu_ms", "wall_ms")}:
            raise ValueError("calibration must retain both GPU and wall timing for every mode")
        metrics = case.get("metrics")
        if not isinstance(metrics, dict) or set(metrics) != set(keys):
            raise ValueError("calibration result omitted or added a metric")
        for values in medians.values():
            for samples in values.values():
                if not isinstance(samples, list) or len(samples) != reps:
                    raise ValueError("calibration process sample count does not match reps")
                MedianInterval.checked_samples(samples)
        looks = case.get("looks")
        expected = [n for n in stopping.checkpoints if n <= reps]
        if (not isinstance(looks, list) or any(not isinstance(look, dict) for look in looks) or
                [look.get("reps") for look in looks] != expected or
                any(type(look.get("reps")) is not int or not isinstance(look.get("metrics"), dict) or
                    set(look["metrics"]) != set(keys) for look in looks)):
            raise ValueError("calibration must record every configured look and every metric")
        return case["case"], keys, medians, reps
