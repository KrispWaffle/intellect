#!/usr/bin/env python3
"""Reproduce the archived first lyrica CUDA A/A advisory data.

This converts a fixed historical CSV, not raw observations. It neither reruns
the bootstrap nor supplies a confidence interval for adaptive stopping.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


class CudaNoiseAdvisory:
    ROOT = Path(__file__).resolve().parents[2]
    NAME = "2026-10-29-aa-cffc13cc54-cuda-provisional-noise-floor"
    SOURCE = ROOT / "benchmarks/calibration" / (NAME + ".csv")
    OUTPUT = SOURCE.with_suffix(".json")
    # Digest of the supplied CSV encoded as UTF-8 with LF line endings.
    SOURCE_SHA256 = "666c100d25f399fb353e1c30785af528810070f1d25b9e62ca185d1df36866d9"
    BAND = 0.05
    PATHS = ("baseline", "default", "scalar32-reduction", "staged32-reduction", "tile16")
    MODES = ("allocate", "reuse")
    METRICS = ("gpu_ms", "wall_ms")
    BIASED_WORKLOADS = ("elementwise-256", "matmul-7x13x11")
    COLUMNS = ("case", "metric", "median_a", "median_b", "pct_diff", "spread", "ci_frac", "n_a", "n_b")
    WARNING = ("PROVISIONAL AND POSSIBLY TOO LOOSE. Advisory only; must not gate pass/fail. "
               "The floor partly reflects |A-B| and the tiny reuse-case A/B bias is unexplained. "
               "Keep every threshold inactive until that bias is explained and the policy is reviewed.")

    @staticmethod
    def read_rows(path):
        reader = csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8")))
        if reader.fieldnames != list(CudaNoiseAdvisory.COLUMNS):
            raise ValueError("unexpected CUDA A/A CSV columns")
        rows, seen, workloads = [], set(), set()
        for line, raw in enumerate(reader, 2):
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError(f"malformed CUDA A/A CSV row {line}")
            parts = raw["case"].split("/")
            if (len(parts) != 3 or not parts[0] or parts[1] not in CudaNoiseAdvisory.PATHS or
                    parts[2] not in CudaNoiseAdvisory.MODES or raw["metric"] not in CudaNoiseAdvisory.METRICS):
                raise ValueError(f"invalid case or metric in CUDA A/A CSV row {line}")
            identity = (raw["case"], raw["metric"])
            if identity in seen:
                raise ValueError(f"duplicate CUDA A/A observation: {identity}")
            seen.add(identity)
            workloads.add(parts[0])
            row = {"case": raw["case"], "metric": raw["metric"]}
            for field in ("median_a", "median_b", "pct_diff", "spread", "ci_frac"):
                value = float(raw[field])
                if not math.isfinite(value) or (field != "pct_diff" and value < 0):
                    raise ValueError(f"invalid {field} in CUDA A/A CSV row {line}")
                row[field] = value
            if row["median_a"] <= 0 or row["median_b"] <= 0:
                raise ValueError("CUDA A/A medians must be positive")
            difference = 100 * (row["median_b"] - row["median_a"]) / row["median_a"]
            if not math.isclose(row["pct_diff"], difference, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("CUDA A/A pct_diff disagrees with the side medians")
            row.update(n_a=int(raw["n_a"]), n_b=int(raw["n_b"]))
            if row["n_a"] != 8 or row["n_b"] != 7:
                raise ValueError("this historical CUDA A/A data requires A1-A8 and B1-B7")
            rows.append(row)
        expected = {(f"{workload}/{path}/{mode}", metric)
                    for workload in workloads for path in CudaNoiseAdvisory.PATHS
                    for mode in CudaNoiseAdvisory.MODES for metric in CudaNoiseAdvisory.METRICS}
        if len(workloads) != 42 or len(rows) != 840 or seen != expected:
            raise ValueError("CUDA A/A data must cover all 42 workloads, five paths, two modes and both metrics")
        return rows

    @staticmethod
    def entry(row):
        workload, _, mode = row["case"].split("/")
        reason = None
        # Exclude both metrics of these cases before deriving any threshold.
        if workload in CudaNoiseAdvisory.BIASED_WORKLOADS and mode == "reuse":
            reason = "unexplained A/B bias in this tiny reuse case; no threshold derived"
        elif row["ci_frac"] > CudaNoiseAdvisory.BAND or abs(row["pct_diff"]) / 100 > CudaNoiseAdvisory.BAND:
            reason = "advisory floor exceeds the 5% band; no threshold derived"
        return {"case": row["case"], "metric": row["metric"],
                "status": "unresolvable" if reason else "advisory",
                "provisional": True, "possibly_too_loose": True, "active": False,
                "threshold_fraction": None if reason else max(row["ci_frac"], abs(row["pct_diff"]) / 100),
                "reason": reason}

    @staticmethod
    def generate(csv_path):
        rows = CudaNoiseAdvisory.read_rows(csv_path)
        digest = hashlib.sha256(Path(csv_path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        if digest != CudaNoiseAdvisory.SOURCE_SHA256:
            raise ValueError("CSV differs from the supplied historical data; review provenance before regenerating")
        entries = [CudaNoiseAdvisory.entry(row) for row in rows]
        summary = {}
        for metric in CudaNoiseAdvisory.METRICS:
            group = [row for row in rows if row["metric"] == metric]
            widths = [row["ci_frac"] for row in group]
            summary[metric] = {
                "rows": len(group),
                "flagged": sum(row["ci_frac"] > 0.05 or abs(row["pct_diff"]) > 5 for row in group),
                "median_ci_fraction": statistics.median(widths),
                "ci_under_2_percent": sum(width < 0.02 for width in widths),
                "ci_2_through_5_percent": sum(0.02 <= width <= 0.05 for width in widths),
                "ci_over_5_percent": sum(width > 0.05 for width in widths),
                "absolute_diff_over_5_percent": sum(abs(row["pct_diff"]) > 5 for row in group),
                "unresolvable": sum(row["metric"] == metric and row["status"] == "unresolvable" for row in entries),
            }
        return {
            "schema_version": 1,
            "kind": "cuda_noise_advisory",
            "historical_only": True,
            "superseded_by": "2026-10-29-aa2-ef53906c-noise-floors.json",
            "status": "provisional_possibly_too_loose",
            "active": False,
            "gates_pass_fail": False,
            "warning": CudaNoiseAdvisory.WARNING,
            "provenance": {
                "host": "lyrica",
                "source_file": CudaNoiseAdvisory.NAME + ".csv",
                "source_path": "C:\\junk\\intellect-perf\\" + CudaNoiseAdvisory.NAME + ".csv",
                "source_script": "2026-10-29-aa-cffc13cc54-provisional-analysis-v1.py",
                "repository_generator": "examples/benchmarks/cuda_noise_advisory.py",
                "supplied_csv_sha256_utf8_lf": digest,
                "source_revision_a": "cffc13c",
                "source_revision_b": "cffc13c",
                "repetitions_a": [f"A{i}" for i in range(1, 9)],
                "repetitions_b": [f"B{i}" for i in range(1, 8)],
                "each_rep_separate_process": True,
                "samples_per_case_per_process": 15,
                "window_start": "2026-10-29T11:21:00-07:00",
                "window_end": "2026-10-29T11:33:00-07:00",
                "timezone": "America/Los_Angeles",
                "background_load_cores": {"min": 0.3, "max": 0.7, "description": "light background load"},
                "bootstrap": {
                    "confidence_level": 0.95, "resamples": 10000, "seed": 20261029,
                    "definition": "pooled A+B bootstrap CI full width of the median over per-process medians, divided by pooled median",
                    "raw_process_medians_supplied": False,
                    "bootstrap_recomputed_here": False,
                },
                "pct_diff_definition": "100 * (median_b - median_a) / median_a",
                "source_flag_definition": "ci_frac > 0.05 or abs(pct_diff) > 5",
                "coverage": {"workloads": 42, "paths": list(CudaNoiseAdvisory.PATHS),
                             "modes": list(CudaNoiseAdvisory.MODES), "cases": 420, "rows": 840},
                "reported_bias": {
                    "case_patterns": [name + "/*/reuse" for name in CudaNoiseAdvisory.BIASED_WORKLOADS],
                    "affected_case_count": 10,
                    "gpu_a_over_b_approximate_range": [2.1, 2.5],
                    "median_a_over_b_all_210_reuse_gpu_cases_reported": 1.00,
                    "explanation": "unknown",
                },
            },
            "policy": {
                "band_fraction": CudaNoiseAdvisory.BAND,
                "advisory_floor_definition": "max(ci_frac, abs(pct_diff) / 100)",
                "threshold_definition": "advisory floor only for eligible rows; null for unresolvable rows",
                "bias_exclusion_metrics": list(CudaNoiseAdvisory.METRICS),
                "runtime_effect": "none; not a runner config, stopping interval, or active exclusion policy",
                "activation": "prohibited until the A/B bias is explained and the policy is reviewed",
            },
            "other_family_defaults": {
                family: "placeholder_pending_perf_scout_rerun"
                for family in ("cuda_residency", "cpu_schedule", "pytorch")
            },
            "summary": summary,
            "thresholds": entries,
        }

    @staticmethod
    def render(document):
        # One complete row per line keeps this generated table reviewable.
        header = {key: value for key, value in document.items() if key != "thresholds"}
        prefix = json.dumps(header, indent=2, allow_nan=False)[:-2]
        rows = ["    " + json.dumps(row, allow_nan=False) for row in document["thresholds"]]
        return prefix + ',\n  "thresholds": [\n' + ",\n".join(rows) + "\n  ]\n}\n"

    @staticmethod
    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--csv", type=Path, default=CudaNoiseAdvisory.SOURCE)
        parser.add_argument("--output", type=Path, default=CudaNoiseAdvisory.OUTPUT)
        parser.add_argument("--check", action="store_true", help="verify the generated artifact without writing")
        args = parser.parse_args()
        try:
            text = CudaNoiseAdvisory.render(CudaNoiseAdvisory.generate(args.csv))
            if args.output.resolve() == args.csv.resolve():
                raise ValueError("output must not overwrite the source CSV")
            if args.check:
                if args.output.read_text(encoding="utf-8") != text:
                    raise ValueError("advisory JSON is stale; regenerate it from the supplied CSV")
            else:
                args.output.write_text(text, encoding="utf-8", newline="\n")
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"{'Verified' if args.check else 'Wrote'} 840 inactive advisory rows: {args.output}")
        return 0


if __name__ == "__main__":
    raise SystemExit(CudaNoiseAdvisory.main())
