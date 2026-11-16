#!/usr/bin/env python3
"""Import the supplied second lyrica A/A floors without collecting timings.

The input contains rounded summary values, not raw per-process observations.
These descriptive bootstrap widths never configure adaptive stopping or gates.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


class AaNoiseAdvisory:
    ROOT = Path(__file__).resolve().parents[2]
    NAME = "2026-10-29-aa2-ef53906c"
    SOURCE = ROOT / "benchmarks/calibration" / (NAME + "-supplied-floors.txt")
    OUTPUT = SOURCE.with_name(NAME + "-noise-floors.json")
    SOURCE_SHA256 = "306a43eec67fe75ed203441ef0f090eaba4eb9bbe885f36038aa3a7558a924d6"
    REVISION = "ef53906c6974c9e743a897910ea49fd79ca39c1e"
    SUPPLIED_PATHS = ("baseline", "default", "scalar32-reduction", "staged32-reduction", "tile16")
    # The supplied paths cuda_bench still has.
    PATHS = ("baseline", "default", "tile16")
    TINY = ("elementwise-256", "matmul-7x13x11")
    NOISY_REASON = ("Short run: the launcher pinned its nvidia-smi logger to the same core 2. "
                    "The log contained 132 nonzero 0x4 throttle-mask samples, all aligned to "
                    "cpu-schedule processes; no cause is inferred from that alignment.")

    @staticmethod
    def entry(family, case, metric, value, measurement="single_call", median_a=None):
        floor = float(value)
        if not math.isfinite(floor) or floor < 0:
            raise ValueError("ci_frac must be finite and nonnegative")
        if median_a is not None and (not math.isfinite(float(median_a)) or float(median_a) <= 0):
            raise ValueError("median_a must be finite and positive")
        noisy = family in ("cpu_schedule", "cuda_residency")
        return {"family": family, "case": case, "metric": metric, "measurement": measurement,
                "status": "advisory", "active": False, "gates_pass_fail": False,
                "ci_frac": floor, "threshold_fraction": floor,
                "above_5_percent_band": floor > .05, "noisy": noisy,
                "noise_warning": AaNoiseAdvisory.NOISY_REASON if noisy else None,
                "median_a_ms": float(median_a) if median_a is not None else None,
                "n_a": 4 if noisy else 8, "n_b": 4 if noisy else 8}

    @staticmethod
    def read_rows(path):
        rows, section = [], None
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if line.startswith("CUDA FLOORS ("):
                section = "cuda"
                continue
            if line.startswith("CPU-SCHEDULE FLOORS ("):
                section = "cpu_schedule"
                continue
            if line.startswith("RESIDENCY FLOORS ("):
                section = "cuda_residency"
                continue
            if section == "cuda":
                match = re.fullmatch(r"(B:)?(\S+) g=(\S+) w=(\S+) med=(\S+)", line)
                if not match:
                    raise ValueError("invalid supplied CUDA floor row")
                batch, case, gpu, wall, median = match.groups()
                measurement = "batched_per_launch" if batch else "single_call"
                rows.append(AaNoiseAdvisory.entry(section, case, "gpu_ms", gpu, measurement, median))
                rows.append(AaNoiseAdvisory.entry(section, case, "wall_ms", wall, measurement))
            elif section in ("cpu_schedule", "cuda_residency"):
                case, separator, values = line.partition(": ")
                if not separator:
                    raise ValueError("invalid supplied short-run floor row")
                for value in values.split("; "):
                    if section == "cpu_schedule":
                        match = re.fullmatch(r"(\S+) (\S+) (\S+)", value)
                        if not match:
                            raise ValueError("invalid CPU-schedule floor")
                        suffix, floor, median = match.groups()
                        rows.append(AaNoiseAdvisory.entry(section, case + "/" + suffix, "call_ms", floor,
                                                          median_a=median))
                    else:
                        match = re.fullmatch(r"(\S+) g(\S+) w(\S+)", value)
                        if not match:
                            raise ValueError("invalid residency floor")
                        suffix, gpu, wall = match.groups()
                        rows.extend(AaNoiseAdvisory.entry(section, case + "/" + suffix, metric, floor)
                                    for metric, floor in (("gpu_ms", gpu), ("wall_ms", wall)))
            else:
                raise ValueError("floor row appears before a recognized family heading")
        AaNoiseAdvisory.validate_rows(rows, AaNoiseAdvisory.SUPPLIED_PATHS)
        return rows

    @staticmethod
    def validate_rows(rows, paths):
        fields = {"family", "case", "metric", "measurement", "status", "active", "gates_pass_fail",
                  "ci_frac", "threshold_fraction", "above_5_percent_band", "noisy", "noise_warning",
                  "median_a_ms", "n_a", "n_b"}
        if not isinstance(rows, list) or any(not isinstance(row, dict) or set(row) != fields for row in rows):
            raise ValueError("invalid advisory row fields")
        for row in rows:
            if any(not isinstance(row[key], str) for key in ("family", "case", "metric", "measurement")):
                raise ValueError("invalid advisory identity")
            if any(type(row[key]) not in (int, float) for key in ("ci_frac", "threshold_fraction")):
                raise ValueError("advisory floors must be numeric")
            if row["median_a_ms"] is not None and type(row["median_a_ms"]) not in (int, float):
                raise ValueError("advisory median must be numeric or null")
        identities = [(r["family"], r["case"], r["metric"], r["measurement"]) for r in rows]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate advisory identity")
        cuda = {r["case"].split("/")[0] for r in rows if r["family"] == "cuda"}
        cpu = {r["case"].split("/")[0] for r in rows if r["family"] == "cpu_schedule"}
        residency = ("device-chain/baseline", "elementwise/baseline", "matmul-bias/baseline",
                     "matmul-bias/fused-scalar", "matmul-bias/tile16", "nested-sums/baseline",
                     "row-sum/baseline", "row-sum/staged32")
        expected = {("cuda", f"{case}/{path}/{mode}", metric, "single_call") for case in cuda
                    for path in paths for mode in ("allocate", "reuse")
                    for metric in ("gpu_ms", "wall_ms")}
        expected.update(("cuda", f"{case}/{path}/reuse", metric, "batched_per_launch")
                        for case in AaNoiseAdvisory.TINY for path in paths
                        for metric in ("gpu_ms", "wall_ms"))
        expected.update(("cpu_schedule", f"{case}/{backend}/{schedule}", "call_ms", "single_call")
                        for case in cpu for backend in ("c", "llvm") for schedule in ("block4", "block8", "scalar"))
        expected.update(("cuda_residency", f"{case}/{a}/{b}/{api}", metric, "single_call")
                        for case in residency for a in (0, 1) for b in (0, 1) for api in ("host", "resident")
                        for metric in ("gpu_ms", "wall_ms"))
        if len(cuda) != 42 or len(cpu) != 15 or set(identities) != expected:
            raise ValueError("incomplete or unknown advisory workload/path/mode/metric coverage")
        for row in rows:
            if (row["active"] is not False or row["gates_pass_fail"] is not False or row["status"] != "advisory"):
                raise ValueError("measured floors must remain advisory and inactive")
            canonical = AaNoiseAdvisory.entry(row["family"], row["case"], row["metric"], row["ci_frac"],
                                             row["measurement"], row["median_a_ms"])
            if row != canonical:
                raise ValueError("advisory row disagrees with measured floor, units, or noise flags")

    @staticmethod
    def generate(path=SOURCE):
        rows = AaNoiseAdvisory.read_rows(path)
        digest = hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        if digest != AaNoiseAdvisory.SOURCE_SHA256:
            raise ValueError("supplied floor data changed; review provenance before regenerating")
        summary = {}
        for family, measurement, metrics in (("cuda", "single_call", ("gpu_ms", "wall_ms")),
                                              ("cuda", "batched_per_launch", ("gpu_ms", "wall_ms")),
                                              ("cpu_schedule", "single_call", ("call_ms",)),
                                              ("cuda_residency", "single_call", ("gpu_ms", "wall_ms"))):
            for metric in metrics:
                values = [r["ci_frac"] for r in rows if (r["family"], r["measurement"], r["metric"]) ==
                          (family, measurement, metric)]
                summary[f"{family}/{measurement}/{metric}"] = {
                    "rows": len(values), "median_ci_frac": statistics.median(values),
                    "over_5_percent": sum(value > .05 for value in values)}
        thresholds = [r for r in rows if r["family"] != "cuda" or r["case"].split("/")[1] in AaNoiseAdvisory.PATHS]
        return {
            "schema_version": 1, "kind": "aa_noise_advisory", "status": "measured_advisory",
            "active": False, "gates_pass_fail": False,
            "warning": "Measured descriptive floors only. No performance gates or adaptive stopping decisions.",
            "provenance": {
                "host": "lyrica", "run_directory": "C:\\junk\\intellect-perf\\" + AaNoiseAdvisory.NAME,
                "revision": AaNoiseAdvisory.REVISION, "date": "2026-10-29", "run_number": 2,
                "source": AaNoiseAdvisory.SOURCE.name, "supplied_text_sha256_utf8_lf": digest,
                "repository_generator": "examples/benchmarks/aa_noise_advisory.py",
                "cuda": {"balanced_ab_ba_pairs": 8, "included": "original pairs 1-6 plus two recovery pairs",
                         "excluded": "original B7 stalled; exclude both B7 and its partner A7",
                         "each_rep_separate_process": True, "cpu_core": 2, "samples": 15,
                         "warmups": 3, "batch_launches": 100},
                "short_rerun": {"families": ["cuda_residency", "cpu_schedule"], "ab_ba_pairs_per_suite": 4,
                                "cpu_core": 2, "noisy": True, "logger_cpu_core": 2,
                                "nonzero_0x4_throttle_mask_samples": 132,
                                "throttle_sample_alignment": "all aligned to cpu-schedule processes",
                                "warning": AaNoiseAdvisory.NOISY_REASON},
                "bootstrap": {"confidence_level": .95, "resamples": 10000, "seed": 20261029,
                              "definition": "full width of pooled A+B median bootstrap CI / pooled median of per-process medians",
                              "recomputed_here": False},
                "precision": "supplied rounded ci_frac and median_a values, preserved without fitting",
                "missing_columns": "median_b, pct_diff, raw process medians; CUDA wall and residency medians not supplied",
                "validation_sources": ["per-case.csv", "short-per-case.csv", "analysis-final.md"],
                "validation_source_sha256": {
                    "per-case.csv": "278a23afb85a5080baefe0b9beb4952164cc40e9f741ac4008446305e3473325",
                    "short-per-case.csv": "099e5bbfad0eaf421503b40831b4d07a1ab8fce62cf2ecc540d80fe619257e30",
                    "analysis-final.md": "eefe27cf980f568765719abd3fd8a34de87508395a15e96881e83c7424551a08"},
                "late_rows": "omitted; diagnostic only",
                "reported_cuda_headline": {"cases_per_metric": 420,
                                           "count_definition": "abs(pct_diff) > 5",
                                           "gpu_median_ci_frac": .016551745763204884,
                                           "gpu_abs_pct_diff_over_5_percent": 16,
                                           "wall_median_ci_frac": .01831879226015405,
                                           "wall_abs_pct_diff_over_5_percent": 3},
                "reported_short_headline": {"count_definition": "abs(pct_diff) > 5",
                                            "residency": {"cases_per_metric": 64, "gpu": 7, "wall": 6},
                                            "cpu_schedule": {"cases_per_metric": 90, "wall": 3}},
                "headline_reconciliation": "Headline counts use abs(pct_diff) > 5: CUDA 16 GPU and 3 wall; residency 7 GPU and 6 wall; CPU-schedule 3 wall. Floor-summary counts use ci_frac > 0.05: CUDA 51 GPU and 21 wall; residency 30 GPU and 25 wall; CPU-schedule 10 wall. These count different statistics and agree with the full CSVs. All 1,078 imported floors match CSV ci_frac rounded to four decimals.",
            },
            "policy": {"floor_definition": "ci_frac exactly; full width, no |A-B| term, multiplier, or clamping",
                       "timing_units": "ms; batched rows normalized per launch repetition",
                       "cpu_schedule_metric": "call_ms is the harness's wall-time-per-call metric",
                       "above_band": "keep the measured floor and mark above_5_percent_band; no exclusion or verdict",
                       "tiny_reuse": "measurable; report and check single-call and batched per-launch separately, each with its own floor",
                       "runtime_effect": "advisory report annotations only; never alters adaptive inference, eligibility, or exit status",
                       "late_position": "diagnostic only; no floor supplied",
                       "cuda_paths": "floors only for paths cuda_bench still has; the supplied scalar32-reduction "
                                     "and staged32-reduction rows are omitted, and scalar-reduction has no floor "
                                     "until an A/A run measures it"},
            "family_status": {"cuda": "measured_advisory", "cuda_residency": "measured_noisy_advisory",
                              "cpu_schedule": "measured_noisy_advisory", "pytorch": "placeholder_no_aa_data"},
            "pytorch": {"status": "placeholder", "reason": "torch was not installed (ModuleNotFoundError); no PyTorch A/A data exists"},
            "summary_count_definition": "over_5_percent counts ci_frac > 0.05, not abs(pct_diff) > 5",
            "summary_from_supplied_rows": summary, "thresholds": thresholds,
        }

    @staticmethod
    def load(path=OUTPUT):
        document = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=AaNoiseAdvisory.unique_object)
        if (not isinstance(document, dict) or type(document.get("schema_version")) is not int or
                document.get("schema_version") != 1 or
                document.get("kind") != "aa_noise_advisory" or
                document.get("active") is not False or document.get("gates_pass_fail") is not False):
            raise ValueError("expected an inactive A/A advisory document")
        AaNoiseAdvisory.validate_rows(document.get("thresholds"), AaNoiseAdvisory.PATHS)
        if document != AaNoiseAdvisory.generate():
            raise ValueError("advisory document differs from the pinned supplied run; regenerate it")
        return document

    @staticmethod
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate advisory JSON key: " + key)
            result[key] = value
        return result

    @staticmethod
    def lookup(document, family, case, metric, measurement="single_call"):
        return next((row for row in document["thresholds"]
                     if (row["family"], row["case"], row["metric"], row["measurement"]) ==
                     (family, case, metric, measurement)), None)

    @staticmethod
    def render(document):
        header = {key: value for key, value in document.items() if key != "thresholds"}
        prefix = json.dumps(header, indent=2, allow_nan=False)[:-2]
        rows = ["    " + json.dumps(row, allow_nan=False) for row in document["thresholds"]]
        return prefix + ',\n  "thresholds": [\n' + ",\n".join(rows) + "\n  ]\n}\n"

    @staticmethod
    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--source", type=Path, default=AaNoiseAdvisory.SOURCE)
        parser.add_argument("--output", type=Path, default=AaNoiseAdvisory.OUTPUT)
        parser.add_argument("--check", action="store_true")
        args = parser.parse_args()
        try:
            document = AaNoiseAdvisory.generate(args.source)
            rendered = AaNoiseAdvisory.render(document)
            if args.output.resolve() == args.source.resolve():
                raise ValueError("output must not overwrite the supplied source")
            if args.check:
                if args.output.read_text(encoding="utf-8") != rendered:
                    raise ValueError("advisory JSON is stale; regenerate from the supplied floors")
            else:
                args.output.write_bytes(rendered.encode("utf-8"))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"{'Verified' if args.check else 'Wrote'} {len(document['thresholds'])} inactive advisory floors: "
              f"{args.output}")
        return 0


if __name__ == "__main__":
    raise SystemExit(AaNoiseAdvisory.main())
