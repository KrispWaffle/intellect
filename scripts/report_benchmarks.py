#!/usr/bin/env python3
"""Validate local benchmark captures and report timings without speed thresholds."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark_checks", ROOT / "tests/examples/test_cuda_bench.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)

METRICS = {"cpu": ("call_ms", "compile_wall_ms"), "cuda": ("gpu_ms", "wall_ms", "compile_wall_ms")}
SETTINGS = ("schema_version", "suite", "seed", "warmups", "samples", "batch_ms", "max_batch_calls",
            "backends", "schedules", "mode", "device", "optimize", "dtype", "timing_scope",
            "input_generator", "verify_corpus")
IDENTITY = ("device", "case", "backend", "schedule", "mode", "metric")
FIELDS = (*IDENTITY, "current_ms", "baseline_ms", "change_percent", "status", "source_changed",
          "stages", "baseline_stages", "scratch_bytes", "baseline_scratch_bytes")


def read_json(path):
    # Windows PowerShell 5.1 writes a BOM with -Encoding UTF8.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def signature(machine, manifest, config, device):
    provenance = manifest["build_provenance"]
    result = {
        "machine": machine,
        "settings": {key: config.get(key) for key in SETTINGS},
        "compiler": {key: provenance["compiler"][key] for key in ("id", "version", "sha256")},
        "build": {"configuration": provenance["configuration"], "generator": provenance["generator"],
                  "flags": {k: v for k, v in manifest["cmake_cache"].items() if k.startswith("CMAKE_CXX_FLAGS")}},
    }
    if device == "cpu":
        jit = manifest["jit"]
        result["jit"] = {"flags": jit["flags"], "compilers": {
            name: {k: compiler[k] for k in ("version", "sha256")} for name, compiler in jit["compilers"].items()}}
    else:
        cuda = manifest["cuda"]
        result["cuda"] = {key: cuda[key] for key in
                          ("uuid", "compute_capability", "driver_api", "nvrtc_version", "nvrtc_flags")}
        result["cuda"]["nvrtc_sha256"] = cuda["nvrtc_library"]["sha256"]
        result["cuda"]["driver"] = manifest["nvidia_smi"]
        result["cuda"]["environment"] = {k: v for k, v in manifest["cuda_environment"].items()
                                          if k != "CUDA_CACHE_PATH"}
    return result


def load_capture(root, device, machine):
    directory = root / device
    validator = checks.validate_cpu if device == "cpu" else checks.validate
    validator(directory / "results", require_manifest=True)
    manifest = read_json(directory / "capture.json")
    for key in ("sources_unchanged_during_run", "binary_unchanged_during_run", "build_unchanged_during_run"):
        if manifest[key] is not True:
            raise ValueError(f"{directory}: {key} is not true")
    if device == "cpu" and manifest["jit_unchanged_during_run"] is not True:
        raise ValueError(f"{directory}: JIT compiler changed during capture")
    config = read_json(directory / "results/config.json")
    cases = {case["name"]: case for case in config["cases"]}
    rows = {}
    for row in checks.read_csv(directory / "results/summary.csv"):
        backend = row["backend"] if device == "cpu" else "cuda"
        schedule = row["schedule"] if device == "cpu" else row["path"]
        plan = cases[row["case"]]["plans"]
        plan = plan[backend][schedule] if device == "cpu" else plan[schedule]
        shape = (row["seed"], row["input_shapes"], row["output_shape"])
        source = manifest["artifact_hashes"]["results/" + plan["source_file"]]["sha256"]
        for metric in METRICS[device]:
            key = (device, row["case"], backend, schedule, row.get("mode", "call"), metric)
            rows[key] = {"ms": float(row[metric]), "shape": shape, "source": source,
                         "stages": int(row["stage_count" if device == "cpu" else "launch_count"]),
                         "scratch_bytes": int(row["logical_scratch_bytes"])}
    return {"rows": rows, "signature": signature(machine, manifest, config, device),
            "commit": manifest["git_head"], "dirty": bool(manifest["git_status"].strip()),
            "suite": config["suite"], "samples": config["samples"]}


def load_run(root):
    machine = read_json(root / "machine.json")
    if machine["schema_version"] != 1 or not machine["cpu"] or not machine["runner"]:
        raise ValueError("missing machine identity")
    return {device: load_capture(root, device, machine) for device in METRICS}


def compare(current, baseline=None):
    """Return every measurement, including added/removed rows and incompatible baselines."""
    output, notes = [], []
    for device, capture in current.items():
        old_capture = baseline[device] if baseline else None
        old_rows = old_capture["rows"] if old_capture else {}
        differences = [key for key, value in capture["signature"].items()
                       if old_capture and old_capture["signature"].get(key) != value]
        if differences:
            notes.append(f"{device}: comparison withheld because {', '.join(differences)} changed.")
        for key in sorted(capture["rows"].keys() | old_rows.keys()):
            now, old = capture["rows"].get(key), old_rows.get(key)
            status = "measured" if not baseline else "removed" if not now else "added" if not old else "compared"
            if now and old and (differences or now["shape"] != old["shape"]):
                status = "incompatible"
            if status == "compared" and old["ms"] == 0:
                status = "zero baseline"
            output.append({**dict(zip(IDENTITY, key)), "status": status,
                           "current_ms": now["ms"] if now else "", "baseline_ms": old["ms"] if old else "",
                           "change_percent": (now["ms"] / old["ms"] - 1) * 100 if status == "compared" else "",
                           "source_changed": now["source"] != old["source"] if now and old else "",
                           "stages": now["stages"] if now else "", "baseline_stages": old["stages"] if old else "",
                           "scratch_bytes": now["scratch_bytes"] if now else "",
                           "baseline_scratch_bytes": old["scratch_bytes"] if old else ""})
    return output, notes


def cell(value):
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "\\|").replace("\n", " ")


def summary(current, baseline, rows, notes):
    lines = ["# Local benchmarks", "", "Correctness, capture integrity and plan checks passed for CPU and CUDA.", ""]
    for device, capture in current.items():
        line = f"- {device.upper()}: `{capture['commit'][:12]}`, {capture['suite']}, {capture['samples']} samples"
        if capture["dirty"]:
            line += ", working tree has uncommitted changes"
        if baseline:
            line += f"; baseline `{baseline[device]['commit'][:12]}`"
            if baseline[device]["dirty"]:
                line += " has uncommitted changes"
        lines.append(line + ".")
    lines += ["", "CPU call time includes validation and scratch allocation. CUDA GPU time excludes transfers;",
              "CUDA wall time includes transfers and allocation. Compile time is a separate single observation.",
              "Timing changes are informational. Positive changes mean slower. Clocks and CPU affinity are not pinned.", ""]
    lines += [cell(note) for note in notes]
    if baseline:
        changed = {tuple(row[k] for k in IDENTITY[:-1]) for row in rows if row["source_changed"] is True}
        lines += ["", f"Generated source changed in {len(changed)} configurations. Inspect saved sources and plans.",
                  f"Added measurements: {sum(r['status'] == 'added' for r in rows)}; "
                  f"removed: {sum(r['status'] == 'removed' for r in rows)}; "
                  f"incompatible: {sum(r['status'] == 'incompatible' for r in rows)}."]
    else:
        lines += ["No baseline selected. Use this workflow's run ID as a baseline for a later run."]
    for device in METRICS:
        selected = [row for row in rows if row["device"] == device and row["metric"] != "compile_wall_ms"
                    and row["current_ms"] != ""]
        comparable = [row for row in selected if row["status"] == "compared"]
        display = sorted(comparable, key=lambda r: abs(r["change_percent"]), reverse=True) if comparable else \
            sorted(selected, key=lambda r: r["current_ms"], reverse=True)
        lines += ["", f"## {device.upper()} {'largest timing changes' if comparable else 'longest calls'}",
                  "", f"Showing up to 20 of {len(display)} measurements. Full results are in `measurements.csv`.", "",
                  "| Case | Backend / schedule / mode | Metric | Current ms | Baseline ms | Change |",
                  "| --- | --- | --- | ---: | ---: | ---: |"]
        for row in display[:20]:
            previous = f"{row['baseline_ms']:.6f}" if row["baseline_ms"] != "" else "-"
            delta = f"{row['change_percent']:+.1f}%" if row["status"] == "compared" else cell(row["status"])
            variant = " / ".join(cell(row[k]) for k in ("backend", "schedule", "mode"))
            lines.append(f"| {cell(row['case'])} | {variant} | {cell(row['metric'])} | "
                         f"{row['current_ms']:.6f} | {previous} | {delta} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    current = load_run(args.capture)
    baseline = load_run(args.baseline) if args.baseline else None
    rows, notes = compare(current, baseline)
    with (args.capture / "measurements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (args.capture / "summary.md").write_text(summary(current, baseline, rows, notes), encoding="utf-8")
    print(f"Validated CPU and CUDA captures; wrote {len(rows)} measurements and summary.md")


if __name__ == "__main__":
    main()
