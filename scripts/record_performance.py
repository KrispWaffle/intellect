#!/usr/bin/env python3
"""Record CPU matmul throughput and the representative CUDA benchmark suite."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def command(args, timeout=600):
    return subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    paths = [ROOT / "CMakeLists.txt"]
    # tests/ holds the host references and numeric corpus the benchmarks compile.
    for directory in ("src", "examples", "cmake", "tests"):
        paths += [p for p in (ROOT / directory).rglob("*")
                  if p.suffix in (".cpp", ".hpp", ".cmake", ".txt")]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finish_capture(manifest):
    current = sources()
    manifest["changed_sources_during_run"] = sorted(
        key for key in set(current) | set(manifest["source_sha256"])
        if current.get(key) != manifest["source_sha256"].get(key))
    manifest["sources_unchanged_during_run"] = not manifest["changed_sources_during_run"]
    manifest["binaries_unchanged_during_run"] = all(
        digest(Path(value["path"])) == value["sha256"]
        for value in manifest["binaries"].values())
    if not manifest["binaries_unchanged_during_run"]:
        raise RuntimeError("benchmark executables changed during capture; rerun")
    if not manifest["sources_unchanged_during_run"]:
        manifest["source_warning"] = (
            "Sources changed during capture. Measurements belong to the recorded unchanged "
            "executables, not the source tree at completion.")
        print(manifest["source_warning"], flush=True)
    manifest["complete"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--reports", type=int, default=3)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    args = parser.parse_args()
    if args.reports < 1 or not 1 <= args.samples <= 1000 or args.threads < 1:
        parser.error("reports/threads must be positive; samples must be in 1..1000")
    if any(not 1 <= n <= 46340 for n in args.sizes):
        parser.error("sizes must be in 1..46340")
    binaries = {}
    for name in ("matmul_bench", "matmul_bench_aot", "cuda_bench"):
        path = args.bin_dir.resolve() / (name + (".exe" if os.name == "nt" else ""))
        if not path.is_file():
            parser.error(f"missing executable: {path}")
        binaries[name] = path
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    initial_sources = sources()
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "logical_processors": os.cpu_count(),
        "git_head": command(["git", "rev-parse", "HEAD"]).stdout.strip(),
        "git_status": command(["git", "status", "--short"]).stdout,
        "source_sha256": initial_sources,
        "binaries": {k: {"path": str(v), "sha256": digest(v)} for k, v in binaries.items()},
        "commands": [], "complete": False,
        "method": "Sequential runs. CPU: median of completed-work GFLOP/s reports; "
                  "CUDA: 3 warmups, median of per-call samples, reuse buffers, "
                  "forward/reverse schedule order. Strict float32; compilation excluded.",
    }
    for label, cmd in (
        ("gpu", ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        ("nvcc", ["nvcc", "--version"]),
    ):
        try:
            result = command(cmd)
            manifest[label] = result.stdout + result.stderr
        except OSError as e:
            manifest[label] = str(e)
    if os.name == "nt":
        manifest["cpu"] = command(["powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json"]).stdout
    for parent in args.bin_dir.resolve().parents:
        cache = parent / "CMakeCache.txt"
        if cache.is_file():
            manifest["cmake_cache"] = cache.read_text(encoding="utf-8")
            break

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def run(label, cmd):
        print(label, flush=True)
        manifest["commands"].append([str(a) for a in cmd])
        save()
        result = command(cmd)
        (out / f"{label}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{label} exited {result.returncode}; see its log")
        return result.stdout

    save()
    cpu_rows, summary = [], []
    try:
        run("cuda-self-test", [binaries["cuda_bench"], "--self-test"])
        aot_help = run("aot-help", [binaries["matmul_bench_aot"], "--help"])
        aot_size = int(re.search(r"Size fixed at build time: (\d+)", aot_help)[1])
        for backend in ("jit", "aot"):
            for size in (args.sizes if backend == "jit" else [aot_size]):
                for threads in dict.fromkeys([1, args.threads]):
                    exe = binaries["matmul_bench" if backend == "jit" else "matmul_bench_aot"]
                    text = run(f"cpu-{backend}-{size}-{threads}",
                               [exe, "--size", size, "--threads", threads, "--reports", args.reports])
                    rates = [float(x) for x in re.findall(r"([\d.]+) GFLOP/s", text)]
                    if len(rates) != args.reports or "Warm-up verified" not in text:
                        raise RuntimeError("missing CPU timing or correctness results")
                    if any(rate <= 0 for rate in rates):
                        raise RuntimeError("CPU reporting interval has no completed work; use smaller --sizes")
                    cpu_rows.extend(dict(backend=backend, size=size, threads=threads,
                                         sample=i, gflops=value) for i, value in enumerate(rates))
                    summary.append(dict(backend=backend, case=f"matmul-{size}x{size}x{size}",
                                        threads=threads, schedule="baseline", order="cpu",
                                        end_to_end_gflops=statistics.median(rates), gpu_gflops="",
                                        wall_ms="", gpu_ms=""))
                    write_csv(out / "cpu-samples.csv", cpu_rows)
        spec = importlib.util.spec_from_file_location("cuda_checks", ROOT / "tests/examples/test_cuda_bench.py")
        checks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checks)
        for order, schedules in (("forward", "baseline,default"), ("reverse", "default,baseline")):
            capture = out / f"cuda-{order}"
            run(f"cuda-{order}", [binaries["cuda_bench"], "--require", "--mode", "reuse",
                "--schedule", schedules, "--warmups", 3, "--samples", args.samples,
                "--output-dir", capture])
            checks.validate(capture)
            with (capture / "summary.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    match = re.fullmatch(r"matmul-(\d+)x(\d+)x(\d+)", row["case"])
                    if not match:
                        continue
                    operations = 2
                    for dimension in match.groups():
                        operations *= int(dimension)
                    wall, gpu = float(row["wall_ms"]), float(row["gpu_ms"])
                    summary.append(dict(backend="cuda", case=row["case"], threads="",
                                        schedule=row["path"], order=order,
                                        end_to_end_gflops=operations / wall / 1e6,
                                        gpu_gflops=operations / gpu / 1e6 if gpu else "",
                                        wall_ms=wall, gpu_ms=gpu))
        write_csv(out / "matmul-summary.csv", summary)
        finish_capture(manifest)
        print(f"Saved validated results to {out}", flush=True)
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    main()
