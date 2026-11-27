"""Capture resident CUDA stages and benchmark a graph-replayed kernel only once."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--require", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        root = Path(directory)
        fixture = Path(__file__).resolve().parent
        prefix = [args.cli, "--config", args.config, "--cache-dir", str(root / "cache")]

        def run(*tail, code=0, may_skip=False, env=None):
            result = subprocess.run([*prefix, *map(str, tail)], cwd=root,
                                    env=dict(os.environ, VIZ="0", **(env or {})), capture_output=True,
                                    text=True, timeout=180)
            if may_skip and result.returncode == 77 and not args.require:
                print(result.stderr, file=sys.stderr)
                sys.exit(77)
            assert result.returncode == code, (tail, result.returncode, result.stdout, result.stderr)
            return result

        resident = fixture / "source_capture_resident.cpp"
        assert "resident training ok" in run(resident, "cuda", may_skip=True).stdout
        emitted = run("emit", resident, "cuda")
        assert "resident training ok" in emitted.stderr, emitted.stderr
        planned = int(re.search(r"planned stages (\d+)", emitted.stderr)[1])
        captured = re.findall(r"// Captured kernel \d+: (\w+)", emitted.stdout)
        assert planned > 0 and len(captured) == planned and all(
            re.fullmatch(rf"kernel_stage_{i}_[a-z_]+_(scalar|\d+(x\d+)*)", name)
            for i, name in enumerate(captured)), emitted.stdout
        assert "__global__" in emitted.stdout
        inspected = run("inspect", resident, "cuda")
        inventory = list(csv.DictReader(io.StringIO(inspected.stdout)))
        assert [r["kernel"] for r in inventory] == captured, inventory
        assert "resident CUDA replays 3" in inspected.stderr, inspected.stderr
        profiled = run("profile", resident, "cuda")
        assert "resident training ok" in profiled.stderr and "resident CUDA replays 3" in profiled.stderr, profiled.stderr
        profile = list(csv.DictReader(io.StringIO(profiled.stdout)))
        assert {r["kind"] for r in profile} == {"program", "function", "resident"}, profile
        assert all(r["calls"] == "3" and r["failures"] == "0" for r in profile), profile
        assert all(r["kernel_id"] == inventory[0]["kernel_id"] for r in profile), profile
        refused = run("bench", resident, "cuda", code=1)
        assert "does not support CUDA Program execution" in refused.stderr and not refused.stdout

        timed_inventory = list(csv.DictReader(io.StringIO(run("inspect", resident, "cuda-timed").stdout)))
        assert [r["kernel"] for r in timed_inventory] == captured, timed_inventory
        trace_path = root / "timed trace.json"
        profiled = run("profile", "--viz", resident, "cuda-timed", env={"VIZ_PATH": str(trace_path)})
        assert "resident CUDA stage times" in profiled.stderr, profiled.stderr
        profile = list(csv.DictReader(io.StringIO(profiled.stdout)))
        program = [r for r in profile if r["kind"] == "program"]
        stages = [r for r in profile if r["kind"] == "stage"]
        assert len(program) == 1 and program[0]["calls"] == "3", profile
        assert [(r["kernel_id"], r["kernel"]) for r in stages] == [
            (r["kernel_id"], r["kernel"]) for r in timed_inventory], profile
        assert all(r["backend"] == "cuda" and r["calls"] == program[0]["calls"] and r["failures"] == "0"
                   and float(r["min_ms"]) > 0 for r in stages), stages
        assert sum(float(r["total_ms"]) for r in stages) <= float(program[0]["total_ms"]), profile
        trace = json.loads(trace_path.read_text())
        traced_stages = {r["id"] for r in trace["profile"] if r["kind"] == "stage" and r["backend"] == "cuda"}
        assert traced_stages == {int(r["kernel_id"]) for r in stages}, trace["profile"]
        assert traced_stages <= {i for kernel in trace["kernels"] for i in kernel.get("compiled_ids", [])}, \
            "the viewer opens each GPU stage row's stage"

        step = fixture / "source_capture_step.cpp"
        profiled = run("profile", step, "cuda")
        assert "host training ok" in profiled.stderr, profiled.stderr
        profile = {r["kind"]: r for r in csv.DictReader(io.StringIO(profiled.stdout))}
        assert set(profile) == {"program", "function", "step"}, profile
        assert all(r["calls"] == "3" and r["failures"] == "0" for r in profile.values()), profile
        assert float(profile["step"]["total_ms"]) >= float(profile["function"]["total_ms"]) >=             float(profile["program"]["total_ms"]), profile
        refused = run("bench", step, "cuda", code=1)
        assert "does not support CUDA Program execution" in refused.stderr and not refused.stdout

        function = fixture / "source_capture_function.cpp"
        profiled = run("profile", function)
        assert "function calls verified" in profiled.stderr, profiled.stderr
        profile = {r["kind"]: r for r in csv.DictReader(io.StringIO(profiled.stdout))}
        assert set(profile) == {"function", "program"}, profile
        call_line = function.read_text().splitlines().index("    auto out = f({x});") + 1
        for row in profile.values():
            assert row["calls"] == "5" and row["failures"] == "0", row
            assert row["kernel_id"] == "1" and row["kernel"] == "stage 1", row
            assert row["source"].endswith(f"source_capture_function.cpp:{call_line}"), row
        assert float(profile["function"]["total_ms"]) >= float(profile["program"]["total_ms"]), profile
        assert "\nFunctions\n" in run("profile", "--format", "table", function).stdout

        graphed = fixture / "source_capture_cuda.cpp"
        assert "CUDA replays 2" in run(graphed).stdout
        inspected = list(csv.DictReader(io.StringIO(run("inspect", graphed).stdout)))
        assert len(inspected) == 1 and inspected[0]["kernel_id"] == "1", inspected
        profiled = run("profile", graphed)
        assert "CUDA replays 2" in profiled.stderr, profiled.stderr
        profile = list(csv.DictReader(io.StringIO(profiled.stdout)))
        assert len(profile) == 1 and profile[0]["calls"] == "2" and profile[0]["kernel_id"] == "1", profile
        assert profile[0]["kernel"] == inspected[0]["kernel"], profile
        assert run("emit", "--kernel", "1", graphed).stdout.count("// Captured kernel") == 1
        measured = run("bench", "--warmups", "1", "--samples", "2", graphed)
        rows = list(csv.DictReader(io.StringIO(measured.stdout)))
        assert len(rows) == 1, rows
        assert rows[0]["kernel"] == "graph_capture" and rows[0]["backend"] == "cuda", rows
        assert rows[0]["samples"] == "2", rows
        assert "CUDA replays 5" in measured.stderr, measured.stderr

        paths = fixture / "source_capture_cuda_paths.cpp"
        for mode in ("batched-rejected", "batched-recovered", "batched-over-limit",
                     "batched-invalid-options", "device-rejected", "device-recovered"):
            profiled = run("profile", paths, mode)
            profile = list(csv.DictReader(io.StringIO(profiled.stdout)))
            rejection = "device output rejection verified" if mode.startswith("device-") else "batch rejection verified"
            assert rejection in profiled.stderr, profiled.stderr
            assert len(profile) == 1, profile
            row = profile[0]
            assert row["kind"] == "kernel" and row["kernel_id"] == "1", row
            assert row["backend"] == "cuda" and row["failures"] == "1", row
            recovered = mode.endswith("recovered")
            assert row["calls"] == ("1" if recovered else "0"), row
            if recovered:
                assert mode + " output verified" in profiled.stderr, profiled.stderr
                assert all(float(row[key]) >= 0 for key in ("total_ms", "mean_ms", "min_ms", "max_ms")), row
            else:
                assert all(row[key] == "" for key in ("total_ms", "mean_ms", "min_ms", "max_ms")), row
        for mode, diagnostic in (("batched", "run_batched_into()"),
                                 ("device", "run_device()"),
                                 ("empty", "CUDA Program execution")):
            verified = mode + " output verified"
            assert verified in run(paths, mode).stdout
            emitted = run("emit", paths, mode)
            assert verified in emitted.stderr and emitted.stdout.count("// Captured kernel") == 1
            profiled = run("profile", paths, mode)
            profile = list(csv.DictReader(io.StringIO(profiled.stdout)))
            assert verified in profiled.stderr and len(profile) == 1, (profile, profiled.stderr)
            assert profile[0]["kind"] == "kernel" and profile[0]["calls"] == "1" and profile[0]["failures"] == "0", profile
            refused = run("bench", "--warmups", "0", "--samples", "1", paths, mode, code=1)
            assert "does not support " + diagnostic in refused.stderr and not refused.stdout
    print("CUDA source capture checks passed")


if __name__ == "__main__":
    main()
