"""Capture resident CUDA stages and benchmark a tuned kernel only once."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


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

        def run(*tail, code=0):
            result = subprocess.run([*prefix, *map(str, tail)], cwd=root,
                                    env=dict(os.environ, VIZ="0"), capture_output=True,
                                    text=True, timeout=180)
            if result.returncode == 77 and not args.require:
                print(result.stderr, file=sys.stderr)
                sys.exit(77)
            assert result.returncode == code, (tail, result.returncode, result.stdout, result.stderr)
            return result

        resident = fixture / "source_capture_resident.cpp"
        assert "resident training ok" in run(resident, "cuda").stdout
        emitted = run("emit", resident, "cuda")
        assert "resident training ok" in emitted.stderr, emitted.stderr
        planned = int(re.search(r"planned stages (\d+)", emitted.stderr)[1])
        captured = re.findall(r"// Captured kernel \d+: (\w+)", emitted.stdout)
        assert planned > 0 and captured == [f"kernel_stage_{i}" for i in range(planned)], emitted.stdout
        assert "__global__" in emitted.stdout
        refused = run("bench", resident, "cuda", code=1)
        assert "does not support CUDA Program execution" in refused.stderr and not refused.stdout

        tuned = fixture / "source_capture_cuda.cpp"
        assert "CUDA replays 2" in run(tuned).stdout
        measured = run("bench", "--warmups", "1", "--samples", "2", tuned)
        rows = list(csv.DictReader(io.StringIO(measured.stdout)))
        assert len(rows) == 1, rows
        assert rows[0]["kernel"] == "tuned_capture" and rows[0]["backend"] == "cuda", rows
        assert rows[0]["samples"] == "2", rows
        assert "CUDA replays 5" in measured.stderr, measured.stderr

        paths = fixture / "source_capture_cuda_paths.cpp"
        for mode, diagnostic in (("batched", "run_batched_into()"),
                                 ("device", "run_device()"),
                                 ("empty", "CUDA Program execution")):
            verified = mode + " output verified"
            assert verified in run(paths, mode).stdout
            emitted = run("emit", paths, mode)
            assert verified in emitted.stderr and emitted.stdout.count("// Captured kernel") == 1
            refused = run("bench", "--warmups", "0", "--samples", "1", paths, mode, code=1)
            assert "does not support " + diagnostic in refused.stderr and not refused.stdout
    print("CUDA source capture checks passed")


if __name__ == "__main__":
    main()
