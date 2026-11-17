"""Run the real benchmarks/suite on one device through `intellect bench --suite`
and require every workload in the suite's inventory to pass and be recorded."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")

INVENTORY = [
    "kernels.attention-1024x8",
    "kernels.matmul-1024",
    "kernels.sum-8192x8192-axis1",
    "training.mnist-step",
    "training.transformer-step",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        root = Path(directory)
        lines = [line for line in args.config.read_text().splitlines() if not line.startswith("build_type =")]
        config = root / "intellect.toml"
        config.write_text('build_type = "Debug"\n' + "\n".join(lines) + "\n")
        history = root / "history"
        result = subprocess.run(
            [args.cli, "bench", "--suite", "--config", str(config), "--cache-dir", str(root / "cache"),
             "--device", args.device, str(args.suite)],
            env=dict(os.environ, VIZ="0", INTELLECT_BENCH_HISTORY=str(history)),
            capture_output=True, text=True, timeout=840)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        if result.returncode == 77:
            return 77
        assert result.returncode == 0, result.returncode
        [run] = (history / "runs").glob("*.json")
        results = json.loads(run.read_text())["results"]
        assert sorted(r["name"] for r in results) == INVENTORY, results
        assert all(r["device"] == args.device for r in results), results
        printed = sorted(line.split()[1] for line in result.stdout.splitlines())
        assert printed == INVENTORY, result.stdout
    return 0


if __name__ == "__main__":
    sys.exit(main())
