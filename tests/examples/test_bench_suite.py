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

EVERY_DEVICE = [
    "compile.transformer-step",
    "kernels.attention-1024x8",
    "kernels.matmul-1024",
    "kernels.sum-8192x8192-axis1",
    "llm.gpt2-124m-decode",
    "llm.smollm2-360m-decode",
    "training.mnist-step",
    "training.transformer-step",
]
INVENTORY = {
    "cpu": EVERY_DEVICE,
    "cuda": EVERY_DEVICE,
    "nerve": EVERY_DEVICE,
    "webgpu": sorted([*EVERY_DEVICE, "diffusion.unet-step"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=sorted(INVENTORY))
    parser.add_argument("--require", action="store_true", help="fail instead of skipping an unavailable device")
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
        if result.returncode == 77 and not args.require:
            return 77
        assert result.returncode == 0, result.returncode
        [run] = (history / "runs").glob("*.json")
        results = json.loads(run.read_text())["results"]
        inventory = INVENTORY[args.device]
        assert sorted(r["name"] for r in results) == inventory, results
        assert all(r["device"] == args.device for r in results), results
        printed = sorted(line.split()[1] for line in result.stdout.splitlines())
        assert printed == inventory, result.stdout
        if "diffusion.unet-step" not in inventory:
            assert f"diffusion.cpp has no workload for {args.device}" in result.stderr, result.stderr
    return 0


if __name__ == "__main__":
    sys.exit(main())
