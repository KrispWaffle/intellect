"""Check read-only discovery of native compilers and CUDA devices."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    cli = str(args.cli.resolve())
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        # Discovery must not compile or execute a program, even with tracing enabled.
        env = dict(os.environ, PATH="", VIZ="1", VIZ_PATH=str(Path(directory, "unexpected.html")))

        def run(subject, format="csv"):
            result = subprocess.run([cli, "list", "--format", format, subject], cwd=directory,
                                    env=env, capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, (subject, result.stdout, result.stderr)
            assert not result.stderr, (subject, result.stderr)
            return result.stdout

        devices = list(csv.DictReader(io.StringIO(run("devices"))))
        cpu = [row for row in devices if row["device"] == "cpu"]
        assert {row["backend"] for row in cpu} == {"c", "llvm", "asm"}
        cuda = [row for row in devices if row["backend"] == "cuda"]
        assert cuda, "disabled or unavailable CUDA must be reported explicitly"
        for row in devices:
            assert row["status"] in {"compiler found", "device found", "unavailable"}
            assert row["details"]
            if row["status"] != "unavailable":
                assert "execution not probed" in row["details"]
            if row["status"] == "device found":
                assert re.fullmatch(r"cuda:\d+", row["device"])
                assert row["name"] and int(row["memory_bytes"]) > 0
        assert "Execution devices" in run("devices", "table")
        assert run("devices", "auto") == run("devices", "csv")
        assert not list(Path(directory).iterdir()), "listing must not create traces or artifacts"
    print("device discovery checks passed")


if __name__ == "__main__":
    main()
