"""Check that intellect refuses a Dawn library whose dawn-release.json, which
scripts/fetch_dawn.py writes beside it, names another release than the one
intellect is built against. Needs the Dawn library INTELLECT_DAWN names."""
import argparse
import os
from pathlib import Path
import re
import shutil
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
    dawn = Path(os.environ.get("INTELLECT_DAWN", ""))
    if not dawn.name or not dawn.is_file():
        print("INTELLECT_DAWN names no Dawn library", file=sys.stderr)
        sys.exit(1 if args.require else 77)
    header = Path(__file__).resolve().parents[2] / "src" / "backends" / "webgpu" / "device.hpp"
    pinned = re.search(r'webgpu_dawn_release = "([^"]+)"', header.read_text(encoding="utf-8")).group(1)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dawn ", dir=args.scratch) as directory:
        library = Path(directory) / dawn.name
        shutil.copy2(dawn, library)
        manifest = library.parent / "dawn-release.json"

        def doctor():
            result = subprocess.run([args.cli, "--config", args.config, "doctor"],
                                    env=dict(os.environ, INTELLECT_DAWN=str(library)),
                                    capture_output=True, text=True, timeout=300)
            lines = [line for line in result.stdout.splitlines() if line.startswith("WebGPU")]
            assert len(lines) == 1, (result.stdout, result.stderr)
            return lines[0]

        for content, names in [('{"release": "v20250101.000000"}', "Dawn v20250101.000000"),
                               ("not json", "no release"),
                               ('{"commit": "67d4d6e"}', "no release")]:
            manifest.write_text(content, encoding="utf-8")
            line = doctor()
            assert f"names {names}, but intellect needs {pinned}" in line, line
        manifest.write_text(f'{{"release": "{pinned}"}}', encoding="utf-8")
        assert "found at" in doctor(), "the pinned release loads"
        manifest.unlink()
        assert "found at" in doctor(), "a library without dawn-release.json loads"
    print("dawn release checks passed")


if __name__ == "__main__":
    main()
