"""Install the CLI, move the installed tree, and run a program from it."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmake", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        root = Path(directory)
        subprocess.run([args.cmake, "--install", args.build_dir, "--config", args.config,
                        "--prefix", str(root / "prefix")], check=True, capture_output=True, timeout=300)
        moved = root / "moved prefix"
        shutil.move(root / "prefix", moved)
        cli = moved / "bin" / ("intellect.exe" if os.name == "nt" else "intellect")
        program = root / "main.cpp"
        program.write_text('#include "intellect.hpp"\n#include <iostream>\nint main() {\n'
                           '  auto kernel = Kernel::compile(tensor({3}, {1, 2, 3}) * tensor(2.0f), Device::cpu());\n'
                           '  for (float value : kernel.run()) std::cout << value << " ";\n'
                           '  std::cout << "\\n";\n}\n')
        environment = dict(os.environ, VIZ="0")
        if os.name == "nt":
            environment = {key: value for key, value in environment.items()
                           if key.upper() not in ("INCLUDE", "LIB", "LIBPATH")}
        base = [str(cli), "--cache-dir", str(root / "cache")]
        doctor = subprocess.run([str(cli), "doctor", "--cache-dir", str(root / "cache")], cwd=root,
                                env=environment, capture_output=True, text=True, timeout=180)
        assert doctor.returncode == 0 and str(moved) in doctor.stdout, doctor
        for expected in ("cache miss", "cache hit"):
            result = subprocess.run([*base, "--verbose", str(program)], cwd=root, env=environment,
                                    capture_output=True, text=True, timeout=300)
            assert result.returncode == 0 and result.stdout.split() == ["2", "4", "6"], result
            assert expected in result.stderr, result.stderr
    print("installed CLI checks passed")


if __name__ == "__main__":
    main()
