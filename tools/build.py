#!/usr/bin/env python3
"""Compatibility commands backed by CMake and CTest.

    python tools/build.py build
    python tools/build.py test --require-llvm
    python tools/build.py clean

For direct CMake usage, see README.md. No compiler source list lives here.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKER = ".intellect-build"
PROTECTED = ["src", "tools", "tests", "cmake", ".git"]
OWN_OUTPUTS = {MARKER, "obj", "test-artifacts", "intellect", "intellect.exe",
               "intellect_tests", "intellect_tests.exe"}


class Failure(Exception):
    pass


def resolve_build_dir(value, root=ROOT):
    """Validate a --build-dir value without touching the filesystem."""
    root = Path(root).resolve()
    path = Path(value)
    path = (path if path.is_absolute() else root / path).resolve()
    if path == root or root not in path.parents:
        raise Failure(f"--build-dir must be a subdirectory of {root}, got {path}")
    for name in PROTECTED:
        guarded = root / name
        if path == guarded or guarded in path.parents:
            raise Failure(f"--build-dir must not be inside {name}/, got {path}")
    if path.exists() and not path.is_dir():
        raise Failure(f"--build-dir {path} exists and is not a directory")
    return path


def owned(path):
    return (path / MARKER).is_file()


def claim_build_dir(path):
    """Create or adopt a build directory; refuse one holding anything else."""
    if path.is_dir() and not owned(path):
        foreign = sorted(p.name for p in path.iterdir() if p.name not in OWN_OUTPUTS)
        if foreign:
            raise Failure(f"refusing to use {path}: it is not empty and has no {MARKER} "
                          f"marker (found {', '.join(foreign[:5])})")
    path.mkdir(parents=True, exist_ok=True)
    (path / MARKER).write_text("created by intellect CMake wrapper; safe to delete\n")


def remove_build_dir(path):
    if not path.exists():
        return False
    if not owned(path):
        raise Failure(f"refusing to delete {path}: it has no {MARKER} marker")
    shutil.rmtree(path)
    return True


def run(command):
    command = [str(part) for part in command]
    print("$ " + subprocess.list2cmdline(command), flush=True)
    try:
        result = subprocess.run(command, cwd=ROOT)
    except OSError as error:
        raise Failure(str(error)) from error
    if result.returncode:
        raise Failure(f"{command[0]} exited with code {result.returncode}")


def tool(name):
    found = shutil.which(name)
    if not found:
        raise Failure(f"{name} not found; install CMake and add its bin directory to PATH")
    return found


def configure(args):
    out = resolve_build_dir(args.build_dir)
    claim_build_dir(out)
    command = [tool("cmake"), "-S", ROOT, "-B", out,
               f"-DCMAKE_BUILD_TYPE={args.config}", "-DBUILD_TESTING=ON"]
    if args.generator:
        command += ["-G", args.generator]
    for value, variable in [(args.cxx, "CMAKE_CXX_COMPILER"),
                            (args.cc, "INTELLECT_TEST_CC"),
                            (args.clang, "INTELLECT_CLANG")]:
        if value:
            resolved = shutil.which(value) or str(Path(value).resolve())
            command.append(f"-D{variable}={resolved}")
    if args.require_llvm:
        command.append("-DINTELLECT_REQUIRE_LLVM=ON")
    run(command)
    return out


def build(args):
    out = configure(args)
    command = [tool("cmake"), "--build", out, "--config", args.config, "--parallel"]
    if args.jobs:
        command.append(str(args.jobs))
    run(command)
    return out


def test(args):
    out = build(args)
    run([tool("ctest"), "--test-dir", out, "-C", args.config,
         "--output-on-failure", "--no-tests=error", "--parallel", str(args.jobs or 4)])


def clean(args):
    out = resolve_build_dir(args.build_dir)
    if remove_build_dir(out):
        print(f"removed {out.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "test", "clean"])
    parser.add_argument("--build-dir", default="build/cmake",
                        help="owned build directory inside the project (default: build/cmake)")
    parser.add_argument("--config", default="Debug",
                        choices=["Debug", "Release", "RelWithDebInfo", "MinSizeRel"])
    parser.add_argument("--generator", "-G", help="CMake generator, selected on first configure")
    parser.add_argument("--jobs", "-j", type=int, help="parallel build/test jobs")
    parser.add_argument("--cxx", help="CMake C++ compiler (use a compatible generator)")
    parser.add_argument("--cc", help="GCC-compatible compiler for generated C/assembly tests")
    parser.add_argument("--clang", help="Clang 15+ executable for generated LLVM IR")
    parser.add_argument("--require-llvm", action="store_true",
                        help="require LLVM execution coverage; persisted in the CMake cache")
    args = parser.parse_args()
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        {"build": build, "test": test, "clean": clean}[args.command](args)
    except Failure as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
