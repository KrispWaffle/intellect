#!/usr/bin/env python3
"""Check the CLI's CUDA and device options on top of the Kernel execution API."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from run_tests import sanitizer_report  # noqa: E402

NEURON = "0.85 0.3 -1.65"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', required=True)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--scratch', required=True)
    parser.add_argument('--cuda', required=True, choices=['0', '1'])
    parser.add_argument('--default-cc', action='store_true')
    args = parser.parse_args()
    scratch = Path(args.scratch).resolve()
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    passed, failed = [], []

    def expect(name, argv, code, stdout_has=None, stderr_has=None, stdout_empty=False, cwd=scratch):
        # Each directory's own temporary directory, the JIT's default work root.
        temporary = cwd / "tmp"
        temporary.mkdir(exist_ok=True)
        env = {**os.environ, "TMPDIR": str(temporary), "TMP": str(temporary), "TEMP": str(temporary)}
        r = subprocess.run([args.cli, *argv], cwd=cwd, env=env, capture_output=True, text=True, timeout=60)
        problems = []
        if r.returncode != code:
            problems.append(f"exit {r.returncode}, expected {code}")
        if stdout_has and stdout_has not in r.stdout:
            problems.append(f"stdout lacks {stdout_has!r}")
        if stderr_has and stderr_has not in r.stderr:
            problems.append(f"stderr lacks {stderr_has!r}")
        if stdout_empty and r.stdout:
            problems.append("stdout is not empty")
        diagnostic = sanitizer_report(r.stderr, r.stdout)
        if diagnostic:
            problems.append(f"sanitizer report: {diagnostic}")
        if problems:
            failed.append(f"{name}: {'; '.join(problems)}\n  stderr: {r.stderr.strip()}")
        else:
            passed.append(name)
        return r

    def no_native_work(name, directory):
        jit = directory / "tmp"
        if any(jit.iterdir()) or (directory / ".intellect-jit").exists():
            failed.append(f"{name}: left native work in {jit}")
        else:
            passed.append(f"{name}: no native work")

    expect("--emit cuda source", ["--emit", "cuda"], 0, stdout_has="__global__")
    expect("--emit cuda bindings", ["--emit", "cuda", "--bindings"], 0,
           stdout_has="__global__", stderr_has="arg0 input x")
    device_usage = "--device requires --emit cuda --run"
    expect("--device without --run", ["--device", "0"], 2, stderr_has=device_usage)
    expect("--device with cuda source", ["--emit", "cuda", "--device", "0"], 2, stderr_has=device_usage)
    expect("--device with native --run", ["--run", "--device", "0"], 2, stderr_has=device_usage)
    expect("missing --device value", ["--emit", "cuda", "--run", "--device"], 2, stderr_has="needs a value")
    for value in ["-1", "1x", "99999999999", "", " 1"]:
        expect(f"--device {value!r}", ["--emit", "cuda", "--run", "--device", value], 2,
               stderr_has="nonnegative integer")
    for option in ["--compiler", "--work-root"]:
        expect(f"cuda --run {option}", ["--emit", "cuda", "--run", option, str(scratch / "x")], 2,
               stderr_has="apply only to native execution")

    foreign = "sysv" if os.name == 'nt' else "windows"
    expect("foreign ASM source", ["--emit", "asm", "--abi", foreign], 0, stdout_has="kernel")
    native = ["--compiler", args.cc, "--work-root", str(scratch / "work")]
    expect("foreign ASM --run", ["--emit", "asm", "--abi", foreign, "--run", *native], 1,
           stderr_has="error:", stdout_empty=True)
    expect("named native --run", ["--run", "--name", "custom_entry", "--no-opt", *native], 0,
           stdout_has=NEURON)

    if args.cuda == '0':
        for argv in (["--emit", "cuda", "--run"], ["--emit", "cuda", "--run", "--device", "3"]):
            cwd = scratch / f"disabled-{len(argv)}"
            cwd.mkdir()
            expect(f"disabled {' '.join(argv)}", argv, 1, stderr_has="CUDA runtime disabled",
                   stdout_empty=True, cwd=cwd)
            no_native_work(f"disabled {' '.join(argv)}", cwd)
    if args.default_cc:
        cwd = scratch / "default"
        cwd.mkdir()
        expect("default native --run", ["--run"], 0, stdout_has=NEURON, cwd=cwd)
        no_native_work("default native --run cleanup", cwd)

    if failed:
        print(f"execution.cli: {len(passed)} passed, {len(failed)} failed\n  " + "\n  ".join(failed))
        return 1
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"execution.cli: {len(passed)} checks passed")
    return 0


if __name__ == '__main__':
    sys.exit(main())
