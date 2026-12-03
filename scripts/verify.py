#!/usr/bin/env python3
"""Select and run the CTest labels a change to intellect needs, safely on a shared machine.

    python3 scripts/verify.py [--preset debug] [--base origin/main] [--dry-run]
    python3 scripts/verify.py --full [--preset debug]
    python3 scripts/verify.py --files path1 path2 ...
    python3 scripts/verify.py --quiet-exec -- COMMAND [ARGS...]

Replaces manual path-to-label lookup, regex anchoring, and flock/wanted-file
shell choreography with a single checked entry point. `tools.suite_policy`
validates PATH_LABELS against INTELLECT_TEST_LABELS and the repository tree.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Iterable, Iterator, Sequence

LOCK_DIR = Path("/tmp")
WANTED_NAME = "intellect-quiet.wanted"
QUIET_LOCK_NAME = "intellect-quiet.lock"
GPU_LOCK_NAME = "intellect-gpu.lock"
WANTED_FRESH_SECONDS = 45 * 60
WANTED_POLL_SECONDS = 15

DOCS_FILES = frozenset({"zensical.toml", "requirements-docs.txt"})

# Canonical path-to-CTest-label table. A trailing '/' matches any path starting
# with that directory prefix; '*' stays within one directory; anything else
# matches an exact repo-relative POSIX path. Validated by tests/tools/suite_policy.py.
PATH_LABELS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("src/intellect.hpp",), ("unit",)),
    (("src/frontend/",), ("unit", "deep", "nn")),
    (("src/frontend/resident_training*",), ("residency", "hardware")),
    (("src/compiler/",), ("unit", "backend", "deep", "fuzz", "schedule", "source")),
    (("src/compiler/program_plan*",), ("execution",)),
    (("src/render/",), ("unit", "backend", "fuzz", "execution")),
    (("src/runtime/",), ("jit", "execution")),
    (("src/runtime/schedule_search*",), ("schedule",)),
    (("src/runtime/function*", "src/runtime/placement*"), ("cuda", "nerve", "webgpu", "hardware")),
    (("src/backends/cuda/",), ("cuda", "hardware")),
    (("src/backends/nerve/",), ("nerve", "hardware")),
    (("src/backends/webgpu/",), ("webgpu", "hardware")),
    (("src/backends/webgpu/dawn/",), ("webgpu", "hardware")),
    (("src/cli/",), ("cli",)),
    (("src/cli/main.cpp",), ("viz",)),
    (("src/cli/source_runner*",), ("examples",)),
    (("src/viz/",), ("viz",)),
    (("src/support/",), ("jit", "cli")),
    (("src/support/mapped_file*", "src/frontend/state_dict*"), ("nn", "execution", "hardware")),
    (("tests/support/",), ("unit", "backend", "schedule", "fuzz", "jit")),
    (("tests/support/cuda_*",), ("cuda", "hardware")),
    (("tests/support/gpu_*",), ("fuzz", "webgpu", "hardware")),
    (("tests/codegen/",), ("codegen",)),
    (("tests/codegen/graph_fuzz_gpu*",), ("fuzz", "hardware")),
    (("tests/jit/",), ("jit",)),
    (("tests/nn/",), ("nn",)),
    (("tests/viz/",), ("viz",)),
    (("tests/schedule/",), ("schedule",)),
    (("tests/execution/",), ("execution",)),
    (("tests/execution/*cuda*",), ("execution", "hardware")),
    (("tests/execution/placement*",), ("execution", "nerve", "hardware")),
    (("tests/cuda/",), ("cuda", "hardware")),
    (("tests/nerve/",), ("nerve", "hardware")),
    (("tests/webgpu/",), ("webgpu", "hardware")),
    (("examples/",), ("examples",)),
    (("examples/basics/cuda*", "tests/examples/test_cuda_bench.py"), ("examples", "hardware")),
    (("examples/webgpu/",), ("webgpu", "hardware")),
    (("examples/inkling/", "tests/examples/inkling*"), ("examples", "hardware")),
    (("tests/examples/", "examples/benchmarks/"), ("examples", "tools")),
    (("benchmarks/suite/",), ("cli",)),
    (
        (
            "tests/tools/",
            "tools/",
            "scripts/",
            "cmake/",
            "CMakeLists.txt",
            "tests/CMakeLists.txt",
            "CMakePresets.json",
            ".github/workflows/",
            "docs/testing.md",
        ),
        ("tools",),
    ),
    (("tools/run_tests.py", "tools/neuron_driver.c"), ("unit", "backend", "cli")),
    (("tools/run_cuda_test.py",), ("cuda", "hardware")),
    (("scripts/fetch_dawn.py",), ("webgpu", "hardware")),
    (("tools/expect_output.py",), ("examples",)),
)


def normalize_path(path: str) -> str:
    clean = path.replace("\\", "/").strip()
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def pattern_matches(pattern: str, path: str) -> bool:
    if pattern.endswith("/"):
        return path.startswith(pattern)
    if "*" in pattern:
        regex = "^" + re.escape(pattern).replace(r"\*", r"[^/]*") + "$"
        return re.match(regex, path) is not None
    return path == pattern


def select_plan(
    changed_paths: Iterable[str],
    rules: Sequence[tuple[tuple[str, ...], tuple[str, ...]]] = PATH_LABELS,
) -> dict[str, object]:
    normalized = sorted({normalize_path(p) for p in changed_paths if p and normalize_path(p)})
    matched_labels: set[str] = set()
    docs_changed = False
    for path in normalized:
        if path.startswith("docs/") or path in DOCS_FILES:
            docs_changed = True
        for patterns, labels in rules:
            if any(pattern_matches(pattern, path) for pattern in patterns):
                matched_labels.update(labels)
    needs_hardware = "hardware" in matched_labels
    run_labels = sorted(label for label in matched_labels if label != "hardware")
    return {
        "files": normalized,
        "labels": sorted(matched_labels),
        "run_labels": run_labels,
        "needs_hardware": needs_hardware,
        "docs_changed": docs_changed,
    }


def build_ctest_command(
    preset: str,
    run_labels: Sequence[str],
    needs_hardware: bool,
    *,
    parallel: int = 4,
    full: bool = False,
    list_only: bool = False,
) -> list[str]:
    cmd = ["ctest", "--preset", preset, "--parallel", str(parallel), "--output-on-failure"]
    if list_only:
        cmd.append("-N")
    if not full:
        if not run_labels:
            raise ValueError("build_ctest_command requires at least one label unless full=True")
        pattern = "^(" + "|".join(re.escape(label) for label in run_labels) + ")$"
        cmd.extend(["-L", pattern])
        if not needs_hardware:
            cmd.extend(["-LE", "^hardware$"])
    return cmd


def changed_files_from_git(root: Path, base: str) -> list[str]:
    merge_base = subprocess.run(
        ["git", "-C", str(root), "merge-base", base, "HEAD"],
        capture_output=True,
        text=True,
    )
    ref = merge_base.stdout.strip() if merge_base.returncode == 0 else base
    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", "--no-renames", ref],
        check=True,
        capture_output=True,
        text=True,
    )
    untracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
        text=True,
    )
    files = [line.strip() for line in diff.stdout.splitlines() if line.strip()]
    files.extend(line.strip() for line in untracked.stdout.splitlines() if line.strip())
    return sorted(set(files))


def wait_for_quiet_wanted(
    lock_dir: Path = LOCK_DIR,
    *,
    fresh_seconds: float = WANTED_FRESH_SECONDS,
    poll_seconds: float = WANTED_POLL_SECONDS,
    now_fn=time.time,
    sleep_fn=time.sleep,
) -> None:
    wanted = lock_dir / WANTED_NAME
    announced = False
    while wanted.exists():
        try:
            age = now_fn() - wanted.stat().st_mtime
        except FileNotFoundError:
            return
        if age >= fresh_seconds:
            try:
                wanted.unlink()
            except FileNotFoundError:
                pass
            return
        if not announced:
            print(f"verify: waiting for {wanted} (another process is timing)", file=sys.stderr, flush=True)
            announced = True
        sleep_fn(poll_seconds)


@contextmanager
def hold_locks(lock_dir: Path, *, exclusive_quiet: bool = False, gpu: bool = False) -> Iterator[None]:
    lock_dir.mkdir(parents=True, exist_ok=True)
    quiet_fd = os.open(lock_dir / QUIET_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o666)
    gpu_fd: int | None = None
    try:
        fcntl.flock(quiet_fd, fcntl.LOCK_EX if exclusive_quiet else fcntl.LOCK_SH)
        if gpu:
            gpu_fd = os.open(lock_dir / GPU_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(gpu_fd, fcntl.LOCK_EX)
        yield
    finally:
        if gpu_fd is not None:
            try:
                fcntl.flock(gpu_fd, fcntl.LOCK_UN)
            finally:
                os.close(gpu_fd)
        try:
            fcntl.flock(quiet_fd, fcntl.LOCK_UN)
        finally:
            os.close(quiet_fd)


def acquire_wanted_file(
    lock_dir: Path = LOCK_DIR,
    *,
    fresh_seconds: float = WANTED_FRESH_SECONDS,
    poll_seconds: float = WANTED_POLL_SECONDS,
    now_fn=time.time,
    sleep_fn=time.sleep,
) -> Path:
    lock_dir.mkdir(parents=True, exist_ok=True)
    wanted = lock_dir / WANTED_NAME
    pid = str(os.getpid())
    while True:
        wait_for_quiet_wanted(lock_dir, fresh_seconds=fresh_seconds, poll_seconds=poll_seconds,
                              now_fn=now_fn, sleep_fn=sleep_fn)
        tmp = lock_dir / f"{WANTED_NAME}.{pid}"
        tmp.write_text(pid + "\n", encoding="utf-8")
        try:
            os.link(tmp, wanted)
            return wanted
        except FileExistsError:
            continue
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


def release_wanted_file(wanted: Path) -> None:
    pid = str(os.getpid())
    try:
        if wanted.read_text(encoding="utf-8").strip() == pid:
            wanted.unlink()
    except FileNotFoundError:
        pass


def quiet_exec(command: Sequence[str], *, lock_dir: Path = LOCK_DIR) -> int:
    if not command:
        raise ValueError("--quiet-exec requires a command after --")
    wanted = acquire_wanted_file(lock_dir)
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)

    def handle_signal(signum, _frame):
        release_wanted_file(wanted)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    try:
        with hold_locks(lock_dir, exclusive_quiet=True, gpu=True):
            result = subprocess.run(list(command))
            return result.returncode
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        release_wanted_file(wanted)


def head_short_sha(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def run_docs_check(root: Path, *, dry_run: bool = False) -> int:
    zensical = shutil.which("zensical")
    if zensical:
        cmd = [zensical, "build", "--clean", "--strict"]
    else:
        venv_py = root / "build" / "docs-venv" / "bin" / "python"
        if venv_py.is_file():
            cmd = [str(venv_py), "-m", "zensical", "build", "--clean", "--strict"]
        else:
            cmd = [sys.executable, "-m", "zensical", "build", "--clean", "--strict"]
    print(f"verify: docs check: {' '.join(cmd)}")
    if dry_run:
        return 0
    probe = subprocess.run(cmd, cwd=root)
    return probe.returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="debug", help="CMake/CTest preset (default: debug)")
    parser.add_argument("--base", default="origin/main", help="Git base ref for changed paths (default: origin/main)")
    parser.add_argument("--files", nargs="*", help="Explicit changed paths instead of git diff")
    parser.add_argument("--full", action="store_true", help="Run the full test suite (with quiet + GPU locks)")
    parser.add_argument("--dry-run", action="store_true", help="Print selected labels and commands without running")
    parser.add_argument("--list", action="store_true", help="Pass -N to ctest to list tests without running them")
    parser.add_argument("--no-build", action="store_true", help="Skip cmake --build before ctest")
    parser.add_argument("--build-jobs", type=int, default=3, help="Build parallelism (default: 3)")
    parser.add_argument("--test-jobs", type=int, default=4, help="CTest parallelism (default: 4)")
    parser.add_argument("--check-docs", action="store_true", help="Also run zensical strict build when docs changed")
    parser.add_argument("--lock-dir", type=Path, default=LOCK_DIR, help="Lock directory (default: /tmp)")
    parser.add_argument("--quiet-exec", action="store_true",
                        help="Claim quiet.wanted + exclusive quiet & GPU locks and run COMMAND")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command for --quiet-exec (precede with --)")
    args = parser.parse_args(argv)

    if args.quiet_exec:
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("--quiet-exec requires a command (e.g. --quiet-exec -- ./bench.sh)")
        return quiet_exec(cmd, lock_dir=args.lock_dir)

    root = Path(__file__).resolve().parent.parent
    sha = head_short_sha(root)

    if args.full:
        run_labels: list[str] = []
        needs_hardware = True
        docs_changed = False
        print(f"verify: full suite on {sha} (preset={args.preset})")
    else:
        files = list(args.files) if args.files is not None else changed_files_from_git(root, args.base)
        plan = select_plan(files)
        run_labels = plan["run_labels"]  # type: ignore[assignment]
        needs_hardware = bool(plan["needs_hardware"])
        docs_changed = bool(plan["docs_changed"])
        print(f"verify: {len(plan['files'])} changed path(s) on {sha} -> "
              f"labels={plan['labels'] or ['(none)']} hardware={needs_hardware} docs={docs_changed}")
        if not run_labels:
            if docs_changed and args.check_docs:
                return run_docs_check(root, dry_run=args.dry_run)
            print("verify: no CTest labels matched; nothing to build or test")
            return 0

    build_cmd = ["cmake", "--build", "--preset", args.preset, "--parallel", str(args.build_jobs)]
    ctest_cmd = build_ctest_command(
        args.preset,
        run_labels,
        needs_hardware,
        parallel=args.test_jobs,
        full=args.full,
        list_only=args.list,
    )

    if args.dry_run:
        if not args.no_build and not args.list:
            print("build:", " ".join(build_cmd))
        print("ctest:", " ".join(ctest_cmd))
        print("locks:", "quiet(shared)" + (" + gpu(exclusive)" if needs_hardware else ""))
        return 0

    wait_for_quiet_wanted(args.lock_dir)
    if not args.no_build and not args.list:
        with hold_locks(args.lock_dir, exclusive_quiet=False, gpu=False):
            built = subprocess.run(build_cmd, cwd=root)
            if built.returncode != 0:
                return built.returncode

    wait_for_quiet_wanted(args.lock_dir)
    with hold_locks(args.lock_dir, exclusive_quiet=False, gpu=needs_hardware and not args.list):
        tested = subprocess.run(ctest_cmd, cwd=root)
        if tested.returncode != 0:
            return tested.returncode

    if docs_changed and args.check_docs:
        rc = run_docs_check(root, dry_run=False)
        if rc != 0:
            return rc

    scope = "Full suite" if args.full else f"Labels ({', '.join(run_labels)})"
    print(f"verify: {scope} passed on {sha} (preset={args.preset})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
