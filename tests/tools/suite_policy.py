#!/usr/bin/env python3
"""Check the registered CTest suite against the rules in docs/testing.md.

    python tests/tools/suite_policy.py --ctest CTEST --build-dir DIR --config CONFIG --suites a,b

Reads `ctest --show-only=json-v1` and reports every test that lacks a timeout
or suite label, requests GPU slots without the hardware label (or the reverse),
requests anything but one or both of the GPU's two slots, requires a fixture
nobody sets up, writes generated files outside a per-configuration directory,
shares a work directory with an unrelated test, or names a script that does
not exist.
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePath

# RESOURCE_GROUPS as CTest reports "gpu:1" and "gpu:2". tests/gpu_resources.json
# gives the GPU two slots, so a larger request never runs.
GPU_REQUESTS = [[{"requirements": [{".type": "gpu", "slots": slots}]}] for slots in (1, 2)]
SKIP = 77
# Options whose value is a directory the test writes generated files into.
WORK_OPTIONS = ("--artifacts", "--work-root", "--scratch", "--out", "--work-dir")
SCRIPTS = (".py", ".cjs", ".cmake")


def load(ctest, build_dir, config):
    """[{name, command, properties}] for every test CTest would run."""
    result = subprocess.run([ctest, "--test-dir", str(build_dir), "-C", config,
                             "--show-only=json-v1"], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"ctest --show-only failed ({result.returncode}):\n{result.stderr}")
    return [{"name": t["name"], "command": t.get("command", []),
             "properties": {p["name"]: p["value"] for p in t.get("properties", [])}}
            for t in json.loads(result.stdout)["tests"]]


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def work_dirs(command):
    """Directories passed to WORK_OPTIONS, as `--opt value` or `-DWORK_DIR=value`."""
    found = []
    for i, arg in enumerate(command):
        if arg in WORK_OPTIONS and i + 1 < len(command):
            found.append(command[i + 1])
        elif arg.startswith("-DWORK_DIR="):
            found.append(arg.split("=", 1)[1])
    return found


def check(tests, suites, config):
    """Return one message per rule violation; an empty list means the suite is sound."""
    problems = []
    setups = {f for t in tests for f in as_list(t["properties"].get("FIXTURES_SETUP"))}
    users = defaultdict(list)
    for t in tests:
        name, props, command = t["name"], t["properties"], t["command"]
        labels = set(as_list(props.get("LABELS")))
        timeout = props.get("TIMEOUT")
        if not timeout or timeout <= 0:
            problems.append(f"{name}: no positive TIMEOUT")
        if not labels & set(suites):
            problems.append(f"{name}: no suite label (one of {', '.join(suites)})")
        groups = as_list(props.get("RESOURCE_GROUPS"))
        gpu = any(r.get(".type") == "gpu" for g in groups for r in g.get("requirements", []))
        if gpu != ("hardware" in labels):
            problems.append(f"{name}: a GPU resource request and the hardware label must go together")
        if gpu and groups not in GPU_REQUESTS:
            problems.append(f"{name}: RESOURCE_GROUPS {groups} is not gpu:1 or gpu:2")
        if gpu and props.get("SKIP_RETURN_CODE") != SKIP:
            problems.append(f"{name}: GPU tests must skip with {SKIP} when no device is present")
        required = as_list(props.get("FIXTURES_REQUIRED"))
        for fixture in required:
            if fixture not in setups:
                problems.append(f"{name}: requires fixture '{fixture}' that no test sets up")
        if "backend" in labels and (not required or props.get("SKIP_RETURN_CODE") != SKIP):
            problems.append(f"{name}: backend groups need their generation fixture and skip code {SKIP}")
        fixtures = frozenset(required) | frozenset(as_list(props.get("FIXTURES_SETUP")))
        for directory in work_dirs(command):
            if config not in PurePath(directory).parts:
                problems.append(f"{name}: {directory} is not separated by configuration ({config})")
            users[PurePath(directory)].append((name, fixtures))
        for arg in command[1:]:
            if arg.endswith(SCRIPTS) and not Path(arg).is_file():
                problems.append(f"{name}: script {arg} does not exist")
    # Tests may share a work directory only through a fixture that orders them.
    for directory, sharing in users.items():
        if len(sharing) > 1 and not frozenset.intersection(*(f for _, f in sharing)):
            names = ", ".join(sorted(n for n, _ in sharing))
            problems.append(f"{directory}: shared by {names} without a common fixture")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ctest", required=True)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--suites", required=True, help="comma-separated suite labels")
    args = parser.parse_args(argv)
    suites = [s for s in args.suites.split(",") if s]
    tests = load(args.ctest, args.build_dir, args.config)
    problems = check(tests, suites, args.config)
    for problem in problems:
        print("FAIL " + problem)
    if problems:
        return 1
    if not tests:
        print("FAIL no tests registered")
        return 1
    print(f"{len(tests)} tests satisfy the suite policy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
