#!/usr/bin/env python3
"""Check the registered CTest suite against the rules in docs/testing.md.

    python tests/tools/suite_policy.py --ctest CTEST --build-dir DIR --config CONFIG --suites a,b
        --doc docs/testing.md --skill .claude/skills/verify/SKILL.md --labels a,b --source-dir ROOT

Reads `ctest --show-only=json-v1` and reports every test that lacks a timeout
or suite label, requests GPU slots without the hardware label (or the reverse),
requests anything but one or both of the GPU's two slots, requires a fixture
nobody sets up, writes generated files outside a per-configuration directory,
shares a work directory with an unrelated test, names a script that does
not exist, runs a Python script that checks with assert yet keeps running
under `python -O`, which strips every assert, or is not named in docs/testing.md.

It also checks the verify skill's table of changed paths and the labels they
need: every label must be one a test can carry, every path must exist, and each
directory under src/ that holds files must have a row of its own.
"""

import argparse
import ast
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePath

# RESOURCE_GROUPS as CTest reports "gpu:1" and "gpu:2".
GPU_REQUESTS = [[{"requirements": [{".type": "gpu", "slots": slots}]}] for slots in (1, 2)]
SKIP = 77
WORK_OPTIONS = ("--artifacts", "--work-root", "--scratch", "--out", "--work-dir")
SCRIPTS = (".py", ".cjs", ".cmake")
SKILL_HEADER = ["Changed path", "Labels"]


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


def asserts_without_guard(script):
    tree = ast.parse(Path(script).read_text(encoding="utf-8"))
    guarded = any(isinstance(node, ast.If) and isinstance(node.test, ast.UnaryOp)
                  and isinstance(node.test.op, ast.Not) and isinstance(node.test.operand, ast.Name)
                  and node.test.operand.id == "__debug__"
                  and any(isinstance(statement, ast.Raise) for statement in node.body)
                  for node in tree.body)
    return not guarded and any(isinstance(node, ast.Assert) for node in ast.walk(tree))


def check(tests, suites, config, doc):
    """Return one message per rule violation; an empty list means the suite is sound."""
    problems = []
    setups = {f for t in tests for f in as_list(t["properties"].get("FIXTURES_SETUP"))}
    users = defaultdict(list)
    for t in tests:
        name, props, command = t["name"], t["properties"], t["command"]
        if f"`{name}`" not in doc:
            problems.append(f"{name}: not named in docs/testing.md")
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
            elif arg.endswith(".py") and asserts_without_guard(arg):
                problems.append(f"{name}: {arg} checks with assert but runs under python -O")
    for directory, sharing in users.items():
        if len(sharing) > 1 and not frozenset.intersection(*(f for _, f in sharing)):
            names = ", ".join(sorted(n for n, _ in sharing))
            problems.append(f"{directory}: shared by {names} without a common fixture")
    return problems


def cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def entries(cell):
    return [entry.strip() for entry in cell.split(",") if entry.strip()]


def skill_rows(text):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith("|") and cells(line) == SKILL_HEADER:
            rows = []
            for row in lines[i + 2:]:
                if not row.lstrip().startswith("|"):
                    break
                path_cell, label_cell = (cells(row) + ["", ""])[:2]
                rows.append((entries(path_cell), entries(label_cell)))
            return rows
    return None


def check_skill(rows, labels, root):
    if rows is None:
        return [f"verify skill: no table with the header | {' | '.join(SKILL_HEADER)} |"]
    problems = []
    named = set()
    for number, (path_entries, label_entries) in enumerate(rows, 1):
        row = ", ".join(path_entries) or f"row {number}"
        for entry in path_entries + label_entries:
            if not re.fullmatch(r"`[^`]+`", entry):
                problems.append(f"verify skill: {row} has {entry!r}, which is not one name in backticks")
        paths = [entry.strip("`") for entry in path_entries]
        row_labels = [entry.strip("`") for entry in label_entries]
        if not paths:
            problems.append(f"verify skill: {row} names no path")
        if not row_labels:
            problems.append(f"verify skill: {row} names no label")
        for label in row_labels:
            if label not in labels:
                problems.append(f"verify skill: {row} names label `{label}`, "
                                "which is not in INTELLECT_TEST_LABELS")
        for path in paths:
            if path.endswith("/"):
                named.add(path)
                if not (root / path).is_dir():
                    problems.append(f"verify skill: `{path}` is not a directory")
            elif any(character in path for character in "?[]"):
                problems.append(f"verify skill: `{path}` uses a pattern other than *")
            elif not any(match.is_file() for match in root.glob(path)):
                problems.append(f"verify skill: `{path}` matches no file")
    for path in source_directories_without_own_row(root, named):
        problems.append(f"verify skill: `{path}` has no row of its own")
    return problems


def source_directories_without_own_row(root, named):
    for directory in sorted(d for d in (root / "src").rglob("*") if d.is_dir()):
        path = directory.relative_to(root).as_posix() + "/"
        if path not in named and any(f.is_file() for f in directory.iterdir()):
            yield path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ctest", required=True)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--suites", required=True, help="comma-separated suite labels")
    parser.add_argument("--doc", required=True, type=Path, help="docs/testing.md")
    parser.add_argument("--skill", required=True, type=Path, help=".claude/skills/verify/SKILL.md")
    parser.add_argument("--labels", required=True, help="comma-separated labels a test may carry")
    parser.add_argument("--source-dir", required=True, type=Path, help="repository root")
    args = parser.parse_args(argv)
    suites = [s for s in args.suites.split(",") if s]
    labels = [label for label in args.labels.split(",") if label]
    tests = load(args.ctest, args.build_dir, args.config)
    problems = check(tests, suites, args.config, args.doc.read_text(encoding="utf-8"))
    rows = skill_rows(args.skill.read_text(encoding="utf-8"))
    problems += check_skill(rows, labels, args.source_dir)
    for problem in problems:
        print("FAIL " + problem)
    if problems:
        return 1
    if not tests:
        print("FAIL no tests registered")
        return 1
    print(f"{len(tests)} tests and {len(rows)} verify skill rows satisfy the suite policy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
