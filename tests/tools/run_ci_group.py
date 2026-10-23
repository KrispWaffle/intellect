"""Run a named CI test group, or verify that the groups partition the suite.

Keep label selection here so the inventory check and the actual runs agree.
CTest's inventory includes automatically added fixtures: a fixture crossing
groups therefore fails the coverage check instead of silently running twice.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess


GROUPS = {
    "codegen": ["-L", "^(codegen|nn|cuda)$", "-LE", "^schedule$"],
    "execution": ["-L", "^(jit|execution)$", "-LE", "^(codegen|nn|cuda|schedule|viz)$"],
    "schedule": ["-L", "^schedule$"],
    "tools": ["-L", "^(tools|viz)$"],
}


def check_coverage(all_tests, groups):
    counts = Counter(name for names in groups.values() for name in names)
    problems = [f"{name}: selected {counts[name]} times (expected once)"
                for name in sorted(all_tests) if counts[name] != 1]
    problems += [f"{name}: absent from full inventory" for name in sorted(counts.keys() - all_tests)]
    problems += [f"{group}: no tests selected" for group, names in groups.items() if not names]
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctest", default="ctest")
    parser.add_argument("--preset", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--group", choices=GROUPS)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--parallel", type=int, default=2)
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    base = [args.ctest, "--preset", args.preset]
    if args.check:
        def inventory(filters):
            result = subprocess.run(base + filters + ["--show-only=json-v1"],
                                    check=True, capture_output=True, text=True)
            return {t["name"] for t in json.loads(result.stdout)["tests"]}
        all_tests = inventory([])
        groups = {name: inventory(filters) for name, filters in GROUPS.items()}
        for name, tests in groups.items():
            print(f"{name}: {len(tests)} tests")
        problems = check_coverage(all_tests, groups)
        if problems:
            parser.exit(1, "\n".join(problems) + "\n")
        print(f"All {len(all_tests)} tests assigned exactly once, including fixtures.")
        return 0
    if args.build_dir is None:
        parser.error("--build-dir is required for a test run")
    # Separate reports and logs prevent later CTest invocations overwriting a
    # failed group's diagnostics. CTest still applies the preset's environment.
    results = args.build_dir.resolve() / "ci-results" / args.group
    results.mkdir(parents=True, exist_ok=True)
    with (results / "ctest.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(base + GROUPS[args.group] + [
            "--output-on-failure", "--no-tests=error", "--parallel", str(args.parallel),
            "--output-junit", str(results / "junit.xml")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    for path in (args.build_dir / "Testing" / "Temporary").glob("LastTest*.log"):
        shutil.copy2(path, results / path.name)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
