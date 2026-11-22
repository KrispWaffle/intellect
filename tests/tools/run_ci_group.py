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
    "codegen": ["-L", "^(codegen|nn|cuda|webgpu)$", "-LE", "^schedule$"],
    "execution": ["-L", "^(jit|execution|examples)$", "-LE", "^(codegen|nn|cuda|webgpu|schedule|viz)$"],
    "schedule": ["-L", "^schedule$", "--fixture-exclude-any", "^cuda_driver$"],
    "tools": ["-L", "^(tools|viz)$"],
}

SHARDS = (("codegen",), ("execution", "schedule", "tools"))


def check_coverage(all_tests, groups):
    counts = Counter(name for names in groups.values() for name in names)
    problems = [f"{name}: selected {counts[name]} times (expected once)"
                for name in sorted(all_tests) if counts[name] != 1]
    problems += [f"{name}: absent from full inventory" for name in sorted(counts.keys() - all_tests)]
    problems += [f"{group}: no tests selected" for group, names in groups.items() if not names]
    return problems


def selected_labels(groups):
    labels = set()
    for filters in groups.values():
        pattern = filters[filters.index("-L") + 1]
        labels.update(pattern.strip("^$()").split("|"))
    return labels


def check_labels(label_counts):
    return [f"{label}: no tests registered" for label, count in sorted(label_counts.items()) if not count]


def unset_fixtures(tests):
    """Fixtures the group's tests require that no test in the group sets up."""
    def fixtures(test, name):
        return {f for p in test.get("properties", []) if p["name"] == name for f in p["value"]}
    required = set().union(*(fixtures(t, "FIXTURES_REQUIRED") for t in tests))
    return sorted(required - set().union(*(fixtures(t, "FIXTURES_SETUP") for t in tests)))


def check_shards(shards, groups):
    counts = Counter(group for shard in shards for group in shard)
    problems = [f"{group}: in {counts[group]} shards (expected one)"
                for group in groups if counts[group] != 1]
    problems += [f"{group}: shard names an unknown group" for group in counts.keys() - set(groups)]
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctest", default="ctest")
    parser.add_argument("--preset", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--group", choices=GROUPS)
    mode.add_argument("--shard-groups", type=int, metavar="N",
                      help="print shard N's groups (1-based) as a JSON list")
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--parallel", type=int, default=2)
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    if args.shard_groups is not None:
        if not 1 <= args.shard_groups <= len(SHARDS):
            parser.error(f"--shard-groups must be 1..{len(SHARDS)}")
        print(json.dumps(SHARDS[args.shard_groups - 1]))
        return 0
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
        problems += check_labels({label: len(inventory(["-L", f"^{label}$"]))
                                  for label in selected_labels(GROUPS)})
        problems += check_shards(SHARDS, GROUPS)
        if problems:
            parser.exit(1, "\n".join(problems) + "\n")
        print(f"All {len(all_tests)} tests assigned exactly once, including fixtures.")
        return 0
    if args.build_dir is None:
        parser.error("--build-dir is required for a test run")
    listed = subprocess.run(base + GROUPS[args.group] + ["--show-only=json-v1"], check=True,
                            capture_output=True, text=True)
    if missing := unset_fixtures(json.loads(listed.stdout)["tests"]):
        parser.exit(1, f"{args.group}: its tests need fixtures it does not set up ({', '.join(missing)}); "
                       "run GPU configurations with ctest directly\n")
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
