#!/usr/bin/env python3
"""Check the registered CTest suite against the rules in docs/testing.md.

    python tests/tools/suite_policy.py --ctest CTEST --build-dir DIR --config CONFIG --suites a,b
        --doc docs/testing.md --verify scripts/verify.py --labels a,b --source-dir ROOT

Reads `ctest --show-only=json-v1` and reports every test that lacks a timeout
or suite label, requests GPU slots without the hardware label (or the reverse),
requests anything but one or both of the GPU's two slots, requires a fixture
nobody sets up, writes generated files outside a per-configuration directory,
shares a work directory with an unrelated test, names a script that does
not exist, runs a Python script that checks with assert yet keeps running
under `python -O`, which strips every assert, or is not named in docs/testing.md.

It also checks scripts/verify.py's PATH_LABELS table of changed paths and the
labels they need: every label must be one a test can carry, every path must
exist, and each directory under src/ that holds files must have a row of its
own. It checks CMake files so tests use cmake/Testing.cmake helpers instead of
raw add_test(), shared CMake/preset files do not hardcode user home paths, and
.gitignore ignores CMakeUserPresets.json. It checks docs hygiene: CLAUDE.md
points to @AGENTS.md, zensical.toml nav matches docs/*.md, relative .md links
resolve, and consecutive duplicate headings are absent. It checks benchmarks/
so only benchmarks/README.md, benchmarks/suite/* and top-level
benchmarks/studies/*.md live there.

It runs run_ci_group.py's coverage check on this build's inventory, so a
configuration with GPU tests cannot put a test or fixture in two CI groups.

Last, it configures the source three ways, with the build's own options: with
tests, with BUILD_TESTING=OFF, and through add_subdirectory() as a consumer
would. Every target the last two build must compile each source with the
flags, defines and include directories the test configuration uses, so tests
check the library users build.
"""

import argparse
import ast
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePath

# RESOURCE_GROUPS as CTest reports "gpu:1" and "gpu:2".
GPU_REQUESTS = [[{"requirements": [{".type": "gpu", "slots": slots}]}] for slots in (1, 2)]
SKIP = 77
WORK_OPTIONS = ("--artifacts", "--work-root", "--scratch", "--out", "--work-dir")
SCRIPTS = (".py", ".cjs", ".cmake")
USER_HOME_PATH = re.compile(r"(?:/home/|/Users/|/mnt/[a-z]/|[A-Za-z]:[/\\]Users[/\\])")
MD_LINK = re.compile(r"\]\(([^)\s]+)\)")
MD_HEADING = re.compile(r"^#{1,6}\s+")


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


def load_verify_rules(script):
    spec = importlib.util.spec_from_file_location("intellect_verify_rules", script)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, "PATH_LABELS", None)


def check_verify_rules(rows, labels, root):
    if rows is None:
        return ["verify rules: scripts/verify.py does not define PATH_LABELS"]
    problems = []
    named = set()
    for number, (paths, row_labels) in enumerate(rows, 1):
        row = ", ".join(paths) or f"row {number}"
        if not paths:
            problems.append(f"verify rules: {row} names no path")
        if not row_labels:
            problems.append(f"verify rules: {row} names no label")
        for label in row_labels:
            if label not in labels:
                problems.append(f"verify rules: {row} names label `{label}`, "
                                "which is not in INTELLECT_TEST_LABELS")
        for path in paths:
            if path.endswith("/"):
                named.add(path)
                if not (root / path).is_dir():
                    problems.append(f"verify rules: `{path}` is not a directory")
            elif any(character in path for character in "?[]"):
                problems.append(f"verify rules: `{path}` uses a pattern other than *")
            elif not any(match.is_file() for match in root.glob(path)):
                problems.append(f"verify rules: `{path}` matches no file")
    for path in source_directories_without_own_row(root, named):
        problems.append(f"verify rules: `{path}` has no row of its own")
    return problems


def source_directories_without_own_row(root, named):
    for directory in sorted(d for d in (root / "src").rglob("*") if d.is_dir()):
        path = directory.relative_to(root).as_posix() + "/"
        if path not in named and any(f.is_file() for f in directory.iterdir()):
            yield path


def check_cmake_policy(root):
    """Require cmake/Testing.cmake helpers, reject user home paths, and keep CMakeUserPresets.json ignored."""
    problems = []
    cmake_files = []
    for rel in ("CMakeLists.txt", "CMakePresets.json"):
        path = root / rel
        if path.is_file():
            cmake_files.append(path)
    if (root / "cmake").is_dir():
        cmake_files.extend(sorted((root / "cmake").glob("*.cmake")))
    for area in ("tests", "examples"):
        if (root / area).is_dir():
            cmake_files.extend(sorted((root / area).rglob("CMakeLists.txt")))
    for path in cmake_files:
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line if path.suffix == ".json" else line.split("#", 1)[0]
            if USER_HOME_PATH.search(code):
                problems.append(f"{rel}:{lineno}: hardcoded user/machine path; put local paths in CMakeUserPresets.json")
            if rel != "cmake/Testing.cmake" and path.suffix != ".json" and re.search(r"\badd_test\s*\(", code):
                problems.append(f"{rel}:{lineno}: raw add_test(); register tests with cmake/Testing.cmake helpers")
    gitignore = root / ".gitignore"
    if gitignore.is_file():
        entries = {line.strip().lstrip("/") for line in gitignore.read_text(encoding="utf-8").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")}
        if "CMakeUserPresets.json" not in entries:
            problems.append(".gitignore: CMakeUserPresets.json must be ignored")
    return problems


def check_docs_hygiene(root):
    """Keep CLAUDE.md, zensical.toml nav, relative doc links, and headings clean."""
    problems = []
    claude = root / "CLAUDE.md"
    if claude.is_file() and claude.read_text(encoding="utf-8").strip() != "@AGENTS.md":
        problems.append("CLAUDE.md: must contain only '@AGENTS.md'")
    docs_dir = root / "docs"
    zensical = root / "zensical.toml"
    if docs_dir.is_dir() and zensical.is_file():
        nav_pages = set(re.findall(r'=\s*"([A-Za-z0-9_./-]+\.md)"', zensical.read_text(encoding="utf-8")))
        disk_pages = {p.relative_to(docs_dir).as_posix() for p in docs_dir.rglob("*.md")}
        for missing in sorted(nav_pages - disk_pages):
            problems.append(f"zensical.toml: nav references missing docs/{missing}")
        for orphan in sorted(disk_pages - nav_pages):
            problems.append(f"docs/{orphan}: not listed in zensical.toml nav")
        for page in sorted(docs_dir.rglob("*.md")):
            rel = page.relative_to(root).as_posix()
            in_fence = False
            prev_heading = None
            for lineno, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                if MD_HEADING.match(line):
                    heading = line.strip()
                    if heading == prev_heading:
                        problems.append(f"{rel}:{lineno}: duplicate consecutive heading {heading!r}")
                    prev_heading = heading
                elif stripped:
                    prev_heading = None
                for match in MD_LINK.finditer(line):
                    target = match.group(1)
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    file_part = target.split("#", 1)[0]
                    if file_part.endswith(".md") and not (page.parent / file_part).is_file():
                        problems.append(f"{rel}:{lineno}: broken relative doc link '{target}'")
    return problems


def check_benchmarks(root):
    """Keep raw benchmark captures and one-off scripts out of benchmarks/."""
    benchmarks = root / "benchmarks"
    if not benchmarks.is_dir():
        return []
    problems = []
    for path in sorted(p for p in benchmarks.rglob("*") if p.is_file()):
        rel = path.relative_to(benchmarks)
        if "__pycache__" in rel.parts:
            continue
        if rel.parts == ("README.md",):
            continue
        if rel.parts[0] == "suite":
            continue
        if rel.parts[0] == "studies" and len(rel.parts) == 2 and path.suffix == ".md":
            continue
        problems.append(
            f"benchmarks/{rel.as_posix()}: only benchmarks/README.md, benchmarks/suite/* "
            "and top-level benchmarks/studies/*.md are allowed"
        )
    return problems


def ci_group_problems(ctest, build_dir, config):
    import run_ci_group

    def inventory(filters):
        result = subprocess.run([ctest, "--test-dir", str(build_dir), "-C", config, *filters,
                                 "--show-only=json-v1"], check=True, capture_output=True, text=True)
        return {t["name"] for t in json.loads(result.stdout)["tests"]}
    groups = {name: inventory(filters) for name, filters in run_ci_group.GROUPS.items()}
    return ["CI groups: " + problem for problem in run_ci_group.check_coverage(inventory([]), groups)]


FORWARDED = re.compile(r"^(INTELLECT_\w+|CMAKE_BUILD_TYPE|CMAKE_CONFIGURATION_TYPES|CMAKE_(C|CXX|CUDA)_COMPILER|CMAKE_(C|CXX)_FLAGS\w*|"
                       r"CUDA\w*|CUDAToolkit_ROOT)$")


DEFAULTED_FOR_CONSUMERS = ("-DINTELLECT_BUILD_CLI:", "-DINTELLECT_BUILD_EXAMPLES:")


def cache_options(build_dir):
    options = []
    for line in (build_dir / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([\w-]+):(\w+)=(.*)$", line)
        if not match:
            continue
        name, kind, value = match.groups()
        if name == "CMAKE_GENERATOR":
            options += ["-G", value]
        elif kind not in ("INTERNAL", "STATIC") and FORWARDED.match(name):
            options.append(f"-D{name}:{kind}={value}")
    return options


def compiled(build, intellect_binary_dir, source_dir, config):
    reply = build / ".cmake" / "api" / "v1" / "reply"
    index = json.loads(max(reply.glob("index-*.json")).read_text(encoding="utf-8"))
    model = json.loads((reply / index["reply"]["codemodel-v2"]["jsonFile"]).read_text(encoding="utf-8"))
    configuration = next((c for c in model["configurations"] if c["name"] in (config, "")), None)
    if configuration is None:
        raise SystemExit(f"{build}: CMake generated no {config} configuration")
    top = Path(model["paths"]["source"])

    def plain(text):
        return text.replace(str(intellect_binary_dir), "<build>").replace(str(source_dir), "<source>")
    targets = {}
    for entry in configuration["targets"]:
        target = json.loads((reply / entry["jsonFile"]).read_text(encoding="utf-8"))
        groups = [tuple([f"{group['language']} flag " + plain(f["fragment"])
                         for f in group.get("compileCommandFragments", [])]
                        + ["define " + d["define"] for d in group.get("defines", [])]
                        + [("system include " if i.get("isSystem") else "include ") + plain(i["path"])
                           for i in group.get("includes", [])])
                  for group in target.get("compileGroups", [])]
        if groups:
            targets[target["name"]] = {plain(str(top / source["path"])): groups[source["compileGroupIndex"]]
                                       for source in target["sources"] if "compileGroupIndex" in source}
    return targets


def compile_differences(tested, built, where):
    problems = []
    for name, sources in sorted(built.items()):
        if name not in tested:
            problems.append(f"{where}: {name} is not built with tests")
            continue
        if sources.keys() != tested[name].keys():
            problems.append(f"{where}: {name} compiles other sources than with tests: "
                            f"{sorted(sources.keys() ^ tested[name].keys())}")
        differ = sorted(path for path in sources.keys() & tested[name].keys() if sources[path] != tested[name][path])
        if differ:
            ours, theirs = tested[name][differ[0]], sources[differ[0]]
            change = (f"with tests adds {sorted(set(ours) - set(theirs))} and lacks {sorted(set(theirs) - set(ours))}"
                      if set(ours) != set(theirs) else f"with tests orders them {list(ours)}, not {list(theirs)}")
            problems.append(f"{where}: {name} compiles {len(differ)} of {len(sources)} sources differently, "
                            f"such as {differ[0]}: {change}")
    return problems


def missing_library(models):
    return [f"{where}: builds no intellect_core" for where, model in models.items() if "intellect_core" not in model]


def library_problems(cmake, build_dir, source_dir, config, work_dir):
    if work_dir.exists():
        shutil.rmtree(work_dir)
    options = cache_options(build_dir)
    consumer = work_dir / "consumer"
    consumer.mkdir(parents=True)
    (consumer / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.21)\nproject(consumer C CXX)\n"
        f"add_subdirectory(\"{source_dir.as_posix()}\" intellect)\n", encoding="utf-8")
    models = {}
    for where, source, testing in (("with tests", source_dir, "ON"), ("BUILD_TESTING=OFF", source_dir, "OFF"),
                                   ("add_subdirectory()", consumer, "OFF")):
        build = work_dir / testing.lower() / ("consumer" if source == consumer else "top")
        query = build / ".cmake" / "api" / "v1" / "query"
        query.mkdir(parents=True)
        (query / "codemodel-v2").touch()
        chosen = [o for o in options if source != consumer or not o.startswith(DEFAULTED_FOR_CONSUMERS)]
        result = subprocess.run([cmake, "-S", str(source), "-B", str(build), *chosen, f"-DBUILD_TESTING={testing}",
                                 f"-DPython3_EXECUTABLE={sys.executable}"],
                                capture_output=True, text=True)
        if result.returncode:
            return [f"{where}: configure failed:\n{result.stdout}{result.stderr}"]
        models[where] = compiled(build, build / "intellect" if source == consumer else build, source_dir, config)
    if missing := missing_library(models):
        return missing
    tested = models.pop("with tests")
    return [p for where, built in models.items() for p in compile_differences(tested, built, where)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ctest", required=True)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--suites", required=True, help="comma-separated suite labels")
    parser.add_argument("--doc", required=True, type=Path, help="docs/testing.md")
    parser.add_argument("--verify", required=True, type=Path, help="scripts/verify.py")
    parser.add_argument("--labels", required=True, help="comma-separated labels a test may carry")
    parser.add_argument("--source-dir", required=True, type=Path, help="repository root")
    parser.add_argument("--cmake", required=True)
    parser.add_argument("--work-dir", required=True, type=Path, help="scratch for the three configurations")
    args = parser.parse_args(argv)
    suites = [s for s in args.suites.split(",") if s]
    labels = [label for label in args.labels.split(",") if label]
    tests = load(args.ctest, args.build_dir, args.config)
    problems = check(tests, suites, args.config, args.doc.read_text(encoding="utf-8"))
    rows = load_verify_rules(args.verify)
    problems += check_verify_rules(rows, labels, args.source_dir)
    problems += check_cmake_policy(args.source_dir)
    problems += check_docs_hygiene(args.source_dir)
    problems += check_benchmarks(args.source_dir)
    problems += ci_group_problems(args.ctest, args.build_dir, args.config)
    problems += library_problems(args.cmake, args.build_dir, args.source_dir.resolve(), args.config, args.work_dir)
    for problem in problems:
        print("FAIL " + problem)
    if problems:
        return 1
    if not tests:
        print("FAIL no tests registered")
        return 1
    print(f"{len(tests)} tests and {len(rows)} verify rules satisfy the suite policy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
