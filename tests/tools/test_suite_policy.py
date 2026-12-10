"""Check that suite_policy.py accepts a sound inventory and catches each violation.

    python tests/tools/test_suite_policy.py
"""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite_policy as policy  # noqa: E402

SUITES = ["codegen", "cuda", "tools"]
SCRIPT = str(Path(__file__).resolve())
GPU_1, GPU_2 = policy.GPU_REQUESTS


def test(name, labels, command=None, **properties):
    properties = {"TIMEOUT": 60.0, "LABELS": labels, **properties}
    return {"name": name, "command": command or ["prog"], "properties": properties}


def sound():
    artifacts = "/build/test-artifacts/Debug"
    return [
        test("unit", ["codegen", "unit"], ["python", SCRIPT, "unit", "--artifacts", artifacts],
             FIXTURES_SETUP=["kernels"]),
        test("c", ["codegen", "backend", "c"], ["python", SCRIPT, "c", "--artifacts", artifacts],
             FIXTURES_REQUIRED=["kernels"], SKIP_RETURN_CODE=77),
        test("cuda.smoke", ["cuda", "hardware"], ["python", SCRIPT, "--cache", "/build/cuda-cache/Debug"],
             RESOURCE_GROUPS=GPU_1, SKIP_RETURN_CODE=77, FIXTURES_SETUP=["cuda_driver"]),
        test("cuda.hardware", ["cuda", "hardware"], ["python", SCRIPT, "--cache", "/build/cuda-cache/Debug"],
             RESOURCE_GROUPS=GPU_1, SKIP_RETURN_CODE=77, FIXTURES_REQUIRED=["cuda_driver"]),
        test("cuda.op", ["cuda", "hardware"], ["python", SCRIPT, "--cache", "/build/cuda-cache/Debug"],
             RESOURCE_GROUPS=GPU_2, SKIP_RETURN_CODE=77, FIXTURES_REQUIRED=["cuda_driver"]),
        test("jit", ["tools"], ["prog", "--work-root", "/build/jit-work/Debug"]),
        test("emit", ["tools"], ["cmake", "-DWORK_DIR=/build/emit/Debug/x", "-P", SCRIPT]),
    ]


def documented(tests):
    return " ".join(f"`{t['name']}`" for t in tests)


class SuitePolicy(unittest.TestCase):
    def problems(self, tests, doc=None):
        return policy.check(tests, SUITES, "Debug", documented(sound()) if doc is None else doc)

    def broken(self, name, **changes):
        tests = copy.deepcopy(sound())
        entry = next(t for t in tests if t["name"] == name)
        for key, value in changes.items():
            if key == "command":
                entry["command"] = value
            elif value is None:
                entry["properties"].pop(key, None)
            else:
                entry["properties"][key] = value
        return self.problems(tests)

    def assertCaught(self, problems, text):
        self.assertTrue(any(text in p for p in problems), problems)

    def test_sound_inventory_passes(self):
        self.assertEqual(self.problems(sound()), [])

    def test_timeout_and_suite_label_are_required(self):
        self.assertCaught(self.broken("jit", TIMEOUT=None), "jit: no positive TIMEOUT")
        self.assertCaught(self.broken("jit", TIMEOUT=0), "jit: no positive TIMEOUT")
        self.assertCaught(self.broken("jit", LABELS=["unit"]), "jit: no suite label")

    def test_gpu_request_hardware_label_and_skip_code_go_together(self):
        self.assertCaught(self.broken("cuda.hardware", LABELS=["cuda"]), "request and the hardware label")
        self.assertCaught(self.broken("cuda.hardware", RESOURCE_GROUPS=None), "request and the hardware label")
        self.assertCaught(self.broken("cuda.hardware", SKIP_RETURN_CODE=None), "must skip with 77")

    def test_gpu_request_is_one_or_both_slots(self):
        def request(*requirements):
            return [{"requirements": [{".type": t, "slots": n} for t, n in requirements]}]
        self.assertCaught(self.broken("cuda.hardware", RESOURCE_GROUPS=request(("gpu", 3))),
                          "cuda.hardware: RESOURCE_GROUPS")
        self.assertCaught(self.broken("cuda.hardware", RESOURCE_GROUPS=GPU_1 + GPU_1),
                          "is not gpu:1 or gpu:2")
        self.assertCaught(self.broken("cuda.hardware", RESOURCE_GROUPS=request(("gpu", 1), ("cpu", 2))),
                          "is not gpu:1 or gpu:2")

    def test_required_fixture_needs_a_setup(self):
        self.assertCaught(self.broken("unit", FIXTURES_SETUP=None), "c: requires fixture 'kernels'")
        self.assertCaught(self.broken("cuda.smoke", FIXTURES_SETUP=None), "fixture 'cuda_driver'")

    def test_backend_groups_need_fixture_and_skip_code(self):
        self.assertCaught(self.broken("c", SKIP_RETURN_CODE=None), "c: backend groups")
        problems = self.broken("c", FIXTURES_REQUIRED=None)
        self.assertCaught(problems, "c: backend groups")

    def test_work_dirs_are_per_configuration(self):
        self.assertCaught(self.broken("jit", command=["prog", "--work-root", "/build/jit-work"]),
                          "not separated by configuration")
        self.assertCaught(self.broken("emit", command=["cmake", "-DWORK_DIR=/build/emit", "-P", SCRIPT]),
                          "not separated by configuration")

    def test_shared_work_dir_needs_a_common_fixture(self):
        problems = self.broken("jit", command=["prog", "--work-root", "/build/test-artifacts/Debug"])
        self.assertCaught(problems, "shared by c, jit, unit without a common fixture")
        self.assertEqual(self.problems(sound()), [])

    def test_each_test_is_named_in_the_testing_doc(self):
        doc = documented(t for t in sound() if t["name"] != "jit")
        self.assertCaught(self.problems(sound(), doc), "jit: not named in docs/testing.md")
        self.assertCaught(self.problems(sound(), doc + " jit"), "jit: not named in docs/testing.md")

    def test_missing_script_is_reported(self):
        missing = str(Path(SCRIPT).with_name("moved_away.py"))
        self.assertCaught(self.broken("jit", command=["python", missing]), "moved_away.py does not exist")

    def test_assert_checks_must_refuse_python_O(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "checks.py"
            script.write_text("def main():\n    assert 1 + 1 == 2, 'sum'\n")
            self.assertCaught(self.broken("jit", command=["python", str(script)]),
                              "checks.py checks with assert but runs under python -O")
            script.write_text("if not __debug__:\n    pass\nassert 1 + 1 == 2, 'sum'\n")
            self.assertCaught(self.broken("jit", command=["python", str(script)]),
                              "checks.py checks with assert but runs under python -O")
            script.write_text("if not __debug__:\n    raise SystemExit('run without -O')\n"
                              "assert 1 + 1 == 2, 'sum'\n")
            self.assertEqual(self.broken("jit", command=["python", str(script)]), [])


VERIFY_RULES = (
    (("src/top.hpp",), ("unit",)),
    (("src/compiler/",), ("unit", "schedule")),
    (("src/compiler/plan*",), ("execution",)),
    (("src/backends/cuda/", "tests/cuda/"), ("cuda", "hardware")),
)
LABELS = ["unit", "schedule", "execution", "cuda", "hardware"]


class VerifyRules(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in ("src/top.hpp", "src/compiler/plan.cpp", "src/backends/cuda/runtime.cpp",
                     "tests/cuda/test.py"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text("")

    def problems(self, rows=VERIFY_RULES):
        return policy.check_verify_rules(rows, LABELS, self.root)

    def assertCaught(self, problems, text):
        self.assertTrue(any(text in p for p in problems), problems)

    def test_sound_map_passes(self):
        self.assertEqual(self.problems(), [])

    def test_unknown_label_fails(self):
        rows = list(VERIFY_RULES)
        rows[1] = (("src/compiler/",), ("unit", "scheduling"))
        self.assertCaught(self.problems(rows),
                          "verify rules: src/compiler/ names label `scheduling`, which is not in INTELLECT_TEST_LABELS")

    def test_row_without_path_or_label_fails(self):
        rows = list(VERIFY_RULES)
        rows[0] = ((), ("unit",))
        self.assertCaught(self.problems(rows), "verify rules: row 1 names no path")
        rows = list(VERIFY_RULES)
        rows[2] = (("src/compiler/plan*",), ())
        self.assertCaught(self.problems(rows), "verify rules: src/compiler/plan* names no label")

    def test_missing_directory_fails(self):
        rows = list(VERIFY_RULES)
        rows[3] = (("src/backends/cuda/", "tests/gpu/"), ("cuda", "hardware"))
        self.assertCaught(self.problems(rows), "verify rules: `tests/gpu/` is not a directory")
        rows = list(VERIFY_RULES)
        rows[1] = (("src/top.hpp/",), ("unit", "schedule"))
        self.assertCaught(self.problems(rows), "verify rules: `src/top.hpp/` is not a directory")

    def test_pattern_matching_nothing_fails(self):
        rows = list(VERIFY_RULES)
        rows[2] = (("src/compiler/program*",), ("execution",))
        self.assertCaught(self.problems(rows), "verify rules: `src/compiler/program*` matches no file")
        rows = list(VERIFY_RULES)
        rows[3] = (("src/backends/cuda/", "tests/cuda"), ("cuda", "hardware"))
        self.assertCaught(self.problems(rows), "verify rules: `tests/cuda` matches no file")
        rows = list(VERIFY_RULES)
        rows[0] = (("src/top.hp?",), ("unit",))
        self.assertCaught(self.problems(rows), "verify rules: `src/top.hp?` uses a pattern other than *")

    def test_source_directory_needs_its_own_row(self):
        (self.root / "src/viz").mkdir()
        (self.root / "src/viz/viewer.html").write_text("")
        self.assertCaught(self.problems(), "verify rules: `src/viz/` has no row of its own")
        (self.root / "src/compiler/passes").mkdir()
        (self.root / "src/compiler/passes/fold.cpp").write_text("")
        self.assertCaught(self.problems(), "verify rules: `src/compiler/passes/` has no row of its own")

    def test_directory_without_files_needs_no_row(self):
        (self.root / "src/empty/inner").mkdir(parents=True)
        self.assertEqual(self.problems(), [])

    def test_missing_table_fails(self):
        self.assertEqual(self.problems(None),
                         ["verify rules: scripts/verify.py does not define PATH_LABELS"])


class CMakeAndDocsPolicy(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "CMakeLists.txt").write_text("project(x)\n")
        (self.root / "CMakePresets.json").write_text('{"version": 3}\n')
        (self.root / ".gitignore").write_text("/CMakeUserPresets.json\n")
        (self.root / "cmake").mkdir()
        (self.root / "cmake/Testing.cmake").write_text("add_test(NAME x COMMAND y)\n")
        (self.root / "tests/unit").mkdir(parents=True)
        (self.root / "tests/unit/CMakeLists.txt").write_text("intellect_add_test(u TIMEOUT 10 LABELS unit COMMAND x)\n")
        (self.root / "CLAUDE.md").write_text("@AGENTS.md\n")
        (self.root / "docs").mkdir()
        (self.root / "docs/index.md").write_text("# Home\n\nSee [api](api.md).\n")
        (self.root / "docs/api.md").write_text("# API\n")
        (self.root / "zensical.toml").write_text('nav = [{ "Home" = "index.md" }, { "API" = "api.md" }]\n')

    def test_sound_cmake_and_docs_pass(self):
        self.assertEqual(policy.check_cmake_policy(self.root), [])
        self.assertEqual(policy.check_docs_hygiene(self.root), [])

    def test_raw_add_test_outside_testing_cmake_fails(self):
        (self.root / "tests/unit/CMakeLists.txt").write_text("add_test(NAME bad COMMAND prog)\n")
        problems = policy.check_cmake_policy(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn("raw add_test()", problems[0])

    def test_hardcoded_user_path_fails(self):
        (self.root / "CMakePresets.json").write_text('{"cc": "/home/alice/clang"}\n')
        problems = policy.check_cmake_policy(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn("hardcoded user/machine path", problems[0])

    def test_unignored_user_presets_fails(self):
        (self.root / ".gitignore").write_text("/build/\n")
        problems = policy.check_cmake_policy(self.root)
        self.assertEqual(problems, [".gitignore: CMakeUserPresets.json must be ignored"])

    def test_claude_md_divergence_fails(self):
        (self.root / "CLAUDE.md").write_text("# Custom rules\n")
        self.assertEqual(policy.check_docs_hygiene(self.root), ["CLAUDE.md: must contain only '@AGENTS.md'"])

    def test_nav_mismatch_broken_link_and_duplicate_heading_fail(self):
        (self.root / "docs/orphan.md").write_text("# Orphan\n")
        (self.root / "docs/api.md").write_text("## A\n## A\n\nSee [gone](missing.md).\n")
        problems = policy.check_docs_hygiene(self.root)
        self.assertTrue(any("docs/orphan.md: not listed in zensical.toml nav" in p for p in problems), problems)
        self.assertTrue(any("duplicate consecutive heading '## A'" in p for p in problems), problems)
        self.assertTrue(any("broken relative doc link 'missing.md'" in p for p in problems), problems)


class LibraryTests(unittest.TestCase):
    TESTED = {"intellect_core": {"src/a.cpp": ("CXX flag -O2", "define X=1"), "src/b.cpp": ("CXX flag -O2",)},
              "intellect_tests": {"tests/t.cpp": ("CXX flag -O2",)}}

    def built(self, **changes):
        built = copy.deepcopy({"intellect_core": self.TESTED["intellect_core"]})
        built["intellect_core"].update(changes)
        return built

    def test_same_flags_pass(self):
        self.assertEqual(policy.compile_differences(self.TESTED, self.built(), "BUILD_TESTING=OFF"), [])

    def test_test_only_define_fails(self):
        self.assertEqual(policy.compile_differences(self.TESTED, self.built(**{"src/b.cpp": ()}), "users"),
                         ["users: intellect_core compiles 1 of 2 sources differently, such as src/b.cpp: "
                          "with tests adds ['CXX flag -O2'] and lacks []"])

    def test_user_only_flag_fails(self):
        problems = policy.compile_differences(
            self.TESTED, self.built(**{"src/a.cpp": ("CXX flag -O2", "define X=1", "define Y")}), "users")
        self.assertEqual(len(problems), 1)
        self.assertIn("lacks ['define Y']", problems[0])

    def test_reordered_flags_fail(self):
        problems = policy.compile_differences(
            self.TESTED, self.built(**{"src/a.cpp": ("define X=1", "CXX flag -O2")}), "users")
        self.assertEqual(len(problems), 1)
        self.assertIn("with tests orders them ['CXX flag -O2', 'define X=1']", problems[0])

    def test_other_sources_fail(self):
        problems = policy.compile_differences(self.TESTED, self.built(**{"src/c.cpp": ("CXX flag -O2",)}), "users")
        self.assertEqual(problems, ["users: intellect_core compiles other sources than with tests: ['src/c.cpp']"])

    def test_target_missing_with_tests_fails(self):
        self.assertEqual(policy.compile_differences({}, self.built(), "users"),
                         ["users: intellect_core is not built with tests"])

    def test_configuration_without_the_library_fails(self):
        self.assertEqual(policy.missing_library({"with tests": self.TESTED, "add_subdirectory()": {}}),
                         ["add_subdirectory(): builds no intellect_core"])

    def test_cache_options_keep_user_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "CMakeCache.txt").write_text(
                "CMAKE_GENERATOR:INTERNAL=Ninja\nCMAKE_BUILD_TYPE:STRING=Debug\n"
                "INTELLECT_ENABLE_CUDA:STRING=ON\nINTELLECT_CUDA_ENABLED:INTERNAL=ON\n"
                "CMAKE_INSTALL_PREFIX:PATH=/usr/local\n// a comment\n")
            self.assertEqual(policy.cache_options(Path(directory)),
                             ["-G", "Ninja", "-DCMAKE_BUILD_TYPE:STRING=Debug", "-DINTELLECT_ENABLE_CUDA:STRING=ON"])


class BenchmarkLayout(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in ("benchmarks/README.md", "benchmarks/suite/kernels.cpp",
                     "benchmarks/studies/2026-11-15-fma.md"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text("")

    def touch(self, rel):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    def test_sound_layout_passes(self):
        self.touch("benchmarks/suite/__pycache__/x.pyc")
        self.assertEqual(policy.check_benchmarks(self.root), [])

    def test_dated_directory_is_rejected(self):
        self.touch("benchmarks/2026-12-01-study/README.md")
        self.touch("benchmarks/2026-12-01-study/samples.csv")
        problems = policy.check_benchmarks(self.root)
        self.assertEqual(len(problems), 2)
        self.assertTrue(any("benchmarks/2026-12-01-study/README.md" in p for p in problems))
        self.assertTrue(any("benchmarks/2026-12-01-study/samples.csv" in p for p in problems))

    def test_non_markdown_and_nested_files_in_studies_are_rejected(self):
        self.touch("benchmarks/studies/results.csv")
        self.touch("benchmarks/studies/2026-12-01-study/README.md")
        problems = policy.check_benchmarks(self.root)
        self.assertEqual(len(problems), 2)
        self.assertTrue(any("benchmarks/studies/results.csv" in p for p in problems))
        self.assertTrue(any("benchmarks/studies/2026-12-01-study/README.md" in p for p in problems))

    def test_stray_top_level_benchmark_file_is_rejected(self):
        self.touch("benchmarks/run.sh")
        problems = policy.check_benchmarks(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn("benchmarks/run.sh", problems[0])


if __name__ == "__main__":
    unittest.main(verbosity=1)
