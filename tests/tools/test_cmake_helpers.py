"""Check the registration helpers in cmake/Testing.cmake with throwaway projects.

    python tests/tools/test_cmake_helpers.py --cmake CMAKE --ctest CTEST SCRATCH_DIR

Bad registrations must fail at configure time, and good ones must produce the
CTest properties docs/testing.md promises.
"""

import argparse
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CMAKE = CTEST = SCRATCH = None

PROLOGUE = """cmake_minimum_required(VERSION 3.21)
project(helpers NONE)
include("{testing}")
enable_testing()
add_executable(Python3::Interpreter IMPORTED)
set_target_properties(Python3::Interpreter PROPERTIES IMPORTED_LOCATION "{python}")
set(PY "{python}")
add_custom_target(check)
set(INTELLECT_TEST_SUITES alpha beta)
set(INTELLECT_TEST_LABELS ${{INTELLECT_TEST_SUITES}} unit hardware)
"""


class Helpers(unittest.TestCase):
    count = 0

    def configure(self, body, *options):
        Helpers.count += 1
        source = SCRATCH / f"case{Helpers.count}"
        shutil.rmtree(source, ignore_errors=True)
        source.mkdir(parents=True)
        prologue = PROLOGUE.format(testing=(ROOT / "cmake/Testing.cmake").as_posix(),
                                   python=Path(sys.executable).as_posix())
        (source / "CMakeLists.txt").write_text(prologue + body)
        build = source / "build"
        result = subprocess.run([CMAKE, "-S", source, "-B", build, *options],
                                capture_output=True, text=True)
        return result, build

    def rejected(self, body, message):
        result, _ = self.configure(body)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(" ".join(message.split()), " ".join(result.stderr.split()))

    def inventory(self, body, *options):
        result, build = self.configure(body, *options)
        self.assertEqual(result.returncode, 0, result.stderr)
        shown = subprocess.run([CTEST, "--test-dir", build, "-C", "Release", "--show-only=json-v1"],
                               capture_output=True, text=True, check=True)
        return {t["name"]: (t["command"], {p["name"]: p["value"] for p in t["properties"]})
                for t in json.loads(shown.stdout)["tests"]}, build

    def test_timeout_is_required(self):
        self.rejected('intellect_add_test(t LABELS alpha COMMAND "${PY}")', "TIMEOUT must be a positive")
        self.rejected('intellect_add_test(t TIMEOUT 0 LABELS alpha COMMAND "${PY}")', "TIMEOUT must be a positive")

    def test_labels_are_checked(self):
        self.rejected('intellect_add_test(t TIMEOUT 5 LABELS alpah COMMAND "${PY}")', "unknown label 'alpah'")
        self.rejected('intellect_add_test(t TIMEOUT 5 LABELS unit COMMAND "${PY}")', "LABELS need one of: alpha;beta")

    def test_bad_arguments_are_rejected(self):
        self.rejected("intellect_add_test(t TIMEOUT 5 LABELS alpha)", "no COMMAND")
        self.rejected('intellect_add_test(t TIMEOUT 5 LABELS alpha COMMAND "${PY}" "" y)', "argument 1 is empty")

    def test_properties_working_directory_and_gpu(self):
        tests, build = self.inventory("""
intellect_add_test(plain TIMEOUT 5 LABELS alpha unit COMMAND "${PY}" --flag "a b"
    PROPERTIES PASS_REGULAR_EXPRESSION "x \\\\(y\\\\)" FIXTURES_SETUP f)
intellect_add_test(gpu GPU TIMEOUT 7 LABELS beta WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/w" COMMAND "${PY}")
""")
        command, props = tests["plain"]
        self.assertEqual(command[1:], ["--flag", "a b"])
        self.assertEqual((props["TIMEOUT"], props["LABELS"]), (5, ["alpha", "unit"]))
        self.assertEqual(props["PASS_REGULAR_EXPRESSION"], ["x \\(y\\)"])
        self.assertEqual(props["FIXTURES_SETUP"], ["f"])
        self.assertEqual(Path(props["WORKING_DIRECTORY"]), build.resolve())
        self.assertNotIn("RESOURCE_LOCK", props)
        _, props = tests["gpu"]
        self.assertEqual(props["LABELS"], ["beta", "hardware"])
        self.assertEqual(props["RESOURCE_LOCK"], ["intellect_gpu"])
        self.assertEqual(Path(props["WORKING_DIRECTORY"]), build.resolve() / "w")

    def test_cuda_tests_skip_lock_and_require(self):
        body = """
add_executable(prog IMPORTED)
set_target_properties(prog PROPERTIES IMPORTED_LOCATION "${PY}")
intellect_add_cuda_test(hw prog ARGS --flag TIMEOUT 9 LABELS alpha)
intellect_add_cuda_test(nvrtc prog COMPILE_ONLY ARGS --compile-only TIMEOUT 9 LABELS alpha)
"""
        tests, build = self.inventory(body)
        command, props = tests["hw"]
        self.assertEqual(props["SKIP_RETURN_CODE"], 77)
        self.assertEqual(props["RESOURCE_LOCK"], ["intellect_gpu"])
        self.assertIn("hardware", props["LABELS"])
        self.assertEqual(Path(command[command.index("--bin-dir") + 1]), build.resolve())
        self.assertIn("--hardware", command)
        self.assertNotIn("--require", command)
        self.assertEqual(command[command.index("--") + 2:], ["--flag"])
        command, props = tests["nvrtc"]
        self.assertNotIn("SKIP_RETURN_CODE", props)
        self.assertNotIn("RESOURCE_LOCK", props)
        self.assertNotIn("--hardware", command)
        tests, _ = self.inventory(body, "-DINTELLECT_REQUIRE_CUDA_TESTS=ON")
        command, _ = tests["hw"]
        separator = command.index("--")
        self.assertIn("--require", command[:separator])
        self.assertEqual(command[separator + 2:], ["--require", "--flag"])
        command, _ = tests["nvrtc"]
        self.assertNotIn("--require", command)

    def test_work_dir_is_per_configuration(self):
        tests, _ = self.inventory("""
intellect_test_work_dir(dir some/work)
intellect_add_test(t TIMEOUT 5 LABELS alpha COMMAND "${PY}" --work-root "${dir}")
""", "-DCMAKE_BUILD_TYPE=Release")
        command, _ = tests["t"]
        self.assertTrue(command[-1].endswith("/some/work/Release"), command)


    def test_cuda_runtime_layouts(self):
        for suffix in ('', '/x64'):
            with self.subTest(suffix=suffix):
                body = f'''
include("{(ROOT / 'cmake/CUDA.cmake').as_posix()}")
set(bin "${{CMAKE_BINARY_DIR}}/sdk/bin")
file(MAKE_DIRECTORY "${{bin}}{suffix}")
file(WRITE "${{bin}}{suffix}/nvrtc64_130_0.dll" "runtime")
file(WRITE "${{bin}}{suffix}/nvrtc-builtins64_134.dll" "builtins")
file(WRITE "${{bin}}{suffix}/nvrtc64_130_0.alt.dll" "alternate")
intellect_find_cuda_runtime("${{bin}}" runtime dlls)
file(WRITE "${{CMAKE_BINARY_DIR}}/runtime.txt" "${{runtime}};${{dlls}}")
'''
                result, build = self.configure(body)
                self.assertEqual(result.returncode, 0, result.stderr)
                entries = (build / 'runtime.txt').read_text().split(';')
                self.assertEqual(Path(entries[0]), build / ('sdk/bin' + suffix))
                self.assertEqual(len(entries), 3)
                self.assertFalse(any('.alt.' in entry for entry in entries))

    def test_cuda_runtime_requires_a_complete_pair_in_one_directory(self):
        body = f'''
include("{(ROOT / 'cmake/CUDA.cmake').as_posix()}")
set(bin "${{CMAKE_BINARY_DIR}}/sdk/bin")
file(MAKE_DIRECTORY "${{bin}}/x64")
file(WRITE "${{bin}}/nvrtc64_130_0.dll" "runtime")
file(WRITE "${{bin}}/x64/nvrtc-builtins64_134.dll" "builtins")
intellect_find_cuda_runtime("${{bin}}" runtime dlls)
'''
        self.rejected(body, 'Cannot locate both NVRTC and NVRTC builtins DLLs')

    def test_cuda_runner_uses_resolved_runtime_directory(self):
        tests, build = self.inventory('''
set(CUDAToolkit_BIN_DIR "${CMAKE_BINARY_DIR}/sdk/bin")
set(INTELLECT_CUDA_RUNTIME_DIR "${CUDAToolkit_BIN_DIR}/x64")
add_executable(prog IMPORTED)
set_target_properties(prog PROPERTIES IMPORTED_LOCATION "${PY}")
intellect_add_cuda_test(hw prog TIMEOUT 9 LABELS alpha)
''')
        command, _ = tests['hw']
        self.assertEqual(Path(command[command.index('--bin-dir') + 1]), build / 'sdk/bin/x64')


def main():
    global CMAKE, CTEST, SCRATCH
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cmake", default=shutil.which("cmake"))
    parser.add_argument("--ctest", default=shutil.which("ctest"))
    parser.add_argument("scratch", type=Path)
    args, rest = parser.parse_known_args()
    CMAKE, CTEST, SCRATCH = args.cmake, args.ctest, args.scratch.resolve()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[sys.argv[0], *rest], verbosity=1)


if __name__ == "__main__":
    main()
