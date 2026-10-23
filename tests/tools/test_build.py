"""Checks the compatibility wrapper and its build-directory safety rules.

    python tests/tools/test_build.py SCRATCH_DIR
"""

import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import build

SCRATCH = None


class BuildDirSafety(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=SCRATCH)).resolve()
        for name in ["src", "tools", "tests", "cmake", ".git", "docs"]:
            (self.root / name).mkdir()
        self.source = self.root / "src" / "main.cpp"
        self.source.write_text("int main() {}\n")
        (self.root / "docs" / "notes.md").write_text("keep\n")

    def tearDown(self):
        shutil.rmtree(self.root)

    def resolve(self, value):
        return build.resolve_build_dir(value, self.root)

    def test_rejects_root_outside_and_protected(self):
        for value in [".", "..", str(self.root.parent / "elsewhere"), "src", "src/out",
                      "tools", "tests", "tests/out", "cmake", ".git", ".git/objects",
                      "build/../src"]:
            with self.subTest(value=value):
                self.assertRaises(build.Failure, self.resolve, value)

    def test_rejects_existing_file(self):
        (self.root / "file").write_text("x")
        self.assertRaises(build.Failure, self.resolve, "file")

    def test_accepts_new_and_nested_dirs(self):
        self.assertEqual(self.resolve("build"), self.root / "build")
        self.assertEqual(self.resolve(".enma/lane/build"), self.root / ".enma/lane/build")

    def test_claim_refuses_foreign_dir_and_clean_refuses_unmarked(self):
        docs = self.resolve("docs")
        self.assertRaises(build.Failure, build.claim_build_dir, docs)
        self.assertRaises(build.Failure, build.remove_build_dir, docs)
        self.assertFalse((docs / build.MARKER).exists())
        self.assertTrue((docs / "notes.md").is_file())

    def test_claim_then_clean_round_trip(self):
        out = self.resolve("build")
        build.claim_build_dir(out)
        (out / "obj").mkdir()
        self.assertTrue(build.remove_build_dir(out))
        self.assertFalse(out.exists())
        self.assertFalse(build.remove_build_dir(out))

    def test_adopts_legacy_build_dir_with_only_own_outputs(self):
        out = self.root / "build"
        (out / "obj").mkdir(parents=True)
        (out / "intellect.exe").write_text("")
        build.claim_build_dir(out)
        self.assertTrue((out / build.MARKER).is_file())

    def test_source_tree_survives(self):
        for value in ["src", "."]:
            with self.subTest(value=value):
                with self.assertRaises(build.Failure):
                    build.remove_build_dir(self.resolve(value))
        self.assertTrue(self.source.is_file())



class CMakeWrapper(unittest.TestCase):
    def args(self, **changes):
        args = dict(build_dir="build/cmake", config="Debug", generator=None,
                    cxx=None, cc=None, clang=None, require_llvm=False, jobs=2)
        args.update(changes)
        return types.SimpleNamespace(**args)

    def test_build_and_test_delegate_to_cmake_and_ctest(self):
        out = Path(SCRATCH) / "wrapper output"
        commands = []
        with mock.patch.object(build, "resolve_build_dir", return_value=out), \
                mock.patch.object(build, "claim_build_dir"), \
                mock.patch.object(build, "tool", side_effect=lambda name: name), \
                mock.patch.object(build, "run", side_effect=commands.append):
            build.test(self.args(config="Release"))
        self.assertEqual([c[0] for c in commands], ["cmake", "cmake", "ctest"])
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", commands[0])
        self.assertIn("-DBUILD_TESTING=ON", commands[0])
        self.assertEqual(commands[1][1:3], ["--build", out])
        self.assertIn("--parallel", commands[1])
        self.assertEqual(commands[2][1:3], ["--test-dir", out])
        self.assertIn("--no-tests=error", commands[2])
        self.assertIn("Release", commands[2])

    def test_compiler_paths_are_single_arguments_and_requirement_is_forwarded(self):
        commands = []
        clang = str(Path(SCRATCH) / "LLVM with spaces" / "clang.exe")
        with mock.patch.object(build, "resolve_build_dir", return_value=Path(SCRATCH)), \
                mock.patch.object(build, "claim_build_dir"), \
                mock.patch.object(build, "tool", return_value="cmake"), \
                mock.patch.object(build.shutil, "which", side_effect=lambda name: name), \
                mock.patch.object(build, "run", side_effect=commands.append):
            build.configure(self.args(clang=clang, require_llvm=True, generator="Ninja"))
        self.assertIn(f"-DINTELLECT_CLANG={clang}", commands[0])
        self.assertIn("-DINTELLECT_REQUIRE_LLVM=ON", commands[0])
        self.assertEqual(commands[0][-4:-2], ["-G", "Ninja"])

    def test_failure_stops_before_ctest(self):
        with mock.patch.object(build, "build", side_effect=build.Failure("build failed")), \
                mock.patch.object(build, "run") as run:
            self.assertRaises(build.Failure, build.test, self.args())
        run.assert_not_called()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    SCRATCH = Path(sys.argv.pop(1))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=1)
