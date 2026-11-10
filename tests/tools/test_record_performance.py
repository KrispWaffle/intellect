"""Check that performance captures fingerprint every benchmark source.

    python tests/tools/test_record_performance.py SCRATCH_DIR

The benchmarks compile the host references and numeric corpus in
tests/support/, so a change there during a capture must be reported.
No CUDA toolkit, GPU or benchmark executable is needed.
"""
import importlib.util
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "record_performance", ROOT / "scripts/record_performance.py")
record = importlib.util.module_from_spec(spec)
spec.loader.exec_module(record)

SCRATCH = None
BENCHMARK_DEPENDENCIES = ("tests/support/numeric_cases.cpp", "tests/support/numeric_cases.hpp",
                          "tests/support/reference.hpp")


class SourceCapture(unittest.TestCase):
    def setUp(self):
        self.root = SCRATCH / self.id().rsplit(".", 1)[-1]
        shutil.rmtree(self.root, ignore_errors=True)
        for relative in ("CMakeLists.txt", "src/graph.cpp", "examples/benchmarks/cuda_bench.cpp",
                         "cmake/Testing.cmake", *BENCHMARK_DEPENDENCIES):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"// {relative}\n", encoding="utf-8")
        self.binary = self.root / "bench.exe"
        self.binary.write_bytes(b"benchmark")

    def manifest(self):
        return {"source_sha256": record.sources(),
                "binaries": {"bench": {"path": str(self.binary),
                                       "sha256": record.digest(self.binary)}}}

    def finish(self, manifest):
        with redirect_stdout(StringIO()):
            record.finish_capture(manifest)
        return manifest

    def test_repository_benchmark_dependencies_are_fingerprinted(self):
        captured = record.sources()
        for relative in BENCHMARK_DEPENDENCIES:
            self.assertIn(str(Path(relative)), captured)

    def test_unchanged_sources_are_reported_unchanged(self):
        with mock.patch.object(record, "ROOT", self.root):
            manifest = self.finish(self.manifest())
        self.assertTrue(manifest["sources_unchanged_during_run"])
        self.assertEqual(manifest["changed_sources_during_run"], [])
        self.assertTrue(manifest["complete"])

    def test_changed_benchmark_dependency_is_reported(self):
        for relative in BENCHMARK_DEPENDENCIES:
            with self.subTest(relative=relative), mock.patch.object(record, "ROOT", self.root):
                manifest = self.manifest()
                path = self.root / relative
                original = path.read_text(encoding="utf-8")
                path.write_text(original + "// edited during capture\n", encoding="utf-8")
                try:
                    self.finish(manifest)
                finally:
                    path.write_text(original, encoding="utf-8")
                self.assertFalse(manifest["sources_unchanged_during_run"])
                self.assertEqual(manifest["changed_sources_during_run"],
                                 [str(Path(relative))])
                self.assertIn("source_warning", manifest)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: test_record_performance.py SCRATCH_DIR")
    SCRATCH = Path(sys.argv.pop(1)).resolve()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    unittest.main()
