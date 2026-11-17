"""Benchmark comparisons must not disguise incompatible runs or missing coverage."""

import copy
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("report", ROOT / "scripts/report_benchmarks.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
sys.path.insert(0, str(ROOT / "scripts"))
from publish_benchmarks import save_history


def capture(ms=2.0, case="matmul"):
    return {"cpu": {
        "rows": {("cpu", case, "llvm", "scalar", "call", "call_ms"):
                 {"ms": ms, "shape": ("42", "[4,4];[4,4]", "[4,4]"), "source": "a",
                  "stages": 1, "scratch_bytes": 0}},
        "signature": {"machine": "machine-a", "settings": {"samples": 15}, "compiler": "compiler-a"},
        "commit": "0123456789abcdef", "dirty": False, "suite": "smoke", "samples": 15}}


def measurement(run):
    return next(iter(run["cpu"]["rows"].values()))


class ComparisonTests(unittest.TestCase):
    def test_regression_is_reported_without_failing(self):
        now, old = capture(3), capture(2)
        rows, notes = report.compare(now, old)
        self.assertEqual(rows[0]["change_percent"], 50)
        self.assertEqual(rows[0]["status"], "compared")
        self.assertFalse(notes)
        self.assertIn("+50.0%", report.summary(now, old, rows, notes))

    def test_changed_machine_compiler_or_samples_withholds_percentage(self):
        for key in ("machine", "compiler", "settings"):
            with self.subTest(key=key):
                now, old = capture(), capture()
                now["cpu"]["signature"][key] = "changed"
                rows, notes = report.compare(now, old)
                self.assertEqual(rows[0]["status"], "incompatible")
                self.assertEqual(rows[0]["change_percent"], "")
                self.assertIn(key, notes[0])

    def test_same_case_name_with_changed_shape_is_not_compared(self):
        now, old = capture(), capture()
        measurement(now)["shape"] = ("42", "[8,8];[8,8]", "[8,8]")
        self.assertEqual(report.compare(now, old)[0][0]["status"], "incompatible")

    def test_changed_code_and_plan_are_visible_and_still_comparable(self):
        now, old = capture(), capture()
        measurement(now).update(source="b", stages=2, scratch_bytes=64)
        rows, notes = report.compare(now, old)
        self.assertEqual(rows[0]["status"], "compared")
        self.assertTrue(rows[0]["source_changed"])
        self.assertEqual((rows[0]["stages"], rows[0]["baseline_stages"]), (2, 1))
        self.assertEqual((rows[0]["scratch_bytes"], rows[0]["baseline_scratch_bytes"]), (64, 0))
        self.assertIn("Generated source changed in 1 configurations", report.summary(now, old, rows, notes))

    def test_added_and_removed_measurements_cannot_disappear(self):
        rows, _ = report.compare(capture(case="new"), capture(case="old"))
        self.assertEqual({r["case"]: r["status"] for r in rows}, {"new": "added", "old": "removed"})

    def test_zero_baseline_has_no_infinite_percentage(self):
        row = report.compare(capture(), capture(0))[0][0]
        self.assertEqual(row["status"], "zero baseline")
        self.assertEqual(row["change_percent"], "")

    def test_first_run_needs_no_baseline(self):
        now = capture()
        rows, notes = report.compare(now)
        self.assertEqual(rows[0]["status"], "measured")
        self.assertIn("No baseline selected", report.summary(now, None, rows, notes))

    def test_missing_capture_cannot_produce_a_success_report(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaises(AssertionError):
                report.load_capture(Path(scratch), "cpu", {})

    def test_whole_cpu_special_case_omission_cannot_produce_report(self):
        fixture = report.checks.CaptureArtifactTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        directory, _, _ = fixture.fixture(cpu=True)
        rows = report.checks.read_csv(directory / "special.csv")
        rows = [r for r in rows if r["case"] != "tail-sum-37x37-axis0"]
        with (directory / "special.csv").open("w", newline="") as stream:
            writer = report.csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config = report.read_json(directory / "config.json")
        config["special_configurations"] = len(rows)
        (directory / "config.json").write_text(json.dumps(config))
        fixture.save_manifest(directory)
        with self.assertRaisesRegex(AssertionError, "special configuration coverage"):
            report.load_capture(directory.parent.parent, "cpu", {})

    def test_toolchain_signature_ignores_paths_but_tracks_binary_and_flags(self):
        manifest = {"build_provenance": {"configuration": "Release", "generator": "VS",
                    "compiler": {"id": "MSVC", "version": "19.51", "sha256": "host"}},
                    "cmake_cache": {"CMAKE_CXX_FLAGS_RELEASE": "/O2"},
                    "jit": {"flags": ["-O2"], "compilers": {"--cc": {
                        "version": ["gcc 15"], "sha256": "gcc", "path": "old/bin", "mtime_ns": 1}}}}
        config = {"samples": 15}
        original = report.signature("pc", manifest, config, "cpu")
        moved = copy.deepcopy(manifest)
        moved["jit"]["compilers"]["--cc"].update(path="new/bin", mtime_ns=2)
        self.assertEqual(original, report.signature("pc", moved, config, "cpu"))
        moved["jit"]["compilers"]["--cc"]["sha256"] = "different compiler"
        self.assertNotEqual(original, report.signature("pc", moved, config, "cpu"))
        manifest["cmake_cache"]["CMAKE_CXX_FLAGS_RELEASE"] = "/Od"
        self.assertNotEqual(original, report.signature("pc", manifest, config, "cpu"))


class HistoryTests(unittest.TestCase):
    def test_history_retains_reports_and_newest_run_stays_on_front_page(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            results, history = root / "results", root / "history"
            results.mkdir()
            history.mkdir()
            (results / "summary.md").write_text("# Local benchmarks\nValidated report.\n")
            (results / "measurements.csv").write_text("device,current_ms\ncpu,2\n")
            (results / "machine.json").write_text(json.dumps({"runner": "test-pc"}))
            for device in ("cpu", "cuda"):
                (results / device / "results").mkdir(parents=True)
                (results / device / "capture.json").write_text("{}")
            (results / "cpu/results/config.json").write_text(json.dumps({"suite": "smoke", "samples": 15}))
            for run_id, attempt in (("200", "1"), ("100", "1"), ("200", "2"), ("200", "2")):
                save_history(results, history, "owner/repo", run_id, attempt, "a" * 40, "main")
            entries = report.read_json(history / "runs.json")
            self.assertEqual([e["id"] for e in entries], ["200-2", "200-1", "100-1"])
            self.assertIn("Latest: [run 200, attempt 2]", (history / "README.md").read_text())
            for item in entries:
                self.assertTrue((history / "runs" / item["id"] / "measurements.csv").is_file())
                self.assertTrue((history / "runs" / item["id"] / "cpu-capture.json").is_file())
            with self.assertRaisesRegex(ValueError, "invalid run identity"):
                save_history(results, history, "owner/repo", "../outside", "1", "a" * 40, "main")


class CapturePresetTests(unittest.TestCase):
    def test_auto_cuda_uses_resolved_build_support(self):
        capture_tool = report.checks._capture
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            arguments = ["capture", "--build-dir", str(root), "--output-dir", str(root / "output")]
            for enabled in (False, True):
                (root / "CMakeCache.txt").write_text(
                    "INTELLECT_ENABLE_CUDA:STRING=AUTO\nINTELLECT_CUDA_ENABLED:INTERNAL=" +
                    ("ON" if enabled else "OFF") + "\n")
                with patch.object(capture_tool, "ROOT", root), patch.object(sys, "argv", arguments), \
                     patch.object(capture_tool, "source_paths", return_value=[]), \
                     patch.object(capture_tool, "build_provenance", side_effect=RuntimeError("past CUDA gate")), \
                     redirect_stderr(io.StringIO()):
                    if enabled:
                        with self.assertRaisesRegex(RuntimeError, "past CUDA gate"):
                            capture_tool.main()
                    else:
                        with self.assertRaises(SystemExit) as caught:
                            capture_tool.main()
                        self.assertEqual(caught.exception.code, 2)

    def test_nvrtc_metadata_covers_the_current_runtime_flags(self):
        runtime = (ROOT / "src/backends/cuda/jit.cpp").read_text()
        options = report.checks._capture.nvrtc_options
        self.assertEqual(options(runtime, 86), ["--gpu-architecture=compute_86", "--fmad=false",
                                               "--ftz=false", "--prec-div=true", "--std=c++11"])
        changed = runtime.replace('"--std=c++11"', '"--std=c++17", "--use_fast_math"')
        self.assertEqual(options(changed, 86)[-2:], ["--std=c++17", "--use_fast_math"])
        with self.assertRaisesRegex(RuntimeError, "NVRTC option layout changed"):
            options(runtime.replace('"--std=c++11"', 'dynamic_flag.c_str()'), 86)
        with self.assertRaisesRegex(RuntimeError, "NVRTC option layout changed"):
            options(runtime.replace("cuda_detail::nvrtc_options(id.compute_target);", "other_options();"), 86)

    def test_jit_metadata_covers_the_current_runtime_flags(self):
        jit = report.checks._capture.jit_metadata(["--backend", "c", "--cc", sys.executable])
        self.assertEqual(jit["flags"], ["-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off",
                                        "-fno-math-errno"])
        self.assertEqual(list(jit["compilers"]), ["--cc"])

    def test_cuda_gate_accepts_cmake_true_values_and_rejects_disabled_builds(self):
        capture_tool = report.checks._capture
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            arguments = ["capture", "--build-dir", str(root), "--output-dir", str(root / "output")]
            for value, enabled in [(v, True) for v in ("ON", "TRUE", "true", "1", "YES", "Y")] + \
                                  [(v, False) for v in ("OFF", "FALSE", "false", "0", "NO", "N", "", "X-NOTFOUND")]:
                with self.subTest(value=value):
                    (root / "CMakeCache.txt").write_text("INTELLECT_ENABLE_CUDA:BOOL=" + value + "\n")
                    with patch.object(capture_tool, "ROOT", root), patch.object(sys, "argv", arguments), \
                         patch.object(capture_tool, "source_paths", return_value=[]), \
                         patch.object(capture_tool, "build_provenance", side_effect=RuntimeError("past CUDA gate")), \
                         redirect_stderr(io.StringIO()):
                        if enabled:
                            with self.assertRaisesRegex(RuntimeError, "past CUDA gate"):
                                capture_tool.main()
                        else:
                            with self.assertRaises(SystemExit) as caught:
                                capture_tool.main()
                            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
