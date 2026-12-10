"""Unit tests for scripts/verify.py (path selection, CTest command building, and locks)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import verify  # noqa: E402


class VerifySelectionTests(unittest.TestCase):
    def test_single_compiler_file_selects_cpu_labels_without_hardware(self):
        plan = verify.select_plan(["src/compiler/kernel.cpp"])
        self.assertEqual(plan["labels"], ["backend", "deep", "fuzz", "schedule", "source", "unit"])
        self.assertEqual(plan["run_labels"], ["backend", "deep", "fuzz", "schedule", "source", "unit"])
        self.assertFalse(plan["needs_hardware"])
        self.assertFalse(plan["docs_changed"])

    def test_program_plan_adds_execution_to_compiler_labels(self):
        plan = verify.select_plan(["src/compiler/program_plan.cpp"])
        self.assertIn("execution", plan["run_labels"])
        self.assertIn("unit", plan["run_labels"])
        self.assertFalse(plan["needs_hardware"])

    def test_cuda_change_sets_hardware_and_strips_it_from_run_labels(self):
        plan = verify.select_plan(["src/backends/cuda/runtime.cpp"])
        self.assertTrue(plan["needs_hardware"])
        self.assertEqual(plan["run_labels"], ["cuda"])
        cmd = verify.build_ctest_command("debug", plan["run_labels"], plan["needs_hardware"])
        self.assertIn("-L", cmd)
        self.assertEqual(cmd[cmd.index("-L") + 1], "^(cuda)$")
        self.assertNotIn("-LE", cmd)

    def test_cpu_only_ctest_command_excludes_hardware_and_anchors_labels(self):
        cmd = verify.build_ctest_command("debug", ["cli", "viz"], False, parallel=4)
        self.assertEqual(cmd[cmd.index("-L") + 1], "^(cli|viz)$")
        self.assertEqual(cmd[cmd.index("-LE") + 1], "^hardware$")

    def test_glob_stays_within_one_directory(self):
        self.assertTrue(verify.pattern_matches("src/compiler/program_plan*", "src/compiler/program_plan.cpp"))
        self.assertFalse(verify.pattern_matches("src/compiler/program_plan*", "src/compiler/sub/program_plan.cpp"))

    def test_docs_and_root_markdown_require_no_ctest_labels(self):
        plan = verify.select_plan(["AGENTS.md", "README.md", "benchmarks/studies/2026-11-15-fma.md"])
        self.assertEqual(plan["run_labels"], [])
        self.assertFalse(plan["docs_changed"])

        doc_plan = verify.select_plan(["docs/operations.md"])
        self.assertEqual(doc_plan["run_labels"], [])
        self.assertTrue(doc_plan["docs_changed"])

        testing_doc_plan = verify.select_plan(["docs/testing.md"])
        self.assertEqual(testing_doc_plan["run_labels"], ["tools"])
        self.assertTrue(testing_doc_plan["docs_changed"])

    def test_full_suite_command_omits_label_filters(self):
        cmd = verify.build_ctest_command("debug", [], True, full=True)
        self.assertNotIn("-L", cmd)
        self.assertNotIn("-LE", cmd)

    def test_empty_run_labels_without_full_is_rejected(self):
        with self.assertRaises(ValueError):
            verify.build_ctest_command("debug", [], False, full=False)


class VerifyLockTests(unittest.TestCase):
    def test_stale_wanted_file_is_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_dir = Path(directory)
            wanted = lock_dir / verify.WANTED_NAME
            wanted.write_text("999999\n", encoding="utf-8")
            os.utime(wanted, (0, 0))
            verify.wait_for_quiet_wanted(lock_dir, fresh_seconds=60, now_fn=lambda: 1000.0)
            self.assertFalse(wanted.exists())

    def test_fresh_wanted_file_waits_until_cleared(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_dir = Path(directory)
            wanted = lock_dir / verify.WANTED_NAME
            wanted.write_text("1234\n", encoding="utf-8")
            sleeps = []

            def fake_sleep(seconds):
                sleeps.append(seconds)
                wanted.unlink()

            verify.wait_for_quiet_wanted(
                lock_dir,
                fresh_seconds=3600,
                poll_seconds=5,
                now_fn=lambda: wanted.stat().st_mtime + 10,
                sleep_fn=fake_sleep,
            )
            self.assertEqual(sleeps, [5])

    def test_acquire_and_release_wanted_respects_owner_pid(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_dir = Path(directory)
            wanted = verify.acquire_wanted_file(lock_dir)
            self.assertEqual(wanted.read_text(encoding="utf-8").strip(), str(os.getpid()))
            wanted.write_text("0\n", encoding="utf-8")
            verify.release_wanted_file(wanted)
            self.assertTrue(wanted.exists())
            wanted.write_text(f"{os.getpid()}\n", encoding="utf-8")
            verify.release_wanted_file(wanted)
            self.assertFalse(wanted.exists())

    def test_quiet_exec_runs_command_and_cleans_wanted_file(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_dir = Path(directory)
            rc = verify.quiet_exec([sys.executable, "-c", "import sys; sys.exit(0)"], lock_dir=lock_dir)
            self.assertEqual(rc, 0)
            self.assertFalse((lock_dir / verify.WANTED_NAME).exists())


if __name__ == "__main__":
    unittest.main(verbosity=1)
