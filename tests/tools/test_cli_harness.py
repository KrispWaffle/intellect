"""Check that both CLI harnesses reject sanitizer reports in expected-error cases.

    python tests/tools/test_cli_harness.py SCRATCH_DIR

A fake CLI exits 1 with no stdout and a configurable stderr, like a sanitized
CLI whose report hits a case that expects "exit 1, stderr has 'error:'". The
real harnesses, tools/run_tests.py's cli group and
tests/execution/test_execution_cli.py, run it as a process. An ordinary
application error must still pass those cases; a sanitizer report must fail them.
"""

import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import run_tests as runner  # noqa: E402

SCRATCH = None
ORDINARY = "error: invalid kernel name '1bad'\n"
UBSAN = ("/src/intellect/src/ops.cpp:42:17: runtime error: signed integer overflow: "
         "2147483647 + 1 cannot be represented in type 'int'\n"
         "SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /src/intellect/src/ops.cpp:42:17\n")
ASAN = ("=================================================================\n"
        "==4242==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000014\n"
        "SUMMARY: AddressSanitizer: heap-buffer-overflow /src/intellect/src/ops.cpp:42:17\n")
FAKE_CLI = """import os, sys
sys.stderr.write(os.environ["FAKE_CLI_STDERR"])
sys.exit(1)
"""
# Cases in each harness that expect exit 1, stdout empty and stderr with "error:".
RUNNER_CASES = ["invalid --name", "JIT compiler failure"]
EXECUTION_CASES = ["foreign ASM --run"]


def fake_cli(directory):
    """An executable that runs FAKE_CLI with this Python, on Windows and POSIX."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "fake_cli.py"
    script.write_text(FAKE_CLI)
    if os.name == "nt":
        launcher = directory / "fake_cli.cmd"
        launcher.write_text(f'@"{sys.executable}" "{script}" %*\n@exit /b %ERRORLEVEL%\n')
    else:
        launcher = directory / "fake_cli"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        launcher.chmod(0o755)
    return launcher


def failed_cases(output, cases):
    """{case: its failure line} for each case the harness output reports failed."""
    lines = [line.strip() for line in output.splitlines()]
    return {case: line for case in cases for line in lines if line.startswith(case + ":")}


class CliHarnesses(unittest.TestCase):
    def setUp(self):
        self.cli = fake_cli(SCRATCH / "bin")

    def run_runner(self, stderr):
        """tools/run_tests.py's cli group against the fake CLI; returns its report."""
        report = runner.Report()
        os.environ["FAKE_CLI_STDERR"] = stderr
        try:
            # An unrecognised target and no clang skip every native build, so
            # only the CLI process runs.
            with redirect_stdout(io.StringIO()):
                runner.cli_tests(report, self.cli, SCRATCH / "runner", "unused-cc",
                                 runner.Target("unknown", None, None))
        finally:
            del os.environ["FAKE_CLI_STDERR"]
        (group, status, detail), = report.rows
        self.assertEqual(group, "cli")
        return status, detail

    def run_execution(self, stderr):
        """tests/execution/test_execution_cli.py against the fake CLI, as CTest runs it."""
        r = subprocess.run(
            [sys.executable, str(ROOT / "tests" / "execution" / "test_execution_cli.py"),
             "--cli", str(self.cli), "--cc", "unused-cc", "--scratch", str(SCRATCH / "execution"),
             "--cuda", "1"],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "FAKE_CLI_STDERR": stderr})
        return r.returncode, r.stdout + r.stderr

    def test_ordinary_errors_pass_expected_error_cases(self):
        # The fake fails every other case, so only the expected-error ones are checked.
        status, detail = self.run_runner(ORDINARY)
        self.assertEqual(status, "FAIL", detail)
        self.assertEqual(failed_cases(detail, RUNNER_CASES), {}, detail)
        code, output = self.run_execution(ORDINARY)
        self.assertEqual(code, 1, output)
        self.assertIn("execution.cli:", output)
        self.assertEqual(failed_cases(output, EXECUTION_CASES), {}, output)

    def test_sanitizer_reports_fail_expected_error_cases(self):
        for name, stderr, first_line in [("UBSan", UBSAN, "runtime error: signed integer overflow"),
                                         ("ASan", ASAN, "==4242==ERROR: AddressSanitizer")]:
            with self.subTest(name):
                status, detail = self.run_runner(stderr)
                self.assertEqual(status, "FAIL", detail)
                failed = failed_cases(detail, RUNNER_CASES)
                self.assertEqual(sorted(failed), sorted(RUNNER_CASES), detail)
                for line in failed.values():
                    self.assertIn("sanitizer report:", line)
                    self.assertIn(first_line, line)
                    self.assertNotIn("exit", line)  # exit code and stderr matched
                code, output = self.run_execution(stderr)
                self.assertEqual(code, 1, output)
                failed = failed_cases(output, EXECUTION_CASES)
                self.assertEqual(sorted(failed), sorted(EXECUTION_CASES), output)
                for line in failed.values():
                    self.assertIn("sanitizer report:", line)
                    self.assertIn(first_line, line)
                    self.assertNotIn("exit", line)


class SanitizerReport(unittest.TestCase):
    def test_finds_reports(self):
        self.assertIn("runtime error:", runner.sanitizer_report("", UBSAN))
        self.assertIn("AddressSanitizer", runner.sanitizer_report(ASAN))
        self.assertIn("LeakSanitizer", runner.sanitizer_report(
            "==7==ERROR: LeakSanitizer: detected memory leaks\n"))
        self.assertIn("runtime error:", runner.sanitizer_report(
            "<unknown>: runtime error: load of misaligned address\n"))
        self.assertIn("runtime error:", runner.sanitizer_report(
            "D:\\src\\ops.cpp:3:5: runtime error: shift exponent 40 is too large\r\n"))

    def test_ignores_application_errors(self):
        for text in [ORDINARY, "error: CUDA runtime disabled\n",
                     "error: CUDA runtime error: invalid device ordinal\n",
                     "error: kernel 'runtime' failed\n", "", None]:
            with self.subTest(text=text):
                self.assertIsNone(runner.sanitizer_report(text))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    SCRATCH = Path(sys.argv.pop(1)).resolve()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=1)
