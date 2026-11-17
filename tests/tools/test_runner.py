"""Check generated-kernel routing, test failures, and artifact safety.

    python tests/tools/test_runner.py SCRATCH_DIR

The fake C compilers write ELF, COFF, or Mach-O headers so ABI routing can be
checked without having each platform's toolchain installed.
"""

import io
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import run_tests as runner  # noqa: E402

SCRATCH = None


def elf_header(machine, elf_class=2):
    return (b"\x7fELF" + bytes([elf_class, 1, 1]) + bytes(9) + (1).to_bytes(2, "little")
            + machine.to_bytes(2, "little") + bytes(44))


def coff_header(machine):
    return machine.to_bytes(2, "little") + bytes(62)


def macho_header(cpu):
    return b"\xcf\xfa\xed\xfe" + cpu.to_bytes(4, "little") + bytes(56)


TARGETS = {
    "x86_64-w64-mingw32": (coff_header(0x8664), ("COFF", "x86-64"),
                           {"asm-windows", "asm-sysv"}),
    "x86_64-pc-linux-gnu": (elf_header(62), ("ELF", "x86-64"), {"asm-sysv"}),
    "x86_64-apple-darwin23.0.0": (macho_header(0x01000007), ("Mach-O", "x86-64"),
                                  set()),
    "arm64-apple-darwin23.0.0": (macho_header(0x0100000C), ("Mach-O", "arm64"), set()),
    "aarch64-linux-gnu": (elf_header(183), ("ELF", "aarch64"), set()),
    "x86_64-linux-gnux32": (elf_header(62, elf_class=1), ("ELF", "x32"), set()),
    "aarch64-w64-mingw32": (coff_header(0xAA64), ("COFF", "arm64"), set()),
    "i686-w64-mingw32": (coff_header(0x14C), ("COFF", "i386"), set()),
    "mystery-unknown-none": (b"\x00LLVM bitcode?" + bytes(50), (None, None), set()),
}


def ok(stdout="", stderr=""):
    return types.SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)


def write_generated(artifacts):
    for group, ext in runner.GENERATED.items():
        directory = artifacts / group
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "driver.c").write_text("int main(void) { return 0; }\n")
        (directory / runner.CHECKS).write_text("174\n")
        (directory / ("kernel" + ext)).write_text("generated kernel\n")


def ready_artifacts(artifacts):
    runner.reset_artifacts(artifacts)
    write_generated(artifacts)
    (artifacts / runner.READY).write_text("unit passed\n")


def arguments(group, artifacts, **changes):
    values = dict(group=group, artifacts=str(artifacts), cc="gcc", clang=None,
                  require_llvm=False, tests="intellect_tests", cli="intellect")
    values.update(changes)
    return types.SimpleNamespace(**values)


class FakeToolchain:
    """Stands in for subprocess.run: a C compiler for one target, the CLI and
    the test binary. Records every command."""

    def __init__(self, triple, header):
        self.triple, self.header, self.calls = triple, header, []

    def __call__(self, args, cwd=None, **kwargs):
        args = [str(a) for a in args]
        self.calls.append(args)
        tool = Path(args[0]).name
        if args[1:] == ["-dumpmachine"]:
            return ok(self.triple + "\n")
        if "probe.c" in args:
            Path(cwd, args[args.index("-o") + 1]).write_bytes(self.header)
            return ok()
        if tool.startswith("intellect_tests"):
            write_generated(Path(args[args.index("--artifacts") + 1]))
            return ok("1 checks passed, 0 failed\n")
        if tool.startswith("intellect"):
            target = args[args.index("--output") + 1:][:1] if "--output" in args else []
            if target and Path(target[0]).parent.is_dir():
                Path(target[0]).write_text("forward_pass")
            stderr = ""
            if "--bindings" in args:
                stderr = "".join(f"arg{i} {r} {n} float32 shape=[3] bytes=12\n"
                                 for i, (r, n) in enumerate([("input", "x"), ("input", "w"),
                                                             ("input", "b"), ("output", "out")]))
            return ok(stderr=stderr)
        if tool.startswith("neuron_"):
            return ok("0.85 0.3 -1.65\n")
        return ok()

    def cli_asm_abis(self):
        return [a[a.index("--abi") + 1] if "--abi" in a else "native"
                for a in self.calls
                if Path(a[0]).name == "intellect" and "asm" in a and "--output" in a]

    def compiled_asm(self):
        return [a for a in self.calls if any(x.endswith("neuron.s") for x in a[1:])
                and Path(a[0]).name == "gcc"]


class Routing(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp(dir=SCRATCH)).resolve()

    def tearDown(self):
        shutil.rmtree(self.scratch)

    def run_test_command(self, triple):
        """Run C/assembly groups against a fake toolchain and record routing."""
        fake = FakeToolchain(triple, TARGETS[triple][0])
        dispatched, rows = [], {}
        out = self.scratch / "artifacts"
        ready_artifacts(out)
        with mock.patch.object(runner.subprocess, "run", fake), \
                mock.patch.object(runner, "run_group", side_effect=lambda report, group, *args: dispatched.append(group)), \
                redirect_stdout(io.StringIO()):
            for group in ("c", "asm-windows", "asm-sysv"):
                report = runner.Report()
                code = runner.execute(arguments(group, out), report)
                self.assertEqual(code, 0 if group in dispatched else 77)
                rows.update({g: (s, d) for g, s, d in report.rows})
        return dispatched, rows

    def test_object_format_from_header(self):
        for triple, (header, expected, _) in TARGETS.items():
            with self.subTest(triple=triple):
                self.assertEqual(runner.object_format(header), expected)
        self.assertEqual(runner.object_format(b""), (None, None))
        bigobj = b"\x00\x00\xff\xff\x02\x00" + (0x8664).to_bytes(2, "little") + bytes(56)
        self.assertEqual(runner.object_format(bigobj), ("COFF", "x86-64"))

    def test_asm_groups_follow_object_format(self):
        for triple, (_, (fmt, arch), runs) in TARGETS.items():
            with self.subTest(triple=triple):
                dispatched, rows = self.run_test_command(triple)
                self.assertEqual(set(dispatched) & {"asm-windows", "asm-sysv"}, runs)
                self.assertIn("c", dispatched)
                for group in {"asm-windows", "asm-sysv"} - runs:
                    status, detail = rows[group]
                    self.assertEqual(status, "SKIP", f"{group}: {detail}")
                    self.assertIn(triple, detail)
                for group in runs:
                    self.assertNotIn(group, rows)

    def test_skip_reasons_name_the_cause(self):
        _, rows = self.run_test_command("x86_64-pc-linux-gnu")
        self.assertIn("COFF-only", rows["asm-windows"][1])
        _, rows = self.run_test_command("x86_64-apple-darwin23.0.0")
        self.assertIn("Mach-O", rows["asm-sysv"][1])
        _, rows = self.run_test_command("aarch64-linux-gnu")
        self.assertIn("not x86-64", rows["asm-sysv"][1])

    def test_probe_compile_failure_fails_instead_of_skipping(self):
        fake = FakeToolchain("x86_64-pc-linux-gnu", b"")
        fake_run = lambda args, cwd=None, **kw: (
            types.SimpleNamespace(returncode=1, stdout="", stderr="cc1: error")
            if "probe.c" in [str(a) for a in args] else fake(args, cwd, **kw))
        with mock.patch.object(runner.subprocess, "run", fake_run):
            self.assertRaises(runner.Failure, runner.compiler_target, "gcc", self.scratch)

    def test_backend_probes_use_separate_directories(self):
        out = self.scratch / "artifacts"
        ready_artifacts(out)
        with mock.patch.object(runner, "compiler_target", return_value=runner.Target("arm", "ELF", "arm")) as probe, \
                mock.patch.object(runner, "cli_tests"), redirect_stdout(io.StringIO()):
            for group in ("asm-windows", "asm-sysv", "cli"):
                runner.execute(arguments(group, out))
        paths = [call.args[1] for call in probe.call_args_list]
        self.assertEqual(len(set(paths)), 3)

    def run_cli_tests(self, triple):
        fake = FakeToolchain(triple, TARGETS[triple][0])
        report = runner.Report()
        with mock.patch.object(runner.subprocess, "run", fake), \
                redirect_stdout(io.StringIO()):
            target = runner.compiler_target("gcc", self.scratch / "probe")
            runner.cli_tests(report, self.scratch / "intellect", self.scratch / "cli",
                            "gcc", target)
        return fake, report.rows[0]

    def test_cli_asm_uses_the_c_compilers_abi(self):
        for triple, abi in [("x86_64-w64-mingw32", "windows"),
                            ("x86_64-pc-linux-gnu", "sysv")]:
            with self.subTest(triple=triple):
                fake, (_, _, detail) = self.run_cli_tests(triple)
                self.assertEqual(fake.cli_asm_abis(), [abi])
                self.assertEqual(len(fake.compiled_asm()), 1)
                ran = [a for a in fake.calls if Path(a[0]).name.startswith("neuron_asm")]
                self.assertEqual(len(ran), 1)
                self.assertNotIn("via asm", detail)
                self.assertNotIn("SKIP neuron example via asm", detail)

    def test_cli_skips_asm_build_on_incompatible_targets(self):
        for triple in ["x86_64-apple-darwin23.0.0", "aarch64-linux-gnu",
                       "x86_64-linux-gnux32", "mystery-unknown-none"]:
            with self.subTest(triple=triple):
                fake, (_, _, detail) = self.run_cli_tests(triple)
                self.assertEqual(fake.cli_asm_abis(), [])
                self.assertEqual(fake.compiled_asm(), [])
                self.assertIn("SKIP matmul JIT asm", detail)
                self.assertIn("SKIP neuron example via asm", detail)


class ArtifactSafety(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp(dir=SCRATCH)).resolve()
        self.root = self.scratch / "project"
        self.root.mkdir()
        (self.root / "src").mkdir()
        self.source = self.root / "src" / "main.cpp"
        self.source.write_text("keep\n")

    def tearDown(self):
        shutil.rmtree(self.scratch)

    def test_rejects_project_ancestors_and_protected_directories(self):
        for path in [self.root, self.scratch, self.root / "src", self.root / "tools" / "out",
                     self.root / "tests" / "out", self.root / "examples" / "out",
                     self.root / "scripts" / "out",
                     self.root / ".git" / "objects", self.root / "build" / ".." / "src"]:
            with self.subTest(path=path):
                self.assertRaises(runner.Failure, runner.reset_artifacts, path, self.root)
        self.assertEqual(self.source.read_text(), "keep\n")

    def test_rejects_relative_path_and_existing_file(self):
        self.assertRaises(runner.Failure, runner.resolve_artifacts, "artifacts", self.root)
        self.assertRaises(runner.Failure, runner.resolve_artifacts, self.source, self.root)

    def test_rejects_nonempty_unowned_directory(self):
        path = self.scratch / "external-cmake-build"
        path.mkdir()
        cache = path / "CMakeCache.txt"
        cache.write_text("keep\n")
        self.assertRaises(runner.Failure, runner.reset_artifacts, path, self.root)
        self.assertEqual(cache.read_text(), "keep\n")
        self.assertFalse((path / runner.MARKER).exists())

    def test_rejects_wrong_marker(self):
        path = self.scratch / "artifacts"
        path.mkdir()
        (path / runner.MARKER).write_text("unrelated\n")
        self.assertRaises(runner.Failure, runner.reset_artifacts, path, self.root)

    def test_external_artifacts_are_owned_and_stale_files_are_cleared(self):
        path = self.scratch / "external-cmake-build" / "test-artifacts"
        runner.reset_artifacts(path, self.root)
        self.assertTrue(runner.owned(path))
        (path / "old-kernel.c").write_text("stale\n")
        (path / runner.READY).write_text("old result\n")
        runner.reset_artifacts(path, self.root)
        self.assertEqual([entry.name for entry in path.iterdir()], [runner.MARKER])


class GroupCompilation(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp(dir=SCRATCH)).resolve()

    def tearDown(self):
        shutil.rmtree(self.scratch)

    def driver_object(self, args, cc, flags, workdir):
        """Check an -O0 driver compile; return the object it writes."""
        self.assertEqual(args[:-1], [cc, *flags, *runner.JIT_FLOAT_FLAGS, "-O0", "-c", "driver.c", "-o"])
        self.assertIn(workdir, Path(args[-1]).parents)
        return args[-1]

    def combined_compile(self, args, cc, flags, driver, workdir, ext):
        """Check the -O2 link of the driver and one joined kernel file; return its text."""
        combined = Path(args[len(flags) + len(runner.JIT_FLOAT_FLAGS) + 3])
        self.assertEqual(args, [cc, *flags, *runner.JIT_FLOAT_FLAGS, "-O2", driver, str(combined),
                                *runner.MATH_LIBRARY, "-o", "run" + runner.EXE])
        self.assertEqual(combined.suffix, ext)
        self.assertIn(workdir, combined.parents)
        return combined.read_text(encoding="utf-8")

    def test_group_compiles_every_kernel_as_one_source(self):
        compiler = str(self.scratch / "fake compiler café")
        flags = ["-std=c11"]
        markers = {".c": '#line 1 "{}"', ".s": '# 1 "{}"', ".ll": "; {}"}
        for group, ext in runner.GENERATED.items():
            with self.subTest(group=group):
                workdir = self.scratch / group
                workdir.mkdir()
                (workdir / runner.CHECKS).write_text("5464\n")
                sources = [f"kernel_{i:04d}{ext}" for i in range(2000)]
                sources += [f"space name{ext}", f"single'quote{ext}", f"résumé_東京{ext}"]
                for name in sources:
                    (workdir / name).write_text(f"body of {name}", encoding="utf-8")
                calls, joined = [], []

                def process(args, cwd=None, **kwargs):
                    args = [str(a) for a in args]
                    calls.append(args)
                    if args[0] == compiler and "-c" in args:
                        self.driver_object(args, compiler, flags, workdir)
                        return ok()
                    if args[0] == compiler:
                        joined.append(self.combined_compile(args, compiler, flags, calls[0][-1],
                                                            workdir, ext))
                        return ok()
                    self.assertEqual(args, [str(workdir / ("run" + runner.EXE))])
                    return ok("5464 passed, 0 failed\n")

                report = runner.Report()
                with mock.patch.object(runner.subprocess, "run", side_effect=process), \
                        redirect_stdout(io.StringIO()):
                    runner.run_group(report, group, compiler, flags, sources, workdir)
                self.assertEqual(report.rows, [(group, "PASS", "5464 kernel checks passed")])
                self.assertEqual(len(calls), 3)
                self.assertEqual(joined[0], "".join(
                    markers[ext].format(name) + f"\nbody of {name}\n" for name in sources))
                self.assertEqual(sorted(p.name for p in workdir.iterdir()), sorted([*sources, runner.CHECKS]))

    def test_every_group_compiles_with_the_jits_float_flags(self):
        for group, ext in runner.GENERATED.items():
            with self.subTest(group=group):
                workdir = self.scratch / group
                workdir.mkdir()
                (workdir / runner.CHECKS).write_text("1\n")
                (workdir / ("kernel" + ext)).write_text("body\n")
                compiles = []

                def process(args, cwd=None, **kwargs):
                    args = [str(a) for a in args]
                    if args[0] == "cc":
                        compiles.append(args)
                        return ok()
                    return ok("1 passed, 0 failed\n")

                report = runner.Report()
                with mock.patch.object(runner.subprocess, "run", side_effect=process), \
                        redirect_stdout(io.StringIO()):
                    runner.run_group(report, group, "cc", ["-std=c11"], ["kernel" + ext], workdir)
                self.assertEqual(report.rows[0][1], "PASS")
                self.assertEqual(len(compiles), 2)
                for args in compiles:
                    self.assertIn("-ffp-contract=off", args)
                    self.assertIn("-fno-fast-math", args)

    def test_markers_escape_quotes_and_backslashes(self):
        names = ['double"quote.c', "back\\slash.c"]
        with mock.patch.object(Path, "read_text", return_value="k"):
            text = runner.combined_source(names, self.scratch)
        self.assertEqual(text, '#line 1 "double\\"quote.c"\nk\n#line 1 "back\\\\slash.c"\nk\n')

    def test_llvm_declarations_are_written_once(self):
        (self.scratch / "a.ll").write_text(
            "declare float @llvm.exp.f32(float)\ndefine void @a() {\n}\n", encoding="utf-8")
        (self.scratch / "b.ll").write_text(
            "declare float @llvm.exp.f32(float)\ndeclare float @tanhf(float)\n"
            "define void @b() {\n}\n", encoding="utf-8")
        text = runner.combined_source(["a.ll", "b.ll"], self.scratch)
        self.assertEqual(text, "declare float @llvm.exp.f32(float)\ndeclare float @tanhf(float)\n"
                               "; a.ll\ndefine void @a() {\n}\n\n; b.ll\ndefine void @b() {\n}\n\n")

    def test_overlapping_groups_do_not_clobber_combined_sources(self):
        for shared_directory in (False, True):
            with self.subTest(shared_directory=shared_directory):
                first = self.scratch / ("shared" if shared_directory else "c")
                second = first if shared_directory else self.scratch / "llvm"
                first.mkdir(exist_ok=True)
                second.mkdir(exist_ok=True)
                for directory in (first, second):
                    (directory / runner.CHECKS).write_text("2\n")
                (first / "first.c").write_text("first kernel\n")
                (second / "last.ll").write_text("last kernel\n")
                report = runner.Report()
                combined = []

                def process(args, cwd=None, **kwargs):
                    args = [str(a) for a in args]
                    if "-c" in args:
                        return ok()
                    if args[0] in ("gcc", "clang"):
                        source = Path(args[-3 - len(runner.MATH_LIBRARY)])
                        combined.append(source)
                        if args[0] == "gcc":
                            content = source.read_bytes()
                            runner.run_group(report, "llvm", "clang", [], ["last.ll"], second)
                            self.assertEqual(source.read_bytes(), content)
                            self.assertFalse(combined[1].exists())
                        return ok()
                    return ok("2 passed, 0 failed\n")

                with mock.patch.object(runner.subprocess, "run", side_effect=process), \
                        redirect_stdout(io.StringIO()):
                    runner.run_group(report, "c", "gcc", [], ["first.c"], first)
                self.assertEqual([row[1] for row in report.rows], ["PASS", "PASS"])
                self.assertEqual(len(set(combined)), 2)
                self.assertTrue(all(not path.exists() for path in combined))
                if shared_directory:
                    self.assertEqual({p.name for p in first.iterdir()}, {"first.c", "last.ll", runner.CHECKS})
                else:
                    self.assertEqual({p.name for p in first.iterdir()}, {"first.c", runner.CHECKS})
                    self.assertEqual({p.name for p in second.iterdir()}, {"last.ll", runner.CHECKS})

    def test_unreadable_kernel_does_not_start_compiler(self):
        report = runner.Report()
        with mock.patch.object(runner.subprocess, "run") as process, \
                redirect_stdout(io.StringIO()):
            runner.run_group(report, "c", "gcc", [], ["missing.c"], self.scratch)
        process.assert_not_called()
        self.assertEqual(report.rows[0][1], "FAIL")
        self.assertIn("missing.c", report.rows[0][2])
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_kernel_that_relies_on_another_kernels_declaration_fails(self):
        cases = {
            "c": ("float tanhf(float);\nvoid a(float *o) {\n  o[0] = tanhf(o[0]);\n}\n",
                  "void b(float *o) {\n  o[0] = tanhf(o[0]);\n}\n"),
            "llvm": ("declare float @tanhf(float)\ndefine void @a(ptr %o) {\n"
                     "  %v = call float @tanhf(float 1.0)\n  ret void\n}\n",
                     "define void @b(ptr %o) {\n  %v = call float @tanhf(float 1.0)\n"
                     "  ret void\n}\n"),
        }
        for group, (declares, relies) in cases.items():
            with self.subTest(group=group):
                ext = runner.GENERATED[group]
                workdir = self.scratch / group
                workdir.mkdir()
                (workdir / ("a" + ext)).write_text(declares)
                (workdir / ("b" + ext)).write_text(relies)
                report = runner.Report()
                with mock.patch.object(runner.subprocess, "run") as process, \
                        redirect_stdout(io.StringIO()):
                    runner.run_group(report, group, "cc", [], ["a" + ext, "b" + ext], workdir)
                process.assert_not_called()
                self.assertEqual(report.rows[0][1], "FAIL")
                self.assertIn(f"b{ext} calls tanhf without declaring it", report.rows[0][2])
                (workdir / ("b" + ext)).write_text(declares.replace("a(", "b("))
                self.assertIn("tanhf", runner.combined_source(["a" + ext, "b" + ext], workdir))

    def test_directive_and_attribute_lines_call_nothing(self):
        guarded = ('#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 15\n'
                   '__attribute__((optimize("no-tree-loop-vectorize")))\n#endif\n')
        self.assertEqual(runner.undeclared_calls(
            "k.c", guarded + "void k(float *o) {\n  o[0] = 1.0f;\n}\n"), set())
        self.assertEqual(runner.undeclared_calls(
            "k.c", guarded + "void k(float *o) {\n  o[0] = tanhf(o[0]);\n}\n"), {"tanhf"})

    def test_kernel_that_is_not_utf8_fails_as_a_report_row(self):
        (self.scratch / "kernel.c").write_bytes(b"void k(void) {}\n\xff\n")
        report = runner.Report()
        with mock.patch.object(runner.subprocess, "run") as process, \
                redirect_stdout(io.StringIO()):
            runner.run_group(report, "c", "gcc", [], ["kernel.c"], self.scratch)
        process.assert_not_called()
        self.assertEqual(report.rows[0][1], "FAIL")
        self.assertIn("kernel.c is not UTF-8", report.rows[0][2])

    def test_compile_failure_keeps_joined_source_and_removes_stale_executable(self):
        report = runner.Report()
        (self.scratch / "kernel.c").write_text("void kernel(void) {}\n")
        exe = self.scratch / ("run" + runner.EXE)
        exe.write_text("stale executable\n")
        failure = types.SimpleNamespace(returncode=1, stdout="", stderr="compile failed")
        with mock.patch.object(runner.subprocess, "run", return_value=failure) as process, \
                redirect_stdout(io.StringIO()):
            runner.run_group(report, "c", "gcc", [], ["kernel.c"], self.scratch)
        self.assertEqual(process.call_count, 1)
        self.assertEqual(report.rows[0][1], "FAIL")
        self.assertIn("compile failed", report.rows[0][2])
        self.assertFalse(exe.exists())
        kept = [p for p in self.scratch.iterdir() if p.name != "kernel.c"]
        self.assertEqual(len(kept), 1)
        self.assertIn(f"joined source kept in {kept[0]}", report.rows[0][2])
        self.assertIn('#line 1 "kernel.c"', (kept[0] / "kernels.c").read_text())


class GroupResults(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp(dir=SCRATCH)).resolve()
        self.artifacts = self.scratch / "artifacts"
        ready_artifacts(self.artifacts)

    def tearDown(self):
        shutil.rmtree(self.scratch)

    def execute(self, group, **changes):
        report = runner.Report()
        with redirect_stdout(io.StringIO()):
            code = runner.execute(arguments(group, self.artifacts, **changes), report)
        return code, report

    def test_missing_llvm_skips_without_searching_path(self):
        with mock.patch.object(runner.subprocess, "run") as process, \
                mock.patch.object(runner.shutil, "which") as search:
            code, report = self.execute("llvm")
        self.assertEqual(code, 77)
        self.assertEqual(report.rows[0][1], "SKIP")
        process.assert_not_called()
        search.assert_not_called()

    def test_missing_required_llvm_fails(self):
        code, report = self.execute("llvm", require_llvm=True)
        self.assertEqual(code, 1)
        self.assertIn("--require-llvm", report.rows[0][2])

    def test_explicit_missing_llvm_compiler_fails(self):
        with mock.patch.object(runner.subprocess, "run", side_effect=FileNotFoundError("missing clang")):
            code, report = self.execute("llvm", clang="missing-clang")
        self.assertEqual(code, 1)
        self.assertIn("missing clang", report.rows[0][2])

    def test_groups_require_explicit_c_compiler(self):
        for group in ("c", "asm-windows", "asm-sysv", "cli"):
            with self.subTest(group=group):
                code, report = self.execute(group, cc=None)
                self.assertEqual(code, 1)
                self.assertIn("--cc", report.rows[0][2])

    def test_fixture_failure_removes_stale_artifacts_and_blocks_backend(self):
        stale = self.artifacts / "c" / "stale.c"
        stale.write_text("stale\n")
        failure = types.SimpleNamespace(returncode=1, stdout="FAIL unit\n0 checks passed, 1 failed\n", stderr="")
        with mock.patch.object(runner.subprocess, "run", return_value=failure):
            code, report = self.execute("unit")
        self.assertEqual(code, 1)
        self.assertFalse(stale.exists())
        self.assertFalse((self.artifacts / runner.READY).exists())
        with mock.patch.object(runner.subprocess, "run") as process:
            code, report = self.execute("c")
        self.assertEqual(code, 1)
        self.assertIn("unit group", report.rows[0][2])
        process.assert_not_called()

    def test_unit_success_requires_summary_and_all_artifacts(self):
        for output in ("", "1 checks passed, 1 failed\n", "1 checks passed, 0 failed\n"):
            with self.subTest(output=output):
                with mock.patch.object(runner.subprocess, "run", return_value=ok(output)):
                    code, _ = self.execute("unit")
                self.assertEqual(code, 1)
                self.assertFalse((self.artifacts / runner.READY).exists())

    def test_successful_unit_marks_complete_artifacts(self):
        fake = FakeToolchain("x86_64-w64-mingw32", coff_header(0x8664))
        with mock.patch.object(runner.subprocess, "run", fake):
            code, _ = self.execute("unit")
        self.assertEqual(code, 0)
        runner.require_ready(self.artifacts)
        for group in runner.GENERATED:
            self.assertTrue(runner.generated_sources(self.artifacts, group))

    def test_compile_failure_stops_before_driver(self):
        failure = types.SimpleNamespace(returncode=1, stdout="", stderr="compile failed")
        with mock.patch.object(runner.subprocess, "run", return_value=failure) as process:
            code, report = self.execute("c")
        self.assertEqual(code, 1)
        self.assertIn("compile failed", report.rows[0][2])
        self.assertEqual(process.call_count, 1)

    def test_numeric_results_must_pass_every_generated_check(self):
        cases = [("174 passed, 0 failed\n", 0), ("173 passed, 1 failed\n", 1),
                 ("173 passed, 0 failed\n", 1), ("175 passed, 0 failed\n", 1),
                 ("0 passed, 0 failed\n", 1), ("bad passed, 0 failed\n", 1), ("", 1)]
        for output, expected in cases:
            with self.subTest(output=output):
                with mock.patch.object(runner.subprocess, "run", side_effect=[ok(), ok(), ok(output)]):
                    code, _ = self.execute("c")
                self.assertEqual(code, expected)

    def test_missing_or_bad_check_count_fails(self):
        for content in (None, "", "many\n"):
            with self.subTest(content=content):
                checks = self.artifacts / "c" / runner.CHECKS
                if content is None:
                    checks.unlink(missing_ok=True)
                else:
                    checks.write_text(content)
                with mock.patch.object(runner.subprocess, "run",
                                       side_effect=[ok(), ok(), ok("174 passed, 0 failed\n")]):
                    code, report = self.execute("c")
                self.assertEqual(code, 1)
                self.assertIn("check count", report.rows[0][2])

    def test_missing_generated_driver_fails_before_compiler(self):
        (self.artifacts / "llvm" / "driver.c").unlink()
        with mock.patch.object(runner.subprocess, "run") as process:
            code, report = self.execute("llvm", clang="clang")
        self.assertEqual(code, 1)
        self.assertIn("missing generated", report.rows[0][2])
        process.assert_not_called()


class ExitStatus(unittest.TestCase):
    def test_names_crashes(self):
        self.assertIn("stack overflow", runner.exit_status(3221225725))
        self.assertIn("SIGSEGV", runner.exit_status(-11))
        self.assertEqual(runner.exit_status(1), "exit code 1")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    SCRATCH = Path(sys.argv.pop(1))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=1)
