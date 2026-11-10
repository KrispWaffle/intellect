#!/usr/bin/env python3
"""Run one generated-kernel test group for CTest.

    python tools/run_tests.py unit --tests /path/to/intellect_tests --artifacts /path/to/artifacts
    python tools/run_tests.py c --cc /path/to/gcc --artifacts /path/to/artifacts
    python tools/run_tests.py llvm --clang /path/to/clang --artifacts /path/to/artifacts

The unit group creates fresh artifacts and must finish before the other groups.
CMake chooses the compilers; this runner does not search for an omitted compiler.
Unsupported assembly and an unavailable optional LLVM compiler exit with code 77.
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
# Kernels call expf and logf, which glibc keeps in libm; Windows C runtimes have no libm.
MATH_LIBRARY = [] if os.name == "nt" else ["-lm"]
MARKER = ".intellect-test-artifacts"
READY = ".intellect-tests-ready"
# The unit group writes each driver's number of checks here, so a driver that
# skips cases fails instead of reporting fewer passes.
CHECKS = "driver-checks.txt"
MARKER_TEXT = "created by tools/run_tests.py\n"
PROTECTED = ("src", "tools", "tests", ".git", "cmake", "docs")
GROUPS = ("unit", "c", "asm-windows", "asm-sysv", "llvm", "cli")
GENERATED = {"c": ".c", "asm-windows": ".s", "asm-sysv": ".s", "llvm": ".ll"}


class Failure(Exception):
    pass


def show(args):
    return " ".join(f'"{a}"' if " " in str(a) else str(a) for a in args)


def run(args, cwd=ROOT, quiet=False):
    """Run args (a list, never a shell string); raise Failure on nonzero exit."""
    args = [str(a) for a in args]
    if not quiet:
        print("$ " + show(args), flush=True)
    try:
        r = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                           errors="replace")
    except OSError as e:
        raise Failure(f"cannot run {args[0]}: {e}")
    if r.returncode != 0:
        # The full command was already printed unless quiet.
        command = show(args) if quiet else Path(args[0]).name
        raise Failure(f"{command} exited with code {r.returncode}\n" + r.stdout + r.stderr)
    return r


class Report:
    def __init__(self):
        self.rows = []

    def add(self, group, status, detail):
        self.rows.append((group, status, detail))
        print(f"[{group}] {status}: {detail}", flush=True)

    def failed(self):
        return any(status == "FAIL" for _, status, _ in self.rows)


def driver_counts(output):
    for line in reversed(output.splitlines()):
        parts = line.split()
        if len(parts) == 4 and parts[1] == "passed," and parts[3] == "failed":
            try:
                return int(parts[0]), int(parts[2])
            except ValueError:
                return None
    return None


MARKERS = {".c": '#line 1 "{}"', ".s": '# 1 "{}"', ".ll": "; {}"}
C_STATEMENTS = {"for", "if", "while", "switch", "return", "sizeof"}


def undeclared_calls(name, text):
    """Return the functions a kernel calls without declaring them itself.

    Users compile each generated kernel on its own. In a joined group, an
    earlier kernel's declaration would hide one this kernel left out, so the
    check runs per kernel before joining. Assembly declares nothing.
    """
    if name.endswith(".ll"):
        used = set(re.findall(r"@([\w.$]+)", text))
        declared = set(re.findall(r"^(?:declare|define)\b[^@\n]*@([\w.$]+)\(", text, re.M))
    elif name.endswith(".c"):
        used = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", text)) - C_STATEMENTS
        # Generated C indents every body line, so column 0 holds only
        # prototypes and the kernel's own definition.
        declared = set(re.findall(r"^[A-Za-z_][^(\n]*?\b([A-Za-z_]\w*)\s*\(", text, re.M))
    else:
        return set()
    return used - declared


def combined_source(sources, workdir):
    """Join a group's kernels so the compiler starts once instead of per kernel.

    Each kernel defines one uniquely named function plus the external
    functions it calls. C may repeat a prototype, but LLVM IR rejects a second
    `declare`, so each distinct declaration is written once at the top. Any
    other duplicate still fails to compile. C and assembly line markers keep
    diagnostics pointing at the kernel file and line.
    """
    declarations, parts = {}, []
    for name in map(str, sources):
        try:
            text = (workdir / name).read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            raise Failure(f"{name} is not UTF-8: {e}")
        missing = undeclared_calls(name, text)
        if missing:
            raise Failure(f"{name} calls {', '.join(sorted(missing))} without declaring it, "
                          "so it would not compile on its own")
        quoted = name.replace("\\", "\\\\").replace('"', '\\"')
        parts.append(MARKERS[Path(name).suffix].format(quoted) + "\n")
        for line in text.splitlines(keepends=True):
            if name.endswith(".ll") and line.startswith("declare "):
                declarations[line.rstrip() + "\n"] = None
            else:
                parts.append(line)
        parts.append("\n")
    return "".join(declarations) + "".join(parts)


def run_group(report, group, cc, flags, sources, workdir):
    """Compile one group's kernels at -O2 with its driver at -O0, then run it.

    The generated driver is one main() with a block per case that only compares
    outputs. Optimizing it took clang 18 longer than compiling every kernel.
    """
    exe = workdir / ("run" + EXE)
    scratch = None
    try:
        exe.unlink(missing_ok=True)
        source = combined_source(sources, workdir)
        scratch = Path(tempfile.mkdtemp(prefix="joined-", dir=workdir))
        driver = scratch / "driver.o"
        combined = scratch / ("kernels" + Path(sources[0]).suffix)
        combined.write_text(source, encoding="utf-8")
        compiled = [run([cc, *flags, "-O0", "-c", "driver.c", "-o", driver], cwd=workdir),
                    run([cc, *flags, "-O2", driver, combined, *MATH_LIBRARY, "-o", exe.name],
                        cwd=workdir)]
    except (Failure, OSError) as e:
        # LLVM IR has no line markers, so its errors cite the joined file.
        # Keep it for that diagnosis; CI uploads it with the kernels.
        kept = f"\njoined source kept in {scratch}" if scratch else ""
        report.add(group, "FAIL", str(e) + kept)
        return
    shutil.rmtree(scratch, ignore_errors=True)
    for r in compiled:
        if r.stderr.strip():
            print(r.stderr.rstrip())
    try:
        r = subprocess.run([str(exe)], cwd=workdir, capture_output=True, text=True,
                           errors="replace")
    except OSError as e:
        report.add(group, "FAIL", f"cannot run {exe}: {e}")
        return
    counts = driver_counts(r.stdout)
    try:
        expected = int((workdir / CHECKS).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        report.add(group, "FAIL", f"cannot read the generated check count: {e}")
        return
    if r.returncode != 0 or counts != (expected, 0):
        failures = [l for l in r.stdout.splitlines() if l.startswith("FAIL")]
        tail = "\n".join(failures[:40] or r.stdout.splitlines()[-20:])
        report.add(group, "FAIL", f"driver exit code {r.returncode}, counts {counts}, "
                   f"expected ({expected}, 0)\n{tail}\n{r.stderr}")
    else:
        report.add(group, "PASS", f"{counts[0]} kernel checks passed")


def kernels(directory, ext):
    return sorted(p.name for p in directory.glob("*" + ext) if p.name != "driver.c")


Target = namedtuple("Target", "machine format arch")

ELF_MACHINES = {62: "x86-64", 3: "i386", 183: "aarch64", 40: "arm", 243: "riscv"}
COFF_MACHINES = {0x8664: "x86-64", 0x14C: "i386", 0xAA64: "arm64", 0x1C4: "arm"}
MACHO_CPUS = {0x01000007: "x86-64", 0x0100000C: "arm64", 7: "i386"}


def object_format(header):
    """(format, arch) of a relocatable object from its first bytes, or (None, None)."""
    if header[:4] == b"\x7fELF" and len(header) >= 20:
        order = "little" if header[5] == 1 else "big"
        machine = int.from_bytes(header[18:20], order)
        arch = ELF_MACHINES.get(machine, f"ELF machine {machine}")
        if machine == 62 and header[4] != 2:
            arch = "x32"  # 32-bit pointers; the kernels use 64-bit ones
        return "ELF", arch
    if header[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe") and len(header) >= 8:
        cpu = int.from_bytes(header[4:8], "little")
        return "Mach-O", MACHO_CPUS.get(cpu, f"Mach-O cpu {cpu:#x}")
    if header[:4] in (b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce"):
        return "Mach-O", "big-endian"
    # COFF starts with the machine type; big-object COFF has it at offset 6.
    at = 6 if header[:4] == b"\x00\x00\xff\xff" else 0
    machine = int.from_bytes(header[at:at + 2], "little") if len(header) >= at + 2 else None
    if machine in COFF_MACHINES:
        return "COFF", COFF_MACHINES[machine]
    return None, None


def compiler_target(cc, scratch):
    """Compile an empty object and read what the compiler really produces."""
    try:
        machine = run([cc, "-dumpmachine"], quiet=True).stdout.strip() or "unknown"
    except Failure:
        machine = "unknown"
    scratch.mkdir(parents=True, exist_ok=True)
    probe = scratch / "probe.o"
    if probe.exists():
        probe.unlink()
    (scratch / "probe.c").write_text("int intellect_probe;\n")
    run([cc, "-c", "probe.c", "-o", "probe.o"], cwd=scratch, quiet=True)
    try:
        with open(probe, "rb") as f:
            fmt, arch = object_format(f.read(64))
    except OSError as e:
        raise Failure(f"cannot read C compiler probe {probe}: {e}")
    return Target(machine, fmt, arch)


def describe(target):
    if not target.format:
        return f"{target.machine} (object format not recognised)"
    return f"{target.machine} ({target.format} {target.arch})"


def asm_routes(target):
    """{abi: None if the compiler can assemble, link and call it, else why not}."""
    where = describe(target)
    if not target.format:
        reason = f"cannot tell which objects the C compiler makes: {where}"
        return {"windows": reason, "sysv": reason}
    if target.arch != "x86-64":
        reason = f"C compiler targets {where}, not x86-64"
        return {"windows": reason, "sysv": reason}
    if target.format == "Mach-O":
        reason = f"C compiler targets {where}; Mach-O needs underscore-prefixed " \
                 "symbols, which the assembly backend does not emit"
        return {"windows": reason, "sysv": reason}
    if target.format == "ELF":
        return {"windows": f"Windows-ABI assembly uses COFF-only .def/.seh_* "
                           f"directives; C compiler targets {where}",
                "sysv": None}
    # COFF: Win64 natively, SystemV through __attribute__((sysv_abi)).
    return {"windows": None, "sysv": None}


def native_asm_abi(target):
    """(--abi value, None) for a kernel C on this target calls natively, or (None, why)."""
    routes = asm_routes(target)
    if target.format == "COFF" and routes["windows"] is None:
        return "windows", None
    if target.format == "ELF" and routes["sysv"] is None:
        return "sysv", None
    return None, routes["windows"] or routes["sysv"]


def exit_status(code):
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    known = {0xC00000FD: "stack overflow", 0xC0000005: "access violation"}
    if code in known:
        return f"exit code {code} ({code:#010x}, {known[code]})"
    return f"exit code {code}"


# A sanitized program that hits a report exits with a failing code (1 unless
# ASAN_OPTIONS/UBSAN_OPTIONS say abort_on_error=1), which could match a CLI
# check that expects an ordinary error exit, and UBSan's "runtime error:"
# contains the "error:" such checks look for. Both CLI harnesses (cli_tests
# here and tests/execution/test_execution_cli.py) reject any such output.
SANITIZER_REPORT = re.compile(
    r"^==\d+==ERROR: \w*Sanitizer"  # ASan and LSan report header
    r"|^SUMMARY: \w*Sanitizer"      # last line of every report
    r"|^(?:\S.*?:\d+(?::\d+)?|<unknown>): runtime error: ",  # UBSan, after its location
    re.MULTILINE)


def sanitizer_report(*outputs):
    """The first line of a sanitizer report in outputs, or None."""
    for text in outputs:
        match = SANITIZER_REPORT.search(text or "")
        if match:
            line_end = text.find("\n", match.start())
            return text[match.start():line_end if line_end >= 0 else None].strip()
    return None


def cli_tests(report, cli, scratch, cc, target, clang=None):
    """Exercise the generation CLI: options, errors, files, and its examples."""
    scratch.mkdir(parents=True, exist_ok=True)
    passed = []
    failed = []

    def expect(name, argv, code, stdout_has=None, stderr_has=None, stdout_empty=False):
        r = subprocess.run([str(cli), *argv], cwd=ROOT, capture_output=True,
                           text=True, errors="replace")
        problems = []
        if r.returncode != code:
            problems.append(f"exit {r.returncode}, expected {code}")
        if stdout_has and stdout_has not in r.stdout:
            problems.append(f"stdout lacks {stdout_has!r}")
        if stderr_has and stderr_has not in r.stderr:
            problems.append(f"stderr lacks {stderr_has!r}")
        if stdout_empty and r.stdout:
            problems.append("stdout is not empty")
        diagnostic = sanitizer_report(r.stderr, r.stdout)
        if diagnostic:
            problems.append(f"sanitizer report: {diagnostic}")
        (failed if problems else passed).append(
            f"{name}: {'; '.join(problems)}\n  stderr: {r.stderr.strip()}" if problems else name)
        return r

    expect("--help", ["--help"], 0, stdout_has="Usage: intellect")
    expect("-h with other options", ["--emit", "asm", "-h"], 0, stdout_has="Commands:")
    expect("default shows help", [], 0, stdout_has="Usage: intellect")
    expect("--emit llvm", ["--emit", "llvm", "--name", "fwd"], 0,
           stdout_has="define void @fwd(")
    for abi in ["native", "sysv", "windows"]:
        expect(f"--emit asm --abi {abi}", ["--emit", "asm", "--abi", abi, "--name", "fwd"],
               0, stdout_has="fwd")
    expect("--no-opt", ["--no-opt", "--example", "mul-add"], 0, stdout_has="void kernel(")
    expect("unknown option", ["--bogus"], 2, stderr_has="unknown argument")
    expect("positional kernel", ["emit", "neuron"], 0, stdout_has="void kernel(")
    expect("bad --emit", ["--emit", "wasm"], 2, stderr_has="unknown --emit")
    expect("missing --emit value", ["--emit"], 2, stderr_has="needs a value")
    expect("missing --output value", ["--output"], 2, stderr_has="needs a value")
    expect("bad --abi", ["--emit", "asm", "--abi", "arm"], 2, stderr_has="unknown --abi")
    expect("--abi without asm", ["--abi", "sysv"], 2, stderr_has="only applies")
    expect("bad --example", ["--example", "not-an-example"], 2, stderr_has="unknown example")
    expect("invalid --name", ["--name", "1bad"], 1, stderr_has="error:", stdout_empty=True)
    for kind in ["c", "llvm", "asm"]:
        expect(f"--emit {kind} --name main", ["--emit", kind, "--name", "main"], 1,
               stderr_has="'main'", stdout_empty=True)
    expect("unwritable --output", ["--output", str(scratch / "missing" / "k.c")], 1,
           stderr_has="cannot open", stdout_empty=True)

    out_c = scratch / "neuron.c"
    out_c.unlink(missing_ok=True)
    r = expect("--output writes file", ["--name", "forward_pass", "--output", str(out_c),
                                        "--bindings"], 0, stdout_empty=True)
    if out_c.exists() and "forward_pass" in out_c.read_text():
        passed.append("--output file content")
    else:
        failed.append("--output file content: missing or wrong")
    # tools/neuron_driver.c passes (x, w, b, out); prove that is the order the
    # generator reported before relying on it.
    bindings = [l.split() for l in r.stderr.splitlines() if l.startswith("arg")]
    order = [(b[1], b[2]) for b in bindings]
    expected = [("input", "x"), ("input", "w"), ("input", "b"), ("output", "out")]
    if order == expected:
        passed.append("--bindings order x, w, b, out")
    else:
        failed.append(f"--bindings order: got {order}, expected {expected}")
        order = None

    driver = ROOT / "tools" / "neuron_driver.c"
    builds = [("c", out_c)]
    skipped = []
    # The CLI's native ABI is the generator host's; the driver needs the C
    # compiler's, so ask for that one explicitly.
    abi, why_not = native_asm_abi(target)
    if abi:
        native_asm = scratch / "neuron.s"
        native_asm.unlink(missing_ok=True)
        a = expect(f"asm --abi {abi} --output",
                   ["--emit", "asm", "--abi", abi, "--name", "forward_pass",
                    "--output", str(native_asm)], 0, stdout_empty=True)
        if a.returncode == 0:
            builds.append((f"asm ({abi})", native_asm))
    else:
        skipped.append(f"neuron example via asm: {why_not}")
    for kind, source in builds if order else []:
        exe = scratch / f"neuron_{kind.split()[0]}{EXE}"
        exe.unlink(missing_ok=True)
        try:
            run([cc, "-std=c11", str(driver), str(source), "-o", str(exe)],
                cwd=scratch, quiet=True)
            out = run([str(exe)], cwd=scratch, quiet=True).stdout
            if "0.85 0.3 -1.65" in out:
                passed.append(f"neuron example via {kind} runs")
            else:
                failed.append(f"neuron example via {kind}: unexpected output {out!r}")
        except Failure as e:
            failed.append(f"neuron example via {kind}: {e}")

    for option in ["--compiler", "--work-root"]:
        expect(f"{option} requires --run", [option, "unused"], 2,
               stderr_has="require --run")
        expect(f"missing {option}", [option], 2, stderr_has="needs a value")
    expect("--run rejects --output", ["--run", "--output", str(scratch / "bad.c")],
           2, stderr_has="cannot be combined")
    native_abi, _ = native_asm_abi(target)
    for example, expected in [("matmul", "22 28 49 64"),
                              ("reduction", "6 15"),
                              ("broadcast", "11 12 13 21 22 23")]:
        for backend in ["c", "llvm", "asm"]:
            expect(f"{example} source {backend}", ["--example", example, "--emit", backend],
                   0, stdout_has="kernel")
            compiler = clang if backend == "llvm" else cc
            if not compiler or (backend == "asm" and not native_abi):
                skipped.append(f"{example} JIT {backend}: native compiler unavailable")
                continue
            argv = ["--example", example, "--emit", backend, "--run", "--compiler", compiler,
                    "--work-root", str(scratch / "jit-work")]
            if backend == "asm":
                argv += ["--abi", native_abi]
            expect(f"{example} native JIT {backend}", argv, 0, stdout_has=expected)
    expect("JIT compiler failure", ["--run", "--compiler", str(scratch / "missing-compiler"),
                                   "--work-root", str(scratch / "jit-work")],
           1, stderr_has="error:", stdout_empty=True)

    skip_text = "".join(f"\n  SKIP {s}" for s in skipped)
    if failed:
        report.add("cli", "FAIL", f"{len(passed)} passed, {len(failed)} failed, "
                   f"{len(skipped)} skipped\n  " + "\n  ".join(failed) + skip_text)
    else:
        report.add("cli", "PASS", f"{len(passed)} checks passed, {len(skipped)} "
                   f"skipped{skip_text}")


def resolve_artifacts(value, root=ROOT):
    """Validate the directory before any artifact cleanup or writes."""
    root = Path(root).resolve()
    path = Path(value)
    if not path.is_absolute():
        raise Failure(f"--artifacts must be an absolute path, got {path}")
    path = path.resolve()
    if path == root or path in root.parents or path.parent == path or path == Path.home():
        raise Failure(f"refusing to use protected directory for artifacts: {path}")
    for name in PROTECTED:
        guarded = root / name
        if path == guarded or guarded in path.parents:
            raise Failure(f"--artifacts must not be inside {name}/, got {path}")
    if path.exists() and not path.is_dir():
        raise Failure(f"--artifacts {path} exists and is not a directory")
    return path


def owned(path):
    marker = path / MARKER
    return (marker.is_file() and not marker.is_symlink()
            and marker.read_text() == MARKER_TEXT)


def reset_artifacts(value, root=ROOT):
    """Remove only a validated, marked artifact directory, then recreate it."""
    path = resolve_artifacts(value, root)
    if path.is_dir():
        if owned(path):
            shutil.rmtree(path)
        elif any(path.iterdir()):
            raise Failure(f"refusing to clear {path}: it is not empty and has no valid "
                          f"{MARKER} marker")
    path.mkdir(parents=True, exist_ok=True)
    (path / MARKER).write_text(MARKER_TEXT)
    return path


def require_ready(artifacts):
    if not owned(artifacts) or not (artifacts / READY).is_file():
        raise Failure(f"test artifacts in {artifacts} are missing or incomplete; "
                      "run the unit group successfully first")


def generated_sources(artifacts, group):
    directory = artifacts / group
    sources = kernels(directory, GENERATED[group])
    if not (directory / "driver.c").is_file() or not sources:
        raise Failure(f"missing generated driver or kernels for {group} in {directory}; "
                      "run the unit group successfully first")
    return sources


def all_checks_passed(output):
    lines = output.strip().splitlines()
    return bool(lines) and re.fullmatch(r"[1-9][0-9]* checks passed, 0 failed", lines[-1]) is not None


def unit_tests(report, tests, artifacts):
    reset_artifacts(artifacts)
    r = subprocess.run([str(tests), "--artifacts", str(artifacts)], cwd=ROOT,
                       capture_output=True, text=True, errors="replace")
    summary = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    if r.returncode != 0 or not all_checks_passed(r.stdout):
        fails = [line for line in r.stdout.splitlines() if line.startswith("FAIL")]
        report.add("unit", "FAIL", f"{exit_status(r.returncode)}: {summary}\n  "
                   + "\n  ".join(fails[:80]) + r.stderr)
        return
    for group in GENERATED:
        generated_sources(artifacts, group)
    (artifacts / READY).write_text("unit tests and artifact generation passed\n")
    report.add("unit", "PASS", summary)


def execute(args, report=None):
    """Run one CTest group; return 0 for success, 1 for failure, 77 for skip."""
    report = report if report is not None else Report()
    try:
        artifacts = resolve_artifacts(args.artifacts)
        if args.group == "unit":
            if not args.tests:
                raise Failure("unit requires --tests PATH")
            unit_tests(report, Path(args.tests).resolve(), artifacts)
        else:
            require_ready(artifacts)
            if args.group == "llvm":
                if not args.clang:
                    if args.require_llvm:
                        report.add("llvm", "FAIL", "clang not found or disabled and --require-llvm was given")
                    else:
                        report.add("llvm", "SKIP", "clang not found or disabled; LLVM IR was generated "
                                   "and source-checked but not compiled (pass --clang PATH)")
                else:
                    run_group(report, "llvm", args.clang, [],
                              generated_sources(artifacts, "llvm"), artifacts / "llvm")
            else:
                if not args.cc:
                    raise Failure(f"{args.group} requires --cc PATH")
                if args.group == "c":
                    run_group(report, "c", args.cc,
                              ["-std=c11", "-pedantic-errors", "-fno-math-errno"],
                              generated_sources(artifacts, "c"), artifacts / "c")
                else:
                    target = compiler_target(args.cc, artifacts / ("probe-" + args.group))
                    if args.group == "cli":
                        if not args.cli:
                            raise Failure("cli requires --cli PATH")
                        cli_tests(report, Path(args.cli).resolve(), artifacts / "cli", args.cc, target, args.clang)
                    else:
                        reason = asm_routes(target)[args.group.removeprefix("asm-")]
                        if reason:
                            report.add(args.group, "SKIP", reason)
                        else:
                            run_group(report, args.group, args.cc, ["-std=c11"],
                                      generated_sources(artifacts, args.group),
                                      artifacts / args.group)
    except (Failure, OSError) as e:
        report.add(args.group, "FAIL", str(e))
    if report.failed():
        return 1
    return 77 if any(status == "SKIP" for _, status, _ in report.rows) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--artifacts", required=True, help="absolute path to the generated test artifacts")
    parser.add_argument("--tests", help="intellect_tests executable, required for unit")
    parser.add_argument("--cli", help="intellect executable, required for cli")
    parser.add_argument("--cc", help="GCC-compatible C compiler, required for c, asm, and cli")
    parser.add_argument("--clang", help="clang for LLVM IR; omitted means unavailable or disabled")
    parser.add_argument("--require-llvm", action="store_true", help="fail if the LLVM compiler is unavailable")
    return execute(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

