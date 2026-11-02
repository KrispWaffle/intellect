"""Compile one C++ file with the toolchain recorded by this Intellect build."""
import argparse
import csv
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time


class UsageError(ValueError):
    pass


def digest_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def print_listing(columns, rows, output_format):
    if output_format == "csv" or (output_format == "auto" and not sys.stdout.isatty()):
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)
        return
    cells = [[str(value).replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
              for value in row] for row in [columns, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(columns))]
    for row in cells:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())
    if not rows:
        print("(none)")


class TraceHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.recording = False
        self.parts = []
        self.found = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and attrs.get("id") == "trace" and attrs.get("type") == "application/json":
            if self.found:
                raise ValueError("multiple embedded traces")
            self.found = self.recording = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.recording = False

    def handle_data(self, data):
        if self.recording:
            self.parts.append(data)


def list_trace(path, output_format):
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text.startswith("{"):
        page = TraceHTML()
        page.feed(text)
        if not page.found or page.recording:
            raise ValueError("no complete trace found in this file")
        text = "".join(page.parts)
    trace = json.loads(text)
    if not isinstance(trace, dict) or type(trace.get("version")) is not int or trace["version"] != 1:
        raise ValueError("unsupported trace version (expected 1)")
    if not isinstance(trace.get("kernels"), list):
        raise ValueError("trace kernels must be a list")
    rows = []
    for kernel in trace["kernels"]:
        if not isinstance(kernel, dict) or type(kernel.get("id")) is not int:
            raise ValueError("trace kernel must have an integer id")
        shape = kernel.get("shape", [])
        ids = kernel.get("compiled_ids", [])
        sources = kernel.get("compiled_sources", [])
        steps = kernel.get("steps", [])
        if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                or not isinstance(ids, list) or any(type(n) is not int or n < 0 for n in ids)
                or not isinstance(sources, list) or any(not isinstance(s, str) for s in sources)
                or not isinstance(steps, list) or any(not isinstance(s, dict) for s in steps)
                or any(not isinstance(kernel.get(k, ""), str) for k in ("name", "backend", "schedule"))):
            raise ValueError(f"invalid metadata for trace kernel {kernel['id']}")
        schedules = []
        for step in steps:
            if step.get("kind") != "schedule":
                continue
            stages = step.get("stages", [])
            if not isinstance(stages, list):
                raise ValueError("trace schedule stages must be a list")
            for stage in stages:
                if (not isinstance(stage, dict) or type(stage.get("index")) is not int
                        or not isinstance(stage.get("schedule"), str)):
                    raise ValueError("invalid trace stage schedule")
                schedules.append(f"S{stage['index']}: {stage['schedule']}")
        rows.append([kernel["id"], ";".join(map(str, ids)), kernel.get("name", ""),
                     kernel.get("backend", ""), json.dumps(shape, separators=(",", ":")),
                     "; ".join(dict.fromkeys(sources)), kernel.get("schedule", ""), "; ".join(schedules)])
    print_listing(["graph_id", "kernel_ids", "name", "backend", "shape", "source", "schedule", "stages"],
                  rows, output_format)
    return 0


def valid_hashes(value):
    return (isinstance(value, dict) and bool(value)
            and all(isinstance(p, str) and Path(p).is_absolute() and isinstance(h, str)
                    and re.fullmatch(r"[0-9a-f]{64}", h) for p, h in value.items()))


def cache_record(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(saved, dict) or not isinstance(saved.get("entry"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", saved["entry"])
            or saved.get("kind") not in ("program", "kernel") or not valid_hashes(saved.get("dependencies"))):
        raise ValueError("invalid cache metadata")
    return saved


def print_cache(root, rows):
    width = max(40, min(100, shutil.get_terminal_size((100, 24)).columns))

    def clean(value):
        return str(value).replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")

    def line(value, indent=""):
        print(textwrap.fill(clean(value), width, initial_indent=indent,
                            subsequent_indent=indent, break_on_hyphens=False))

    def size(value):
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if value < 1024 or unit == "TiB":
                return f"{value:.0f} B" if unit == "B" else f"{value:.1f} {unit}"
            value /= 1024

    def source_path(value):
        if value == "unknown":
            return "Source unknown"
        try:
            return str(Path(value).relative_to(Path.cwd()))
        except ValueError:
            return value

    states = ("valid", "stale", "missing", "invalid", "unindexed", "unknown")
    print("Program cache\n")
    line(f"Location: {root}")
    if not rows:
        print()
        line("No cached programs. Entries appear after running a C++ file.")
        return
    line(f"{len(rows)} {'item' if len(rows) == 1 else 'items'}  |  "
         f"{size(sum(row[8] for row in rows))} listed size")
    counts = {state: sum(row[6] == state for row in rows) for state in states}
    line("  |  ".join(f"{count} {state}" for state, count in counts.items() if count))

    groups = {}
    for row in rows:
        groups.setdefault(str(row[1]), []).append(row)
    legacy_reason = "legacy entry without complete build metadata"
    for source, entries in sorted(groups.items(), key=lambda group: (group[0] == "unknown", group[0].casefold())):
        print()
        line(f"{source_path(source)}  ({len(entries)} {'item' if len(entries) == 1 else 'items'}, "
             f"{size(sum(row[8] for row in entries))})")
        print(f"  {'ID prefix':<12}  {'Status':<9}  {'Size':>9}")
        print(f"  {'-' * 12}  {'-' * 9}  {'-' * 9}")
        for row in sorted(entries, key=lambda row: (states.index(row[6]), row[0])):
            entry, status, reason, bytes_used = row[0], row[6], row[7], row[8]
            print(f"  {entry[:12]:<12}  {status.title():<9}  {size(bytes_used):>9}")
            if reason and reason != legacy_reason:
                if reason.startswith("changed or missing: "):
                    reason = "Changed or missing: " + Path(reason.removeprefix("changed or missing: ")).name
                line(reason, "    ")

    print()
    if any(row[7] == legacy_reason for row in rows):
        line("Older entries lack complete build metadata, so their validity is unknown.")
    if counts["stale"]:
        line("Stale entries will be rebuilt when the program next runs.")
    line("Use --format csv for full IDs, paths, compiler details, and flags.")


def list_cache(config_path, cache_override, output_format):
    root = (cache_override or config_path.parent / "source-cache").resolve()
    records, damaged = {}, {}
    entries = set()
    if root.exists():
        if not root.is_dir():
            raise ValueError(f"cache path is not a directory: {root}")
        for path in sorted(root.iterdir()):
            if path.is_dir() and re.fullmatch(r"[0-9a-f]{64}", path.name):
                entries.add(path.name)
            elif path.suffix == ".json" and re.fullmatch(r"[0-9a-f]{64}", path.stem):
                try:
                    record = cache_record(path)
                    records[record["entry"]] = record
                except (OSError, ValueError, TypeError) as error:
                    damaged[path.name] = str(error)
    entries.update(records)
    rows, digests = [], {}
    for entry in sorted(entries):
        directory = root / entry
        record, reason = records.get(entry), ""
        metadata = directory / "metadata.json"
        if metadata.is_file():
            try:
                record = cache_record(metadata)
                if record["entry"] != entry:
                    raise ValueError("entry does not match its directory")
            except (OSError, ValueError, TypeError) as error:
                record, reason = None, f"invalid metadata: {error}"
        record = record or {}
        status = "unknown"
        hashes = record.get("inputs")
        if valid_hashes(hashes):
            status = "valid"
            for filename, expected in {**hashes, **record["dependencies"]}.items():
                if filename not in digests:
                    try:
                        digests[filename] = digest_file(filename)
                    except OSError:
                        digests[filename] = None
                if digests[filename] != expected:
                    status, reason = "stale", f"changed or missing: {filename}"
                    break
        else:
            reason = reason or "legacy entry without complete build metadata"
        if status == "valid" and entry not in records:
            status, reason = "unindexed", "inputs match, but no cache index selects this entry"
        executable = directory / ("program.exe" if os.name == "nt" else "program")
        if not executable.is_file():
            status, reason = "missing", "cached executable is missing"
        size = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        source = record.get("source", "")
        if not source:
            candidates = [p for p in record.get("dependencies", {}) if Path(p).suffix in (".cpp", ".cc", ".cxx")]
            if len(candidates) == 1:
                source = candidates[0]
        compiler = record.get("compiler", {})
        if not isinstance(compiler, dict):
            compiler = {}
        compiler_text = " ".join(str(compiler.get(k, "")) for k in ("id", "version", "path")).strip()
        rows.append([entry, source or "unknown", record.get("kind", "unknown"), compiler_text or "unknown",
                     record.get("config", "unknown"), json.dumps(record.get("flags", [])), status, reason, size])
    for name, reason in sorted(damaged.items()):
        rows.append([name, "unknown", "unknown", "unknown", "unknown", "[]", "invalid", reason, (root / name).stat().st_size])
    if output_format == "table" or (output_format == "auto" and sys.stdout.isatty()):
        print_cache(root, rows)
    else:
        print_listing(["entry", "source", "kind", "compiler", "config", "flags", "status", "reason", "bytes"], rows, output_format)
    return 0


def load_generated_manifest(path):
    contents = path.read_bytes()
    config = {}
    for line in contents.decode("utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in config:
            raise ValueError(f"duplicate manifest key: {key}")
        config[key] = json.loads(value)
    if config.get("schema") != 1:
        raise ValueError("unsupported intellect.toml schema")
    if config["compiler_id"] not in ("GNU", "Clang", "MSVC"):
        raise ValueError("source runner supports GCC, GNU-style Clang, and MSVC")
    if config["compiler_id"] == "Clang" and config["compiler_frontend"] == "MSVC":
        raise ValueError("clang-cl is not supported by the source runner")
    return config, hashlib.sha256(contents).hexdigest()


def execution_environment(config):
    env = {k.upper() if os.name == "nt" else k: v for k, v in os.environ.items()}
    paths = [str(Path(config["cxx"]).parent), *config["runtime_dirs"], env.get("PATH", "")]
    env["PATH"] = os.pathsep.join(paths)
    for name in ("MODE", "REPORT", "WARMUPS", "SAMPLES", "KERNEL", "TRACE"):
        env.pop("INTELLECT_CAPTURE_" + name, None)
    return env


def compiler_environment(config, execution_env):
    env = execution_env.copy()
    if config["vcvarsall"]:
        bat = config["vcvarsall"]
        if any(c in bat for c in '"%\r\n&|<>^'):
            raise ValueError("unsupported character in recorded vcvarsall path")
        arch = config["vcvars_arch"]
        if arch not in ("x64", "x86", "amd64_arm64"):
            raise ValueError("unsupported recorded MSVC architecture")
        command = f'cmd.exe /d /s /c ""{bat}" {arch} >nul && set"'
        if config["vswhere"]:
            env["PATH"] = str(Path(config["vswhere"]).parent) + os.pathsep + env.get("PATH", "")
        result = subprocess.run(command, env=env, capture_output=True, text=True, check=True, timeout=60)
        for line in result.stdout.splitlines():
            key, sep, value = line.partition("=")
            if sep and key:
                env[key.upper()] = value
    return env


def compiler_identity(config, env):
    msvc = config["compiler_id"] == "MSVC"
    result = subprocess.run([config["cxx"], "/Bv" if msvc else "--version"],
                            env=env, capture_output=True, text=True, timeout=30)
    identity = result.stdout + result.stderr
    version = config["compiler_version"]
    if msvc and version.endswith(".0"):
        version = version[:-2]
    family = "Microsoft" if msvc else "clang" if config["compiler_id"] == "Clang" else r"g\+\+|gcc|GCC|Free Software Foundation"
    if version not in identity or not re.search(family, identity):
        raise ValueError("recorded compiler identity changed; reconfigure and rebuild Intellect")


def doctor(config_path, cache_override):
    config_path = config_path.resolve()
    cache = (cache_override or config_path.parent / "source-cache").resolve()
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    print(f"Config: {config_path}")
    print(f"Source cache: {cache} ({'exists' if cache.is_dir() else 'not created'})")
    failures = []
    if cache.exists() and not cache.is_dir():
        failures.append(f"cache path is not a directory: {cache}")
    try:
        config, _ = load_generated_manifest(config_path)
    except (OSError, ValueError, KeyError) as error:
        failures.append(f"cannot load generated config: {error}; reconfigure Intellect")
    else:
        print(f"Source compiler: {config['cxx']} ({config['compiler_id']} {config['compiler_version']})")
        try:
            compiler_identity(config, execution_environment(config))
            print("Compiler identity: matches config")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            failures.append(f"source compiler unavailable: {error}")
        for field in ("libraries", "includes"):
            for value in config[field]:
                valid = Path(value).is_dir() if field == "includes" else Path(value).is_file()
                if not valid:
                    failures.append(f"missing {'include directory' if field == 'includes' else 'library'}: {value}; rebuild Intellect")
        for field in ("vcvarsall", "vswhere"):
            if config[field] and not Path(config[field]).is_file():
                failures.append(f"missing {field}: {config[field]}; reconfigure the toolchain")
        if config["symbols"] and not Path(config["symbols"][0]).is_file():
            failures.append(f"missing symbol tool: {config['symbols'][0]}; reconfigure the toolchain")
        print(f"Recorded native JIT: {config['jit_cc'] or 'PATH lookup'}")
        print(f"Recorded LLVM JIT: {config['jit_clang'] or 'PATH lookup'}")
        if not failures:
            print("Source runner: recorded tools and build files found (no compilation probe)")
    for failure in failures:
        print(f"FAIL: {failure}")
    return 1 if failures else 0


def dependencies(path, msvc):
    if msvc:
        data = json.loads(path.read_text(encoding="utf-8-sig"))["Data"]
        return [data["Source"], *data.get("Includes", [])]
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    _, _, text = text.partition(": ")
    words = re.findall(r"(?:\\.|[^\s])+", text)
    return [re.sub(r"\\([\s#:])", r"\1", word).replace("$$", "$") for word in words]


def run_compiler(args, env, cwd, verbose):
    if verbose:
        print("intellect: compile " + subprocess.list2cmdline(args), file=sys.stderr)
    result = subprocess.run(args, env=env, cwd=cwd, capture_output=True, text=True, timeout=180)
    if result.returncode:
        sys.stderr.write(result.stdout + result.stderr)
        raise RuntimeError(f"compiler failed with exit {result.returncode}")
    return result.stdout


def build(source, config_path, config_digest, config, cache, env, verbose):
    inputs = [source, Path(__file__), *map(Path, config["libraries"])]
    fingerprints = {str(p): digest_file(p) for p in inputs}
    fingerprints[str(config_path)] = config_digest
    key = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    root = cache
    root.mkdir(parents=True, exist_ok=True)
    index = root / (key + ".json")
    try:
        saved = cache_record(index)
        valid = all(digest_file(p) == checksum for p, checksum in saved["dependencies"].items())
        executable = root / saved["entry"] / ("program.exe" if os.name == "nt" else "program")
        if valid and executable.is_file():
            if verbose:
                print(f"intellect: cache hit {executable}", file=sys.stderr)
            return executable, saved["kind"]
    except (OSError, ValueError, KeyError):
        pass
    if verbose:
        print(f"intellect: cache miss {source}", file=sys.stderr)
    env = compiler_environment(config, env)
    compiler_identity(config, env)
    temporary = Path(tempfile.mkdtemp(prefix="compile-", dir=root))
    try:
        started = time.time_ns()
        msvc = config["compiler_id"] == "MSVC"
        obj = temporary / ("source.obj" if msvc else "source.o")
        deps = temporary / ("deps.json" if msvc else "deps.d")
        executable = temporary / ("program.exe" if os.name == "nt" else "program")
        command = [config["cxx"], *config["flags"]]
        command += [("/I" if msvc else "-I") + p for p in config["includes"]]
        command += [("/D" if msvc else "-D") + p for p in config["definitions"]]
        command += (["/FIsource_capture_entry.hpp"] if msvc else ["-include", "source_capture_entry.hpp"])
        if msvc:
            command += ["/nologo", "/c", str(source), "/Fo" + str(obj), "/sourceDependencies", str(deps)]
        else:
            command += ["-c", str(source), "-o", str(obj), "-MMD", "-MF", str(deps), "-MT", "source"]
        run_compiler(command, env, temporary, verbose)
        symbols = run_compiler([*config["symbols"], str(obj)], env, temporary, verbose)
        has_main = re.search(r"(?:External\s+\|\s+|[Tt]\s+)_?main\s*$", symbols, re.MULTILINE)
        kind = "program" if has_main else "kernel"
        command = [config["cxx"], *config["flags"], str(obj), *config["links"]]
        command += (["/Fe" + str(executable), "/link", "/SUBSYSTEM:CONSOLE", *config["link_flags"]] if msvc else
                    ["-o", str(executable), *config["link_flags"]])
        run_compiler(command, env, temporary, verbose)
        paths = dependencies(deps, msvc)
        if not paths:
            raise RuntimeError("compiler did not report source dependencies")
        hashes = {str(Path(p).resolve()): digest_file(p) for p in paths}
        if any(Path(p).stat().st_mtime_ns > started for p in paths) or any(
                digest_file(p) != checksum for p, checksum in fingerprints.items()):
            raise RuntimeError("source, dependencies, or build inputs changed during compilation; rerun")
        # Each publication owns its directory, including concurrent rebuilds of
        # one input key and repairs of entries with missing executables.
        entry = os.urandom(32).hex()
        destination = root / entry
        saved = {"dependencies": hashes, "inputs": fingerprints, "entry": entry, "kind": kind,
                 "source": str(source), "config": str(config_path), "flags": config["flags"],
                 "compiler": {"path": config["cxx"], "id": config["compiler_id"], "version": config["compiler_version"]}}
        (temporary / "metadata.json").write_text(json.dumps(saved, sort_keys=True), encoding="utf-8")
        temporary.rename(destination)
        fd, path = tempfile.mkstemp(prefix="index-", dir=root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(saved, stream, sort_keys=True)
            try:
                os.replace(path, index)
            except PermissionError:
                if not index.is_file():
                    raise
        finally:
            Path(path).unlink(missing_ok=True)
        return destination / executable.name, kind
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def capture_program(executable, command, options, tail, env):
    values = {"--warmups": "3", "--samples": "15", "--format": "auto"}
    allowed = {"emit": {"--output", "--kernel"},
               "bench": {"--warmups", "--samples", "--kernel", "--format"},
               "inspect": {"--format"}, "profile": {"--format"}}[command]
    iterator = iter(options)
    for option in iterator:
        if option not in allowed:
            if option in ("--emit", "--device", "--compiler", "--work-root", "--name", "--abi", "--no-opt", "--bindings"):
                raise UsageError(f"{option} does not apply to main() programs; choose the device and backend in your code")
            raise UsageError(f"{option} does not apply to {command} for main() programs")
        value = next(iterator, None)
        if value is None:
            raise UsageError(f"{option} needs a value")
        if option == "--format" and value not in ("auto", "table", "csv"):
            raise UsageError("--format must be auto, table, or csv")
        if option in ("--warmups", "--samples", "--kernel"):
            minimum = 0 if option == "--warmups" else 1
            maximum = 2147483647 if option == "--kernel" else 10000
            if not value.isascii() or not value.isdecimal() or not minimum <= int(value) <= maximum:
                raise UsageError(f"{option} is out of range")
        values[option] = value
    table = command != "emit" and (values["--format"] == "table" or
                                   (values["--format"] == "auto" and sys.stdout.isatty()))
    with tempfile.TemporaryDirectory(prefix="intellect-capture-") as directory:
        report = Path(directory) / "report"
        env.update(INTELLECT_CAPTURE_MODE=command, INTELLECT_CAPTURE_REPORT=str(report),
                   INTELLECT_CAPTURE_FORMAT="table" if table else "csv",
                   INTELLECT_CAPTURE_WARMUPS=values["--warmups"],
                   INTELLECT_CAPTURE_SAMPLES=values["--samples"])
        if "--kernel" in values:
            env["INTELLECT_CAPTURE_KERNEL"] = values["--kernel"]
        if command == "profile" and env.get("VIZ", "") not in ("", "0") and env.get("VIZ_PATH"):
            # The capture library writes the trace with the profile attached;
            # VIZ=1 would also make the program serve or rewrite it at exit.
            env.update(VIZ="0", INTELLECT_CAPTURE_TRACE=os.path.abspath(env["VIZ_PATH"]))
        if table:
            print("Program output\n--------------", file=sys.stderr, flush=True)
        result = subprocess.run([str(executable), *tail], env=env, stdout=sys.stderr)
        if table:
            print(file=sys.stderr, flush=True)
        error = report.with_suffix(".error")
        if result.returncode:
            if error.exists():
                print("intellect: " + error.read_text(), file=sys.stderr)
            return result.returncode if result.returncode >= 0 else 128 - result.returncode
        if error.exists():
            raise RuntimeError(error.read_text())
        if not report.exists() or not report.stat().st_size:
            required = "compilations" if command in ("emit", "inspect") else "supported calls"
            raise RuntimeError(f"no kernels captured on the main thread; {command} needs {required}")
        if "--output" in values:
            shutil.copyfile(report, values["--output"])
        else:
            sys.stdout.flush()
            sys.stdout.buffer.write(report.read_bytes())
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--command", choices=["run", "emit", "bench", "inspect", "profile", "doctor", "list"], required=True)
    parser.add_argument("--list-kind", choices=["cache", "trace"])
    parser.add_argument("--format", choices=["auto", "table", "csv"], default="auto")
    parser.add_argument("--kernel-arg", action="append", default=[])
    parser.add_argument("--program-arg", action="append", default=[])
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "list":
        if args.args or args.kernel_arg or args.program_arg or args.verbose:
            raise UsageError("list takes no program or kernel arguments")
        if args.list_kind == "cache":
            if args.source is not None:
                raise UsageError("list cache takes no source file")
            return list_cache(args.config, args.cache_dir, args.format)
        if args.list_kind == "trace":
            if args.source is None:
                raise UsageError("list trace requires a saved .json or .html file")
            if args.cache_dir is not None:
                raise UsageError("--cache-dir does not apply to list trace")
            return list_trace(args.source, args.format)
        raise UsageError("list requires cache or trace")
    if args.command == "doctor":
        return doctor(args.config, args.cache_dir)
    if args.source is None:
        raise UsageError("--source is required")
    source = args.source.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    config, config_digest = load_generated_manifest(config_path)
    env = execution_environment(config)
    cache = (args.cache_dir or config_path.parent / "source-cache").resolve()
    executable, kind = build(source, config_path, config_digest, config, cache, env, args.verbose)
    tail = args.args[1:] if args.args[:1] == ["--"] else args.args
    if kind == "program":
        if args.command != "run":
            return capture_program(executable, args.command, args.program_arg, tail, env)
        if args.program_arg:
            raise UsageError("kernel options do not apply to main() programs; choose execution settings in your code")
    if kind == "kernel" and tail:
        raise UsageError("kernel targets take no arguments after the target; put kernel options before it")
    kernel_args = args.kernel_arg if kind == "kernel" else []
    result = subprocess.run([str(executable), *kernel_args, *tail], env=env)
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except UsageError as error:
        print(f"intellect: {error}", file=sys.stderr)
        sys.exit(2)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"intellect: error: {error}", file=sys.stderr)
        sys.exit(1)
