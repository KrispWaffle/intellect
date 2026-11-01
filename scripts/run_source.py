"""Compile one C++ file with the toolchain recorded by this Intellect build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


class UsageError(ValueError):
    pass


def digest_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        raise ValueError("source runner prototype supports GCC, GNU-style Clang, and MSVC")
    if config["compiler_id"] == "Clang" and config["compiler_frontend"] == "MSVC":
        raise ValueError("clang-cl is not supported by the source runner prototype")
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
        saved = json.loads(index.read_text())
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
        entry = hashlib.sha256(json.dumps([key, hashes], sort_keys=True).encode()).hexdigest()
        destination = root / entry
        try:
            temporary.rename(destination)
        except OSError:
            if not (destination / executable.name).is_file():
                raise
        saved = {"dependencies": hashes, "entry": entry, "kind": kind}
        fd, path = tempfile.mkstemp(prefix="index-", dir=root)
        try:
            with os.fdopen(fd, "w") as stream:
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
    parser.add_argument("--command", choices=["run", "emit", "bench", "inspect", "profile", "doctor"], required=True)
    parser.add_argument("--kernel-arg", action="append", default=[])
    parser.add_argument("--program-arg", action="append", default=[])
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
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
