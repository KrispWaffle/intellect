"""Exercise the command boundary, built-in kernels, and the cache command."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--cc", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        trace_path = Path(directory, "trace.json")
        environment = dict(os.environ, VIZ="0", VIZ_PATH=str(trace_path))

        def run(*argv, code=0, output=None, error=None, env=None):
            result = subprocess.run([args.cli, *map(str, argv)], cwd=directory,
                                    env={**environment, **(env or {})},
                                    capture_output=True, text=True, timeout=60)
            assert result.returncode == code, (argv, result.returncode, result.stdout, result.stderr)
            if output is not None:
                assert output in result.stdout, (argv, result.stdout)
            if error is not None:
                assert error in result.stderr, (argv, result.stderr)
            return result

        overview = run(output="Usage: intellect")
        assert not overview.stderr
        assert "void kernel(" not in overview.stdout
        assert "--device" not in overview.stdout
        assert "--warmups" not in overview.stdout
        for flag in ("--help", "-h"):
            assert run(flag).stdout == overview.stdout
        assert run("--version").stdout == f"intellect {args.version}\n"
        assert run("doctor").stdout.startswith(f"intellect {args.version}\n")
        run("run", "--version", code=2, error="unknown argument")
        assert run("--emit", "asm", "-h").stdout == overview.stdout
        for command in ("run", "emit", "bench", "inspect", "profile", "doctor", "list", "cache"):
            detail = run(command, "--help", output=f"Usage: intellect {command}")
            assert not detail.stderr
            assert run(command, "-h").stdout == detail.stdout
        run("run", "--help", output="Programs with main() choose their own device")
        emit_help = run("emit", "--help", output="--output FILE").stdout
        assert "--warmups" not in emit_help
        run("bench", "--help", output="--warmups N")
        run("bench", "--help", output="--suite [DIR]")
        for command in ("inspect", "profile", "bench"):
            run(command, "--help", output="--format FORMAT")
        for command in ("run", "emit", "bench", "inspect", "profile"):
            run(command, "--help", output="--viz")
            run(command, "--help", output="--no-viz")

        listing = run("list", output="Usage: intellect list").stdout
        for name in ("cache", "devices", "trace"):
            assert name in listing
        assert "benchmark  " not in listing and "example    " not in listing
        run("list", "trace", code=2, error="needs a saved")
        run("list", "devices", "extra", code=2, error="unexpected argument")
        run("list", "devices", "--format", "invalid", code=2, error="--format")
        run("list", "cache", "--cache-dir", code=2, error="needs a value")
        run("list", "devices", "--cache-dir", "missing", code=2, error="only to list cache")
        run("list", "cache", "--config", "missing", code=2, error="unexpected argument to list cache: --config")
        run("list", "devices", "--help", output="Usage: intellect list")
        for flag in ("--probe", "--p"):
            run("list", "--help", output=flag)
            run("list", flag, code=2, error="list needs")
            for subject, tail in (("cache", ()), ("trace", ("missing.html",))):
                run("list", flag, subject, *tail, code=2, error="only to list devices")
                run("list", subject, *tail, flag, code=2, error="only to list devices")
            run("list", "devices", flag, "extra", code=2, error="unexpected argument")
            run("list", "devices", "--", flag, code=2, error="unexpected argument")
            run("run", flag, "matmul", code=2)
        for flag in ("--probe=1", "--probe=true", "--p=1"):
            run("list", flag, "devices", code=2)
            run("list", "devices", flag, code=2)
        run("run", "--compiler", args.cc, "matmul", output="22 28 49 64")
        run("--compiler", args.cc, "reduction", output="6 15")
        for argv in (("--viz", "run", "matmul"),
                     ("run", "matmul", "--viz"),
                     ("--example", "matmul", "--run", "--viz")):
            result = run("--compiler", args.cc, *argv, output="22 28 49 64")
            trace = json.loads(trace_path.read_text())
            assert len(trace["kernels"]) == 1, trace
            assert {event["cat"] for event in trace["events"]} >= {"codegen", "compile", "run"}
            assert result.stderr.count("viz: wrote") == 1, result.stderr
            trace_path.unlink()
        run("--viz", "emit", "matmul", "--no-viz", env={"VIZ": "1"}, output="void kernel(")
        assert not trace_path.exists()
        run("emit", "--output", "--viz", "neuron")
        assert "void kernel(" in Path(directory, "--viz").read_text()
        assert not trace_path.exists()
        for flag in ("--viz=", "--viz=1", "--viz=true", "--no-viz=0"):
            run(flag, "emit", "matmul", code=2, error="take no value")
            run("emit", "matmul", flag, code=2, error="take no value")
        viewer = subprocess.Popen([args.cli, "inspect", "matmul", "--viz"], cwd=directory,
                                  env={**environment, "VIZ_PATH": "", "VIZ_PORT": "0", "VIZ_BROWSER": "0"},
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            lines = []
            reader = threading.Thread(target=lambda: lines.extend([viewer.stdout.readline(), viewer.stderr.readline()]),
                                      daemon=True)
            reader.start()
            reader.join(60)
            assert len(lines) == 2 and lines[0].startswith("kernel_id,") and "viz: serving" in lines[1], lines
            assert viewer.poll() is None
        finally:
            viewer.kill()
            viewer.communicate()
        run("--viz", code=2, error="missing target")
        run("list", "--viz", code=2, error="list does not accept")
        run("emit", "matmul", "--", "--viz", code=2, error="after the target")
        assert not trace_path.exists()
        run("--emit", "cuda", "emit", "matmul", output="__global__")
        run("--device", "cuda:2", "emit", "matmul", output="__global__")
        run("--device", "cpu", "--emit", "cuda", "run", "matmul", code=2, error="conflicts")
        run("--device", "cuda", "--emit", "c", "emit", "matmul", code=2, error="conflicts")
        run("--device", "cuda:-1", "emit", "matmul", code=2, error="nonnegative")
        run("emit", "--name", "demo", "neuron", output="void demo(")
        run("--device", "cpu", "--name", "--emit", "run", "matmul", code=1, error="kernel name '--emit'")
        run("--device", "cuda", "--name", "--emit", "emit", "matmul", code=1, error="kernel name '--emit'")
        for argv in (("run", "basic"), ("basic",), ("bench", "cpu_schedule")):
            run(*argv, code=2, error="unknown target")
        run("bench", "--compiler", args.cc, "--samples", "2", "--warmups", "0", "reduction",
            output="samples,output_elements,median_ms")
        run("emit", "simple", code=2, error="unknown target")
        run("run", code=2, error="missing target")
        run("list", "extra", code=2)
        run("--unknown", "basic", code=2)
        run("absent-task", code=2, error="unknown target")
        run("run", "matmul", "--example", "neuron", code=2, error="after the target")
        run("--samples", "2", "run", "matmul", code=2, error="require bench")
        Path(directory, "list").write_text("unsupported extensions do not shadow commands")
        run("list", output="Usage: intellect list")
        Path(directory, "basic").write_text("files need a C++ extension")
        run("basic", code=2, error="unsupported file extension")
        Path(directory, "unknown.txt").write_text("unsupported")
        run("unknown.txt", code=2, error="unsupported file extension")
        run("cache", output="Usage: intellect cache clean")
        run("cache", "extra", code=2, error="cache needs clean")
        run("--config", "x.toml", "cache", "clean", code=2, error="only --cache-dir")
        run("cache", "clean", "--config", "x.toml", code=2, error="unexpected argument")
        run("--viz", "cache", "clean", code=2, error="only --cache-dir")
        run("cache", "clean", "--cache-dir", code=2, error="needs a value")
        unrelated = Path(directory, "not-a-cache")
        unrelated.mkdir()
        (unrelated / "keep.txt").write_text("cache clean deletes only cache entries")
        run("cache", "clean", "--cache-dir", unrelated, output="Removed 0 cached programs")
        assert (unrelated / "keep.txt").exists()
    print("command-line checks passed")


if __name__ == "__main__":
    main()
