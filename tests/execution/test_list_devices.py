"""Check read-only device discovery and opt-in compilation/execution probes."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--cuda", action="store_true",
                        help="probe a CUDA device too; skip with 77 when none is found")
    parser.add_argument("--require", action="store_true", help="fail instead of skipping")
    args = parser.parse_args()
    cli = str(args.cli.resolve())
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        env = dict(os.environ, PATH="", VIZ="1", VIZ_PATH=str(Path(directory, "unexpected.html")))

        # Dawn and the Vulkan drivers it loads print their own warnings, so stderr
        # can be required empty only when Dawn cannot load. The loader searches for
        # a bare name, so only a missing absolute path surely hides Dawn.
        dawn = Path(os.environ.get("INTELLECT_DAWN", ""))
        dawn_hidden = dawn.is_absolute() and not dawn.exists()

        def own_lines(stderr):
            return [line for line in stderr.splitlines() if line.startswith(("intellect:", "viz:"))]

        def run(subject, format="csv", before=(), after=(), environment=env, code=0):
            argv = [cli, "list", "--format", format, *before, subject, *after]
            result = subprocess.run(argv, cwd=directory, env=environment,
                                    capture_output=True, text=True, timeout=120)
            assert result.returncode == code, (argv, result.returncode, result.stdout, result.stderr)
            assert not (result.stderr if dawn_hidden else own_lines(result.stderr)), (argv, result.stderr)
            return result.stdout

        error = subprocess.run([cli, "list", "nothing"], cwd=directory, env=env,
                               capture_output=True, text=True, timeout=120)
        assert error.returncode and own_lines(error.stderr), "the stderr check must catch the CLI's errors"

        devices = list(csv.DictReader(io.StringIO(run("devices"))))
        cpu = [row for row in devices if row["device"] == "cpu"]
        assert {row["backend"] for row in cpu} == {"c", "llvm", "asm"}
        cuda = [row for row in devices if row["backend"] == "cuda"]
        assert cuda, "disabled or unavailable CUDA must be reported explicitly"
        found = [row for row in cuda if row["status"] == "device found"]
        if args.cuda and not found:
            print(f"no CUDA device: {cuda[0]['details']}", file=sys.stderr)
            sys.exit(1 if args.require else 77)
        webgpu = [row for row in devices if row["backend"] == "wgsl"]
        assert webgpu, "a missing Dawn or adapter must be reported explicitly"
        adapters = [row for row in webgpu if row["status"] == "adapter found"]
        assert args.cuda or not found, "hide the GPU (CUDA_VISIBLE_DEVICES=-1) or pass --cuda"
        assert args.cuda or not adapters, "hide Dawn (INTELLECT_DAWN=missing) or pass --cuda"
        for row in devices:
            assert row["status"] in {"compiler found", "device found", "adapter found", "unavailable"}
            assert row["details"]
            if row["status"] != "unavailable":
                assert "execution not probed" in row["details"]
            if row["status"] == "device found":
                assert re.fullmatch(r"cuda:\d+", row["device"])
                assert row["name"] and int(row["memory_bytes"]) > 0
            if row["status"] == "adapter found":
                assert re.fullmatch(r"webgpu:\d+", row["device"]) and row["name"]
        # The terminal view wraps to the width; only a single word may overflow it.
        for width in (100, 80, 40):
            table = run("devices", "table", environment=dict(env, COLUMNS=str(width)))
            lines = table.splitlines()
            assert lines[0].startswith("Execution devices"), table
            header = next(line for line in lines if line.startswith("Device"))
            assert ("Details" in header) == (width >= 80), "details go below the rows of a narrow table"
            start = header.find("Details") if "Details" in header else 4
            for line in lines:
                assert line == line.rstrip(), (width, line)
                assert len(line) <= width or " " not in line[start:].strip(), (width, line)
            assert "memory_bytes" not in table and "execution not probed" not in table, table
            flat = " ".join(table.split())
            for row in devices:
                assert " ".join((row["device"], row["backend"], row["status"])) in flat, (row, table)
                if row["details"].startswith("Dawn not found"):
                    assert "intellect doctor" in flat, "the table leaves the loader's error to doctor"
                    continue
                assert " ".join(row["details"].removesuffix("; execution not probed").split()) in flat, (row, table)
                if row["status"] in {"device found", "adapter found"}:
                    assert row["name"] in flat, (row, table)
                if row["memory_bytes"]:
                    assert re.search(re.escape(row["name"]) + r", \d+\.\d [KMGT]iB; ", flat), (row, table)
        assert run("devices", "auto") == run("devices", "csv")
        assert not list(Path(directory).iterdir()), "listing must not create traces or artifacts"

        temporary = Path(directory, "probe-temp")
        temporary.mkdir()
        # GPU drivers keep shader caches of their own beside intellect's.
        cache = Path(directory, "cache")
        cache.mkdir()
        normal = dict(os.environ, VIZ="1", VIZ_PATH=str(Path(directory, "unexpected.html")),
                      TMP=str(temporary), TEMP=str(temporary), TMPDIR=str(temporary),
                      XDG_CACHE_HOME=str(cache))
        inventory = list(csv.DictReader(io.StringIO(run("devices", environment=normal))))
        expected = {(row["device"], row["backend"]): row for row in inventory}
        available = {key for key, row in expected.items() if row["status"] != "unavailable"}
        native = {key for key in available if key[0] == "cpu"}
        assert native, "the test toolchain must provide at least one discoverable native backend"

        def probe_rows(before=(), after=(), environment=normal, code=0):
            rows = list(csv.DictReader(io.StringIO(run("devices", before=before, after=after,
                                                      environment=environment, code=code))))
            keyed = {(row["device"], row["backend"]): row for row in rows}
            assert len(keyed) == len(rows) and keyed.keys() == expected.keys(), (inventory, rows)
            for key, row in keyed.items():
                assert row["details"], row
                if key not in available:
                    assert row == expected[key], "unavailable optional backends remain unavailable"
                else:
                    assert row["status"] in {"probe passed", "probe failed"}, row
                    assert "execution not probed" not in row["details"], row
            assert not list(temporary.iterdir()), "probes must remove their temporary native artifacts"
            assert not Path(cache, "intellect").exists(), "probes must not use the module cache"
            assert not Path(directory, "unexpected.html").exists(), "probes must suppress inherited tracing"
            return keyed

        for before, after in ((("--probe",), ()), ((), ("--probe",)),
                              (("--p",), ()), ((), ("--p",))):
            probed = probe_rows(before, after)
            assert all(probed[key]["status"] == "probe passed" for key in available), probed
        assert {p.name for p in Path(directory).iterdir()} == {"probe-temp", "cache"}, "probes must not write to cwd"

        blocked = Path(directory, "not-a-directory")
        blocked.write_text("unchanged", encoding="utf-8")
        failing = dict(normal, TMP=str(blocked), TEMP=str(blocked), TMPDIR=str(blocked))
        failed = probe_rows(after=("--probe",), environment=failing, code=1)
        assert all(failed[key]["status"] == "probe failed" for key in native), failed
        assert all(re.search("temp|directory", failed[key]["details"], re.IGNORECASE) for key in native), failed
        assert blocked.read_text(encoding="utf-8") == "unchanged"
        assert {p.name for p in Path(directory).iterdir()} == {"probe-temp", "cache", "not-a-directory"}
    print("device discovery and execution probe checks passed")


if __name__ == "__main__":
    main()
