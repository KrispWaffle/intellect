"""Check offline trace inspection and read-only cache discovery through the CLI."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.cli = str(Path(args.cli).resolve())
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        root = Path(directory).resolve()
        missing_config = root / "missing.toml"
        env = dict(os.environ, VIZ="0", VIZ_PATH="")

        def run(kind, *tail, cache=None, config=missing_config, fmt="csv", code=0):
            argv = [args.cli, "list", "--format", fmt]
            if kind == "cache":
                argv += ["--config", str(config)]
            if cache is not None:
                argv += ["--cache-dir", str(cache)]
            argv += [kind, *map(str, tail)]
            result = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True, timeout=180)
            assert result.returncode == code, (argv, result.returncode, result.stdout, result.stderr)
            assert "Traceback" not in result.stderr, result.stderr
            return result

        trace = {"version": 1, "kernels": [
            {"id": 3, "name": 'attention, "projection" </script>', "backend": "CUDA", "shape": [8, 16],
             "compiled_ids": [2, 4], "compiled_sources": ["train.cpp:42", "train.cpp:42"],
             "schedule": "Default", "steps": [{"kind": "schedule", "stages": [
                 {"index": 0, "schedule": "split(0,64)+unroll(0,8)"}, {"index": 1, "schedule": "scalar"}]}]},
            {"id": 4, "name": "loss", "backend": "C", "shape": [], "steps": []}], "events": []}
        raw = root / "capture.json"
        raw.write_text(json.dumps(trace), encoding="utf-8")
        page = root / "capture.html"
        page.write_text("<!doctype html><script type='application/json' id='trace'>" +
                        json.dumps(trace).replace("<", "\\u003c") + "</script>", encoding="utf-8")
        json_report = run("trace", raw).stdout
        assert run("trace", page).stdout == json_report
        rows = list(csv.DictReader(io.StringIO(json_report)))
        assert len(rows) == 2 and rows[0]["name"] == trace["kernels"][0]["name"], rows
        assert rows[0]["kernel_ids"] == "2;4" and rows[0]["source"] == "train.cpp:42", rows
        assert rows[0]["shape"] == "[8,16]" and rows[1]["shape"] == "[]", rows
        assert rows[0]["schedule"] == "Default" and rows[0]["stages"] == "S0: split(0,64)+unroll(0,8); S1: scalar", rows
        assert "graph_id" in run("trace", page, fmt="table").stdout
        assert not missing_config.exists(), "trace listing must not create a config"
        hostile = {"version": 1, "kernels": [{"id": 10**30, "name": "red\x1b[31m\x07\u009b2J", "backend": "C",
                                               "shape": [10**30], "steps": []}]}
        raw.write_text(json.dumps(hostile), encoding="utf-8")
        for fmt in ("csv", "table"):
            listed = run("trace", raw, fmt=fmt).stdout
            assert not any(c in listed for c in "\x1b\x07\u009b"), ("control characters reach the terminal", listed)
            assert str(int(float(10**30))) in listed, ("huge integers print as their value", listed)
        for invalid in ("[]", "{}", '{"version":2,"kernels":[]}',
                        '{"version":1,"kernels":[null]}',
                        '{"version":1,"kernels":[{"id":1,"shape":"bad"}]}',
                        '{"version":1,"kernels":[{"id":1,"steps":[{"kind":"schedule","stages":[null]}]}]}',
                        "<html>not a trace</html>", "<script id='trace' type='application/json'>{"):
            raw.write_text(invalid, encoding="utf-8")
            result = run("trace", raw, code=1)
            assert not result.stdout, "malformed traces must not produce partial tables"
        run("trace", root / "absent.json", code=1)
        run("trace", code=2)
        run("trace", page, cache=root, code=2)

        cache = root / "cache"
        assert list(csv.DictReader(io.StringIO(run("cache", cache=cache).stdout))) == []
        assert not cache.exists(), "listing an absent cache must not create it"
        cache.mkdir()
        source = root / "model.cpp"
        source.write_text("int main() { return 0; }", encoding="utf-8")
        library = root / "intellect.lib"
        library.write_bytes(b"library")
        header = root / "input.hpp"
        header.write_text("constexpr int input = 1;", encoding="utf-8")
        key, entry = "a" * 64, "b" * 64
        artifact = cache / entry
        artifact.mkdir()
        executable = artifact / ("program.exe" if os.name == "nt" else "program")
        executable.write_bytes(b"listing must never execute this file")
        record = {"format": "intellect-source-cache-2", "entry": entry, "kind": "program", "source": str(source),
                  "config": str(missing_config),
                  "compiler": {"id": "test", "version": "1", "path": "compiler-must-not-run"},
                  "flags": ["-O2"], "dependencies": {str(header): digest(header)},
                  "inputs": {str(source): digest(source)},
                  "libraries": {}}
        metadata = artifact / "metadata.json"
        metadata.write_text(json.dumps(record), encoding="utf-8")
        index = cache / (key + ".json")
        index.write_text(json.dumps(record), encoding="utf-8")

        def cache_rows():
            return list(csv.DictReader(io.StringIO(run("cache", cache=cache).stdout)))

        def snapshot():
            return {str(p): (p.stat().st_mtime_ns, digest(p)) for p in cache.rglob("*") if p.is_file()}

        before = snapshot()
        rows = cache_rows()
        assert len(rows) == 1 and rows[0]["status"] == "valid", rows
        assert rows[0]["source"] == str(source) and "test 1" in rows[0]["compiler"], rows
        assert json.loads(rows[0]["flags"]) == ["-O2"]
        assert int(rows[0]["bytes"]) == sum(p.stat().st_size for p in artifact.rglob("*") if p.is_file())
        assert snapshot() == before, "listing must not write to the cache"
        for libraries, status in (({str(library): "0:0"}, "stale"), ({}, "valid")):
            for path in (metadata, index):
                path.write_text(json.dumps({**record, "libraries": libraries}), encoding="utf-8")
            assert cache_rows()[0]["status"] == status
        source.write_text("int main() { return 1; }", encoding="utf-8")
        assert cache_rows()[0]["status"] == "stale"
        source.write_text("int main() { return 0; }", encoding="utf-8")
        header.write_text("constexpr int input = 2;", encoding="utf-8")
        assert cache_rows()[0]["status"] == "stale"
        header.write_text("constexpr int input = 1;", encoding="utf-8")
        index.unlink()
        assert cache_rows()[0]["status"] == "unindexed", "superseded artifacts retain build metadata without claiming a cache hit"
        metadata.unlink()
        assert cache_rows()[0]["status"] == "unknown", "entries without metadata are not reported valid"
        executable.unlink()
        assert cache_rows()[0]["status"] == "missing"
        index.write_text('{"entry":"../outside","dependencies":null}', encoding="utf-8")
        assert any(row["status"] == "invalid" for row in cache_rows())

        if args.config:
            real_cache = root / "real-cache"
            command = [args.cli, "--config", str(args.config.resolve()), "--cache-dir", str(real_cache),
                       "--verbose", str(source)]
            for expected in ("cache miss", "cache hit"):
                result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=180)
                assert result.returncode == 0 and expected in result.stderr, (result.stdout, result.stderr)
            actual = list(csv.DictReader(io.StringIO(run("cache", cache=real_cache).stdout)))
            assert len(actual) == 1 and actual[0]["status"] == "valid" and actual[0]["source"] == str(source), actual
            executable = real_cache / actual[0]["entry"] / ("program.exe" if os.name == "nt" else "program")
            executable.unlink()
            result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=180)
            assert result.returncode == 0 and "cache miss" in result.stderr, result.stderr
            index = next(real_cache.glob("*.json"))
            for invalid in ("[]", '{"dependencies":null}',
                            json.dumps({"entry": "../outside", "kind": "program", "dependencies": {str(source): digest(source)}})):
                index.write_text(invalid, encoding="utf-8")
                result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=180)
                assert result.returncode == 0 and "cache miss" in result.stderr and "Traceback" not in result.stderr, result.stderr
    print("cache and offline trace listing checks passed")


if __name__ == "__main__":
    main()
