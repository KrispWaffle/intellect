"""Check compiled-instance selection, passive profiles, and setup diagnostics."""
import argparse
import csv
import io
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cc", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cli tools ", dir=args.scratch) as directory:
        root = Path(directory)
        cache = root / "cache"
        trace_path = root / "trace.json"
        environment = dict(os.environ, VIZ="0", VIZ_PATH=str(trace_path))
        if os.name == "nt":
            environment = {key: value for key, value in environment.items()
                           if key.upper() not in ("INCLUDE", "LIB", "LIBPATH")
                           and not key.upper().startswith("VSCMD_")}

        def run(*tail, code=0, env=None):
            result = subprocess.run([args.cli, *map(str, tail)], cwd=root,
                                    env={**environment, **(env or {})},
                                    capture_output=True, text=True, timeout=180)
            assert result.returncode == code, (tail, result.returncode, result.stdout, result.stderr)
            return result

        def source(*tail, **kwargs):
            return run("--config", args.config, "--cache-dir", cache, *tail, **kwargs)

        def rows(result):
            parsed = list(csv.DictReader(io.StringIO(result.stdout)))
            assert parsed, result.stdout
            return parsed

        def native_calls(result, count):
            assert result.stderr.splitlines().count("first call") + result.stderr.splitlines().count("second call") == count, result.stderr
            assert "inspection program verified" in result.stderr, result.stderr

        setup = source("doctor", env={"VIZ": "1"})
        for label in ("Native C JIT:", "LLVM JIT", "CUDA", "Source compiler:", "Compiler identity: matches", "Config:", "Source cache:"):
            assert label in setup.stdout, setup.stdout
        assert str(cache) in setup.stdout and str(args.config.resolve()) in setup.stdout
        assert not cache.exists() and not trace_path.exists()
        inherited_report = root / "inherited-capture"
        inherited = {"INTELLECT_CAPTURE_MODE": "bench", "INTELLECT_CAPTURE_REPORT": str(inherited_report),
                     "INTELLECT_CAPTURE_KERNEL": "bad", "INTELLECT_CAPTURE_SAMPLES": "bad"}
        assert run("run", "--compiler", args.cc, "reduction", env=inherited).stdout.strip() == "6 15"
        assert not inherited_report.exists() and not inherited_report.with_suffix(".error").exists()
        for tail in (("doctor", "unexpected"), ("doctor", "--viz"), ("doctor", "--verbose"), ("doctor", "--samples", "1")):
            run(*tail, code=2)
        assert "cannot load generated config" in source("doctor", "--config", root / "missing.toml", code=1).stdout
        manifest = {key.strip(): json.loads(value) for key, value in
                    (line.split("=", 1) for line in args.config.read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))}
        for field, value, diagnostic in (("cxx", str(root / "missing-compiler"), "source compiler unavailable"),
                                         ("libraries", [str(root / "missing-library")], "missing library"),
                                         ("compiler_version", "not-installed", "compiler identity changed")):
            config = root / "broken.toml"
            config.write_text("\n".join(f"{key} = {json.dumps(item)}" for key, item in {**manifest, field: value}.items()))
            assert diagnostic in source("doctor", "--config", config, code=1).stdout
        assert not cache.exists()

        fixture = Path(__file__).resolve().parent
        program = fixture / "source_capture_inspect.cpp"
        inspected = source("inspect", program, "--viz", "argument reached main")
        native_calls(inspected, 5)
        assert "argument reached main" in inspected.stderr
        inventory = rows(inspected)
        assert [(r["kernel_id"], r["kernel"], r["backend"]) for r in inventory] == [
            ("1", "first", "c"), ("2", "unused", "c"), ("3", "second", "c"), ("4", "second", "c")], inventory
        assert all(r["inputs"] == "[2]" and r["output"] == "[2]" for r in inventory), inventory
        trace = json.loads(trace_path.read_text())
        compiled = {str(i): kernel["name"] for kernel in trace["kernels"] for i in kernel.get("compiled_ids", [])}
        assert compiled == {r["kernel_id"]: r["kernel"] for r in inventory}, trace
        trace_path.unlink()
        source(program, "--viz")
        trace = json.loads(trace_path.read_text())
        assert {str(i): kernel["name"] for kernel in trace["kernels"] for i in kernel.get("compiled_ids", [])} == compiled, trace
        trace_path.unlink()
        for kernel_id in ("1", "2", "3", "4"):
            emitted = source("emit", "--kernel", kernel_id, program)
            native_calls(emitted, 5)
            assert emitted.stdout.count("// Captured kernel") == 1, emitted.stdout
            assert f"// Captured kernel {kernel_id}:" in emitted.stdout
        for command in ("emit", "bench"):
            result = source(command, "--kernel", "99", program, code=1)
            assert not result.stdout and "kernel" in result.stderr.lower()
        assert not source("bench", "--kernel", "2", program, code=1).stdout
        sampled = source("bench", "--kernel", "1", "--warmups", "0", "--samples", "1", program)
        native_calls(sampled, 6)
        assert [r["kernel_id"] for r in rows(sampled)] == ["1"]
        sampled = source("bench", "--warmups", "0", "--samples", "1", program)
        native_calls(sampled, 8)
        assert [r["kernel_id"] for r in rows(sampled)] == ["3", "1", "4"]
        profiled = source("profile", program)
        native_calls(profiled, 5)
        profile = {r["kernel_id"]: r for r in rows(profiled) if r["kind"] == "kernel"}
        assert set(profile) == {"1", "3", "4"}, profile
        assert {k: int(r["calls"]) for k, r in profile.items()} == {"1": 2, "3": 2, "4": 1}, profile
        assert int(profile["1"]["failures"]) == 1, profile
        for row in profile.values():
            assert 0 <= float(row["min_ms"]) <= float(row["mean_ms"]) <= float(row["max_ms"]), row
            assert float(row["total_ms"]) >= float(row["max_ms"]), row
        native_calls(source("profile", program, "exit"), 5)
        for command, options in (("inspect", []), ("profile", []),
                                 ("bench", ["--kernel", "1", "--warmups", "0", "--samples", "1"])):
            threaded = source(command, *options, program, "thread")
            native_calls(threaded, 6 if command == "bench" else 5)
            assert threaded.stderr.splitlines().count("worker call") == 1, threaded.stderr
            assert all(r["kernel"] != "worker" for r in rows(threaded)), threaded.stdout
            assert len(rows(threaded)) == {"inspect": 4, "profile": 3, "bench": 1}[command]
        failed = rows(source("profile", program, "fail-only"))
        assert len(failed) == 1 and failed[0]["calls"] == "0" and failed[0]["failures"] == "1", failed
        assert all(failed[0][key] == "" for key in ("total_ms", "mean_ms", "min_ms", "max_ms")), failed
        for command in ("inspect", "profile", "emit", "bench"):
            assert not source(command, program, "fail", code=23).stdout
        for command in ("run", "inspect", "profile"):
            source(command, "--kernel", "1", program, code=2)
        for value in ("0", "-1", "1.5", "2147483648"):
            source("emit", "--kernel", value, program, code=2)
        for command in ("inspect", "profile"):
            source(command, "--warmups", "0", program, code=2)
            source(command, program, "--viz", env={"VIZ_PATH": ""}, code=2)
        saved = root / "must remain.c"
        saved.write_text("unchanged")
        source("emit", "--kernel", "99", "--output", saved, program, code=1)
        assert saved.read_text() == "unchanged"

        resident = fixture / "source_capture_resident.cpp"
        inspected = source("inspect", resident, "--viz")
        inventory = rows(inspected)
        planned = int(re.search(r"planned stages (\d+)", inspected.stderr)[1])
        assert len(inventory) == planned and planned > 0
        trace = json.loads(trace_path.read_text())
        assert {str(i) for kernel in trace["kernels"] for i in kernel.get("compiled_ids", [])} == {r["kernel_id"] for r in inventory}, trace
        trace_path.unlink()
        profiled = source("profile", resident)
        assert "resident training ok" in profiled.stderr, profiled.stderr
        profile = rows(profiled)
        for kind in ("program", "resident"):
            selected = [r for r in profile if r["kind"] == kind]
            assert len(selected) == 1 and selected[0]["calls"] == "3", profile
            first, last = inventory[0]["kernel_id"], inventory[-1]["kernel_id"]
            assert selected[0]["kernel_id"] == first, selected
            assert selected[0]["kernel"] == (f"stage {first}" if first == last else f"stages {first}-{last}"), selected
        stages = [r for r in profile if r["kind"] == "stage"]
        assert {r["kernel_id"] for r in stages} == {r["kernel_id"] for r in inventory}, profile
        assert all(r["calls"] == "3" and r["failures"] == "0" for r in stages), stages
        selected_stage = source("emit", "--kernel", inventory[-1]["kernel_id"], resident)
        assert selected_stage.stdout.count("// Captured kernel") == 1, selected_stage.stdout
        assert f"// Captured kernel {inventory[-1]['kernel_id']}: {inventory[-1]['kernel']}" in selected_stage.stdout
        refused = source("bench", "--kernel", "1", resident, code=1)
        assert not refused.stdout and "never ran" in refused.stderr and "does not support Program execution" in refused.stderr
        mixed = source("bench", "--kernel", "1", "--warmups", "0", "--samples", "1", resident, "mixed")
        assert "resident training ok" in mixed.stderr and "standalone output verified" in mixed.stderr, mixed.stderr
        assert [r["kernel_id"] for r in rows(mixed)] == ["1"]
        mixed_inventory = rows(source("inspect", resident, "mixed"))
        mixed_profile = rows(source("profile", resident, "mixed"))
        for kind in ("program", "resident"):
            regional = [r for r in mixed_profile if r["kind"] == kind]
            assert len(regional) == 1 and regional[0]["kernel_id"] == "2", mixed_profile
            assert regional[0]["kernel"] == f"stages 2-{mixed_inventory[-1]['kernel_id']}", mixed_profile
        assert [r["kernel_id"] for r in mixed_profile if r["kind"] == "kernel"] == ["1"], mixed_profile

        many = source("profile", fixture / "source_profile_many.cpp")
        assert "250007 executions verified" in many.stderr, many.stderr
        assert len(rows(many)) == 1 and rows(many)[0]["calls"] == "250007", many.stdout
        assert not trace_path.exists()

        readable = root / "readable.cpp"
        readable.write_text('''#include "intellect.hpp"
#include <iostream>
int main() {
  auto a = tensor({3}, {1, 2, 3});
  auto b = tensor({3}, {10, 20, 30});
  auto kernel = JitKernel::compile(sum(a * b));
  std::cout << kernel.run()[0] << '\\n';
}
''')
        for command, title in (("inspect", "Kernel inspection"),
                               ("profile", "Execution profile"),
                               ("bench", "Kernel benchmark")):
            options = ["--warmups", "0", "--samples", "1"] if command == "bench" else []
            table = source(command, "--format", "table", *options, readable)
            assert title in table.stdout and "CPU (C)" in table.stdout, table.stdout
            assert "kernel_id," not in table.stdout and "\n140\n" not in table.stdout, table.stdout
            assert table.stderr == "Program output\n--------------\n140\n\n", table.stderr
            explicit = source(command, "--format", "csv", *options, readable)
            automatic = source(command, "--format", "auto", *options, readable)
            assert explicit.stderr == automatic.stderr == "140\n"
            assert list(rows(explicit)[0]) == list(rows(automatic)[0])
            assert rows(explicit)[0]["kernel_id"] == rows(automatic)[0]["kernel_id"] == "1"
            assert not source(command, "--format", "table", *options, program, "fail", code=23).stdout
            run(command, "--format", "json", root / "missing.cpp", code=2)
        assert "scalar" in source("inspect", "--format", "table", readable).stdout
        failed_table = source("profile", "--format", "table", program, "fail-only").stdout
        assert "Failed" in failed_table and re.search(r"\b0\s+1\s+-\s+-", failed_table), failed_table
        nested = source("profile", "--format", "table", resident).stdout
        assert all(label in nested for label in ("Native stages", "Programs", "Resident steps")), nested
        assert "Do not sum" in nested, nested
        graph_table = run("inspect", "--format", "table", "matmul").stdout
        assert "[2,3]" in graph_table and "[3,2]" in graph_table and "[2,2]" in graph_table, graph_table
        for command, title in (("profile", "Execution profile"), ("bench", "Kernel benchmark")):
            assert title in run(command, "--format", "table", "--compiler", args.cc, "reduction").stdout
        factory = root / "scalar.cpp"
        factory.write_text('#include "intellect.hpp"\nTensorPtr intellect_kernel() { return tensor(2.0f); }\n')
        factory_table = source("inspect", "--format", "table", factory).stdout
        assert "scalar" in factory_table and "none" in factory_table, factory_table
        assert "Program output" not in source("inspect", "--format", "table", factory).stderr
        for command in ("run", "emit", "doctor", "list"):
            run(command, "--format", "table", code=2)

        graph = rows(run("inspect", "matmul"))
        assert len(graph) == 1 and graph[0]["kernel_id"] == "1" and graph[0]["output"] == "[2,2]", graph
        cuda_graph = rows(run("inspect", "--device", "cuda", "matmul"))
        assert cuda_graph[0]["backend"] == "cuda", cuda_graph
        assert "void kernel(" in run("emit", "--kernel", "1", "neuron").stdout
        run("emit", "--kernel", "2", "neuron", code=1)
        graph_profile = rows(run("profile", "--compiler", args.cc, "neuron"))
        assert len(graph_profile) == 1 and graph_profile[0]["calls"] == "1", graph_profile
        for command in ("inspect", "profile"):
            run(command, "basic", code=2)
            run(command, "--output", "", "neuron", code=2)
        run("inspect", "--compiler", "", "neuron", code=2)
        factory = root / "factory.cpp"
        factory.write_text('#include "intellect.hpp"\nTensorPtr intellect_kernel() { return tensor({2}, {3,4}) + tensor(1.f); }\n')
        assert rows(source("inspect", factory))[0]["output"] == "[2]"
        assert rows(source("profile", "--compiler", args.cc, factory, "--viz"))[0]["calls"] == "1"
        trace = json.loads(trace_path.read_text())
        assert len(trace["kernels"]) == 1, trace
        assert len([e for e in trace["events"] if e["cat"] == "run" and e["kernel"] == trace["kernels"][0]["id"]]) == 1, trace
    print("CLI tools checks passed")


if __name__ == "__main__":
    main()
