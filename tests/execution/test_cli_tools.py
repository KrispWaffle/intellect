"""Check compiled-instance selection, passive profiles, and setup diagnostics."""
import argparse
import csv
import io
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import urllib.request

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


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

        def site(path, text):
            """The file:line a report shows for the line of path containing text."""
            lines = [n for n, line in enumerate(path.read_text().splitlines(), 1) if text in line]
            assert len(lines) == 1, (path, text, lines)
            shown = path.resolve()
            if shown.is_relative_to(root.resolve()):
                shown = shown.relative_to(root.resolve())
            return f"{shown.as_posix()}:{lines[0]}"

        viz_temp = root / "viz temp"
        viz_temp.mkdir()
        temporary = {"TMPDIR": str(viz_temp), "TMP": str(viz_temp), "TEMP": str(viz_temp)}

        def served(*tail):
            """Runs a --viz command until its viewer is up; returns its page and output."""
            process = subprocess.Popen(
                [args.cli, "--config", args.config, "--cache-dir", cache, *map(str, tail), "--viz"],
                cwd=root, env={**environment, **temporary, "VIZ_PATH": "", "VIZ_PORT": "0", "VIZ_BROWSER": "0"},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                announced = []
                def watch():
                    for line in process.stderr:
                        announced.append(line)
                        if "viz: serving" in line:
                            return
                reader = threading.Thread(target=watch, daemon=True)
                reader.start()
                reader.join(180)
                url = re.search(r"http://127\.0\.0\.1:\d+/", "".join(announced))
                assert url, (process.poll(), announced)
                page = urllib.request.urlopen(url[0], timeout=10).read().decode("utf-8")
                trace = json.loads(urllib.request.urlopen(url[0] + "trace.json", timeout=10).read())
                assert process.poll() is None, "the viewer serves until stopped"
            finally:
                process.kill()
                stdout, _ = process.communicate()
            return page, trace, stdout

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
        run("run", "--viz", "--compiler", args.cc, "reduction")
        assert json.loads(trace_path.read_text())["kernels"][0]["compiled_sources"] == [""], "a built-in kernel has no source"
        trace_path.unlink()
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
        sites = {"1": site(program, "auto first = "), "2": site(program, "auto unused = "),
                 "3": site(program, "auto second = "), "4": site(program, "auto duplicate = ")}
        assert {r["kernel_id"]: r["source"] for r in inventory} == sites, inventory
        assert Path(sites["1"].rpartition(":")[0]).is_absolute(), sites
        trace = json.loads(trace_path.read_text())
        compiled = {str(i): kernel["name"] for kernel in trace["kernels"] for i in kernel.get("compiled_ids", [])}
        assert compiled == {r["kernel_id"]: r["kernel"] for r in inventory}, trace
        assert {str(i): where for kernel in trace["kernels"]
                for i, where in zip(kernel["compiled_ids"], kernel["compiled_sources"])} == sites, trace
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
            assert f" ({sites[kernel_id]})\n" in emitted.stdout, emitted.stdout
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
        assert all(r["source"] == sites[r["kernel_id"]] for r in rows(sampled)), sampled.stdout
        profiled = source("profile", program)
        native_calls(profiled, 5)
        profile = {r["kernel_id"]: r for r in rows(profiled) if r["kind"] == "kernel"}
        assert set(profile) == {"1", "3", "4"}, profile
        assert all(r["source"] == sites[k] for k, r in profile.items()), profile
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
        traced = rows(source("profile", program, "--viz"))
        trace = json.loads(trace_path.read_text())
        trace_path.unlink()
        assert trace["run"].get("ended") == "finished", trace["run"]
        assert [(r["kind"], r["id"], r["calls"], r["failures"], r["source"]) for r in trace["profile"]] == [
            (r["kind"], int(r["kernel_id"]), int(r["calls"]), int(r["failures"]), r["source"]) for r in traced], trace["profile"]
        for measured, reported in zip(trace["profile"], traced):
            if measured["calls"]:
                assert abs(measured["total"] / 1000 - float(reported["total_ms"])) < 1e-5, (measured, reported)
        page, trace, stdout = served("profile", program)
        assert '"profile":[{' in page, page[-2000:]
        assert [str(r["id"]) for r in trace["profile"]] == [r["kernel_id"] for r in csv.DictReader(io.StringIO(stdout))], stdout
        assert not list(viz_temp.glob("intellect-viz-*")), "the viewer serves after removing its trace directory"
        broken = root / "broken.cpp"
        broken.write_text("int main() { return undefined_symbol; }\n")
        source("profile", broken, "--viz", code=1, env={**temporary, "VIZ_PATH": ""})
        assert not list(viz_temp.glob("intellect-viz-*")), "a failed --viz command removes its trace directory"
        page, trace, stdout = served("inspect", program)
        assert "profile" not in trace and len(list(csv.DictReader(io.StringIO(stdout)))) == 4, stdout
        assert {s for kernel in trace["kernels"] for s in kernel["compiled_sources"]} == set(sites.values()), trace
        saved = root / "must remain.c"
        saved.write_text("unchanged")
        source("emit", "--kernel", "99", "--output", saved, program, code=1)
        assert saved.read_text() == "unchanged"

        resident = fixture / "source_capture_resident.cpp"
        inspected = source("inspect", resident, "--viz")
        inventory = rows(inspected)
        planned = int(re.search(r"planned stages (\d+)", inspected.stderr)[1])
        assert len(inventory) == planned and planned > 0
        training = site(resident, "nn::compile_resident(")
        assert {r["source"] for r in inventory} == {training}, inventory
        trace = json.loads(trace_path.read_text())
        assert {str(i) for kernel in trace["kernels"] for i in kernel.get("compiled_ids", [])} == {r["kernel_id"] for r in inventory}, trace
        trace_path.unlink()
        source("profile", resident, "--viz", env={"VIZ_CHECK": "1"})
        trace = json.loads(trace_path.read_text())
        trace_path.unlink()
        assert trace.get("values"), "VIZ_CHECK=1 checks the stage outputs of a profiled program"
        profiled = source("profile", resident)
        assert "resident training ok" in profiled.stderr, profiled.stderr
        profile = rows(profiled)
        for kind in ("program", "function", "resident"):
            selected = [r for r in profile if r["kind"] == kind]
            assert len(selected) == 1 and selected[0]["calls"] == "3", profile
            first, last = inventory[0]["kernel_id"], inventory[-1]["kernel_id"]
            assert selected[0]["kernel_id"] == first, selected
            assert selected[0]["kernel"] == (f"stage {first}" if first == last else f"stages {first}-{last}"), selected
        stages = [r for r in profile if r["kind"] == "stage"]
        assert {r["kernel_id"]: r["kernel"] for r in stages} == {r["kernel_id"]: r["kernel"] for r in inventory}, profile
        losses = [r["kernel"] for r in inventory if r["output"] == "[]"]
        assert len(losses) == 1 and re.fullmatch(r"kernel_stage_\d+_reduce_sum_scalar", losses[0]), inventory
        assert all(r["calls"] == "3" and r["failures"] == "0" for r in stages), stages
        assert {r["source"] for r in profile} == {training}, profile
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
        for kind in ("program", "function", "resident"):
            regional = [r for r in mixed_profile if r["kind"] == kind]
            assert len(regional) == 1 and regional[0]["kernel_id"] == "2", mixed_profile
            assert regional[0]["kernel"] == f"stages 2-{mixed_inventory[-1]['kernel_id']}", mixed_profile
        assert [r["kernel_id"] for r in mixed_profile if r["kind"] == "kernel"] == ["1"], mixed_profile
        assert [r["source"] for r in mixed_inventory[:2]] == [site(resident, "JitKernel::compile("), training]

        step = source("profile", fixture / "source_capture_step.cpp")
        assert "host training ok" in step.stderr, step.stderr
        for kind in ("program", "function", "step"):
            selected = [r for r in rows(step) if r["kind"] == kind]
            assert len(selected) == 1 and selected[0]["calls"] == "3", rows(step)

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
        assert rows(source("inspect", readable))[0]["source"] == "readable.cpp:6"
        assert "readable.cpp:6" in source("inspect", "--format", "table", readable).stdout
        located = root / "sites.cpp"
        located.write_text('''#include "intellect.hpp"
#include <iostream>
int main() {
  auto w = tensor({2}, {1, 2});
  auto x = tensor({2}, {3, 4});
  auto direct = Kernel::compile(sum(w * x));
  nn::SGD optimizer({w}, 0.1f);
  auto step = optimizer.compile(sum(w * w * x));
  auto twice = jit([](const TensorList &in) { return TensorList{in[0] * tensor(2.f)}; });
  auto doubled = twice({x});
  float total = 0;
  for (int i = 0; i < 2000; ++i) total += direct.run()[0];
  std::cout << total << ' ' << step() << ' ' << doubled[0]->values()[0] << '\\n';
}
''')
        located_rows = [r["source"] for r in rows(source("inspect", located))]
        assert len(located_rows) > 3 and located_rows[0] == "sites.cpp:6", located_rows
        assert set(located_rows[1:-1]) == {"sites.cpp:8"} and located_rows[-1] == "sites.cpp:10", located_rows
        ranked = source("profile", "--format", "table", located).stdout
        kernels = ranked.split("\nKernels\n", 1)[1].splitlines()
        assert "Slowest first" in ranked and "sites.cpp:6" in kernels[2], ranked
        failed_table = source("profile", "--format", "table", program, "fail-only").stdout
        assert "Failed" in failed_table and re.search(r"\b0\s+1\s+-\s+-", failed_table), failed_table
        nested = source("profile", "--format", "table", resident).stdout
        assert all(f"\n{label}\n" in nested for label in ("Stages", "Programs", "Resident steps")), nested
        assert "Do not sum" in nested, nested
        graph_table = run("inspect", "--format", "table", "matmul").stdout
        assert "[2,3]" in graph_table and "[3,2]" in graph_table and "[2,2]" in graph_table, graph_table
        for command, title in (("profile", "Execution profile"), ("bench", "Kernel benchmark")):
            assert title in run(command, "--format", "table", "--compiler", args.cc, "reduction").stdout
        factory = root / "scalar.cpp"
        factory.write_text('#include "intellect.hpp"\n#include "cli/kernel_entry.hpp"\nTensorPtr intellect_kernel() { return tensor(2.0f); }\n')
        factory_table = source("inspect", "--format", "table", factory).stdout
        assert "scalar" in factory_table and "none" in factory_table, factory_table
        assert "Program output" not in source("inspect", "--format", "table", factory).stderr
        for command in ("run", "emit", "doctor", "list"):
            run(command, "--format", "table", code=2)

        graph = rows(run("inspect", "matmul"))
        assert len(graph) == 1 and graph[0]["kernel_id"] == "1" and graph[0]["output"] == "[2,2]", graph
        assert graph[0]["source"] == "" and "Source" not in graph_table, graph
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
        factory.write_text('#include "intellect.hpp"\n#include "cli/kernel_entry.hpp"\nTensorPtr intellect_kernel() { return tensor({2}, {3,4}) + tensor(1.f); }\n')
        assert rows(source("inspect", factory))[0]["output"] == "[2]"
        assert rows(source("profile", "--compiler", args.cc, factory, "--viz"))[0]["calls"] == "1"
        trace = json.loads(trace_path.read_text())
        assert len(trace["kernels"]) == 1, trace
        assert len([e for e in trace["events"] if e["cat"] == "run" and e["kernel"] == trace["kernels"][0]["id"]]) == 1, trace
        assert [(r["kind"], r["id"], r["calls"]) for r in trace["profile"]] == [("kernel", 1, 1)], trace

        locale_prefix = '''#include "intellect.hpp"
#include "cli/kernel_entry.hpp"
#include <locale>
struct comma : std::numpunct<char> {
  char do_decimal_point() const override { return ','; }
  char do_thousands_sep() const override { return '_'; }
  std::string do_grouping() const override { return "\\3"; }
};
TensorPtr expression() {
  std::locale::global(std::locale(std::locale::classic(), new comma));
  return tensor({1001}, std::vector<float>(1001, 1.f)) + tensor(2.f);
}
'''
        for name, entry in (("locale_program", 'int main() { auto k = Kernel::compile(expression()); return k.run()[0] == 3.f ? 0 : 1; }'),
                            ("locale_graph", 'TensorPtr intellect_kernel() { return expression(); }')):
            localized = root / (name + ".cpp")
            localized.write_text(locale_prefix + entry)
            inspection = rows(source("inspect", localized))
            assert len(inspection) == 1 and inspection[0]["output"] == "[1001]", inspection
            for command, options, fields in (("profile", [], ("total_ms", "mean_ms", "min_ms", "max_ms")),
                                              ("bench", ["--warmups", "0", "--samples", "1"], ("median_ms", "min_ms", "max_ms"))):
                report = rows(source(command, *options, localized))
                assert len(report) == 1 and None not in report[0], report
                assert all(float(report[0][field]) >= 0 for field in fields), report
            assert "Total (ms)" in source("profile", "--format", "table", localized).stdout

        signed_zero = root / "signed_zero.cpp"
        signed_zero.write_text('''#include "intellect.hpp"
#include <stdexcept>
int main() {
  auto generated = generate(tensor({1}, {-0.0f}));
  generated.source.insert(generated.source.find('{') + 1,
      "\\nstatic int calls = 0; output[0] = calls++ ? 0.0f : -0.0f; return;\\n");
  auto kernel = JitKernel::compile(generated);
  try { kernel.run(); }
  catch (const std::runtime_error &) { return 0; }
}
''')
        for warmups in ("0", "1"):
            rejected = source("bench", "--warmups", warmups, "--samples", "1", signed_zero, code=1)
            assert not rejected.stdout and "benchmark output changed between calls" in rejected.stderr, rejected
        if os.name != "nt":
            # This compiler builds a kernel that writes nothing after its first call.
            lazy = root / "lazy compiler.py"
            lazy.write_text(f"#!{sys.executable}\n" + """import os, sys
for arg in sys.argv[1:]:
    if os.path.basename(arg) == "kernel.c":
        with open(arg) as f:
            text = f.read()
        body = text.index("{") + 1
        with open(arg, "w") as f:
            f.write(text[:body] + " static int calls; if (calls++) return;" + text[body:])
""" + f"os.execvp({args.cc!r}, [{args.cc!r}, *sys.argv[1:]])\n")
            lazy.chmod(0o755)
            for warmups in ("0", "1"):
                rejected = run("bench", "--compiler", lazy, "--warmups", warmups, "--samples", "1", "neuron", code=1)
                assert not rejected.stdout and "benchmark output changed between calls" in rejected.stderr, rejected
    print("CLI tools checks passed")


if __name__ == "__main__":
    main()
