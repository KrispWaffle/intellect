"""Run real C++ programs and kernels, including dependency cache invalidation."""
import argparse
import csv
import io
import json
import os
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
    with tempfile.TemporaryDirectory(prefix="source runner ", dir=args.scratch) as directory:
        root = Path(directory)
        cache = root / "cache with spaces"
        prefix = [args.cli, "--config", str(args.config), "--cache-dir", str(cache), "--verbose"]
        trace_path = root / "trace.json"
        environment = dict(os.environ, VIZ="0", VIZ_PATH=str(trace_path))

        def run(*argv, code=0, output=None, error=None, env=None):
            result = subprocess.run([*prefix, *map(str, argv)], cwd=root,
                                    env={**environment, **(env or {})},
                                    capture_output=True, text=True, timeout=180)
            assert result.returncode == code, (argv, result.returncode, result.stdout, result.stderr)
            if output is not None:
                assert output in result.stdout, (argv, result.stdout)
            if error is not None:
                assert error in result.stderr, (argv, result.stderr)
            return result

        header = root / "factor #$.hpp"
        header.write_text("constexpr float factor = 2;\n")
        kernel = root / "kernel with spaces.cpp"
        kernel.write_text('#include "intellect.hpp"\n#include "factor #$.hpp"\n'
                          '// int main() is deliberately only a comment.\n'
                          'TensorPtr intellect_kernel() { return tensor({3}, {1,2,3}) * tensor(factor); }\n')
        native = ["--compiler", args.cc]
        workers = [subprocess.Popen([*prefix, *native, str(kernel)], cwd=root, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                   for _ in range(2)]
        for worker in workers:
            stdout, stderr = worker.communicate(timeout=180)
            assert worker.returncode == 0, (worker.returncode, stdout, stderr)
            assert stdout.strip() == "2 4 6", stdout
        run(*native, kernel, output="2 4 6", error="cache hit")
        run(*native, kernel, "--VIZ=1", output="2 4 6")
        assert len(json.loads(trace_path.read_text())["kernels"]) == 1
        trace_path.unlink()
        timestamp = header.stat().st_mtime_ns
        header.write_text("constexpr float factor = 3;\n")
        os.utime(header, ns=(timestamp, timestamp))
        run(*native, kernel, output="3 6 9", error="cache miss")
        run("emit", kernel, output="void kernel(", error="cache hit")
        run("emit", "--emit", "cuda", kernel, output="__global__", error="cache hit")
        run("emit", "--device", "cuda", kernel, output="__global__", error="cache hit")
        run(kernel, "--device", "cuda", code=2, error="after the target")
        run("bench", *native, "--samples", "2", "--warmups", "0", kernel,
            output="2,3,", error="cache hit")
        header.unlink()
        run(*native, kernel, code=1, error="compiler failed")
        header.write_text("constexpr float factor = 3;\n")
        kernel.write_text(kernel.read_text() + "\ninvalid C++ here\n")
        run(*native, kernel, code=1, error="compiler failed")

        program = root / "main.cpp"
        program.write_text('#include <iostream>\nint main(int argc, char **argv) {\n'
                           'for (int i=1; i<argc; ++i) std::cout << "[" << argv[i] << "]\\n";\n'
                           'return 23; }\n')
        tail = ["two words", "", 'a"b', "back\\slash\\", "--help", "& echo bad"]
        result = run(program, *tail, code=23, error="cache miss")
        assert result.stdout.splitlines() == [f"[{value}]" for value in tail], result.stdout
        run("run", program, *tail, code=23, error="cache hit")
        result = run(program, "--VIZ=1", *tail, code=23, error="cache hit")
        assert result.stdout.splitlines() == [f"[{value}]" for value in tail], result.stdout
        run(program, "--VIZ=true", code=2, error="--VIZ must be")
        run(program, "--", "--VIZ=true", code=23, output="[--]\n[--VIZ=true]")
        for argv in ((program, "--", "--VIZ=1"), ("--", program, "--VIZ=1")):
            expected = ["[--]", "[--VIZ=1]"] if argv[0] == program else ["[--VIZ=1]"]
            assert run(*argv, code=23).stdout.splitlines() == expected
        assert not trace_path.exists()
        run("emit", program, code=23)
        program.write_text('int main() {}\n')
        run("emit", program, code=1, error="no kernels captured")
        run("bench", program, code=1, error="no kernels captured")

        program.write_text('#include "intellect.hpp"\n#include <iostream>\n'
                           'int main(int argc, char **argv) {\n'
                           'auto a = tensor({3}, {1,2,3});\n'
                           'auto b = tensor({3}, {10,20,30});\n'
                           'auto kernel = JitKernel::compile(a + b);\n'
                           'for (auto v : kernel.run()) std::cout << v << " ";\n'
                           'std::cout << "\\n";\n'
                           'if (argc > 1) {\n'
                           'auto next = Kernel::compile(a * b);\n'
                           'std::vector<float> result(3); next.run_into(result);\n'
                           'std::vector<float> replacement{4,5,6};\n'
                           'for (auto &binding : next.generated().bindings)\n'
                           'if (binding.input == a) next.bind_input(binding.argument_index, replacement);\n'
                           'next.run_into(result);\n'
                           'for (auto v : result) std::cout << v << " ";\n'
                           '}\n}\n')
        run(program, output="11 22 33")
        for argv in ((program, "--VIZ=1"), ("--VIZ=1", "run", program),
                     ("--VIZ=0", program, "--VIZ=1")):
            result = run(*argv, output="11 22 33", error="cache hit")
            trace = json.loads(trace_path.read_text())
            assert len(trace["kernels"]) == 1, trace
            assert trace["kernels"][0]["backend"] == "C"
            assert any(step["kind"] == "code" for step in trace["kernels"][0]["steps"])
            assert result.stderr.count("viz: wrote") == 1, result.stderr
            trace_path.unlink()
        run(program, "--VIZ=0", env={"VIZ": "1"}, output="11 22 33")
        assert not trace_path.exists()
        for command in ("emit", "bench"):
            run(command, program, "--VIZ=1", env={"VIZ_PATH": ""}, code=2, error="requires VIZ_PATH")
        emitted = run("emit", program, "--VIZ=1", output="void kernel(", error="11 22 33")
        assert len(json.loads(trace_path.read_text())["kernels"]) == 1
        trace_path.unlink()
        run("emit", program, "--VIZ=0", env={"VIZ": "1"}, output="void kernel(")
        assert not trace_path.exists()
        assert "11 22 33" not in emitted.stdout
        saved = root / "saved.c"
        assert not run("emit", "--output", saved, program).stdout
        assert saved.read_text() == emitted.stdout
        rows = list(csv.DictReader(io.StringIO(run("bench", "--samples", "2", "--warmups", "0",
                                                 program, "--VIZ=1", error="11 22 33").stdout)))
        assert len(rows) == 1 and rows[0]["samples"] == "2" and rows[0]["output_elements"] == "3", rows
        assert len(json.loads(trace_path.read_text())["kernels"]) == 1
        trace_path.unlink()
        rows = list(csv.DictReader(io.StringIO(run("bench", "--samples", "2", "--warmups", "1",
                                                 program, "multi", error="40 100 180").stdout)))
        assert [r["call"] for r in rows] == ["1", "2", "3"], rows
        assert run("emit", program, "multi").stdout.count("// Captured kernel") == 2
        run("bench", "--device", "cuda", program, code=2, error="choose the device and backend")
        run("bench", "--device", "cpu", program, code=2, error="choose the device and backend")
        run("emit", "--emit", "llvm", program, code=2, error="choose the device and backend")
        run("bench", "--samples", "0", program, code=2, error="out of range")
        original = program.read_text()
        program.write_text(original.replace('std::cout << "\\n";',
                           'try { std::vector<float> bad(1); kernel.run_into(bad); } catch (...) {}'))
        run("bench", "--samples", "1", program, output="1,kernel,c,1,3,")
        program.write_text(original.replace('std::cout << "\\n";', 'std::exit(0);'))
        run("bench", "--samples", "1", program, output="1,kernel,c,1,3,")
        program.write_text(original)
        program.write_text(program.read_text().replace('std::cout << "\\n";', 'return 17;'))
        assert not run("emit", program, code=17).stdout
        assert not run("bench", program, code=17).stdout
        program.write_text('struct Op {}; int main() { Op op; }\n')
        run(program)
        program.write_text('#include "jit_internal.hpp"\nint main() {\n'
                           'jit_detail::ProgramModule module({}, {}); }\n')
        run("emit", program, code=1, error="does not support Program execution")
        run("bench", program, code=1, error="does not support Program execution")
        program.write_text(program.read_text().replace('; }', '; return 23; }'))
        run("bench", program, code=23, error="does not support Program execution")
        bad_config = root / "bad.toml"
        text = args.config.read_text()
        lines = [line if not line.startswith("compiler_version =") else 'compiler_version = "not-installed"'
                 for line in text.splitlines()]
        bad_config.write_text("\n".join(lines))
        run("--config", bad_config, program, code=1, error="compiler identity changed")
        program.write_text('int intellect_kernel() { return 0; }\n')
        run(program, code=1, error="compiler failed")
    print("source runner checks passed")


if __name__ == "__main__":
    main()
