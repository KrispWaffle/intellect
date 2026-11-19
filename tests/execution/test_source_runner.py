"""Run real C++ programs and kernels, including dependency cache invalidation."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cc", required=True)
    parser.add_argument("--shim", required=True, type=Path)
    parser.add_argument("--hog", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="source runner ", dir=args.scratch) as directory:
        root = Path(directory)
        cache = root / "cache with spaces"
        prefix = [args.cli, "--config", str(args.config), "--cache-dir", str(cache), "--verbose"]
        trace_path = root / "trace.json"
        environment = dict(os.environ, VIZ="0", VIZ_PATH=str(trace_path))
        if os.name == "nt":
            environment = {key: value for key, value in environment.items()
                           if key.upper() not in ("INCLUDE", "LIB", "LIBPATH")
                           and not key.upper().startswith("VSCMD_")}

        def run(*argv, code=0, output=None, error=None, env=None, preexec_fn=None):
            result = subprocess.run([*prefix, *map(str, argv)], cwd=root,
                                    env={**environment, **(env or {})}, preexec_fn=preexec_fn,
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
        kernel.write_text('#include "intellect.hpp"\n#include "cli/kernel_entry.hpp"\n#include "factor #$.hpp"\n'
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
        run(*native, kernel, "--viz", output="2 4 6")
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
        result = run(program, "--viz", *tail, code=23, error="cache hit")
        assert result.stdout.splitlines() == [f"[{value}]" for value in tail], result.stdout
        if os.name != "nt":
            # An ignored SIGCHLD survives exec; the CLI must still read the
            # exit codes of the compiler and the program.
            ignored = root / "ignores sigchld.cpp"
            ignored.write_text("int main() { return 23; }\n")
            run(ignored, code=23, error="cache miss",
                preexec_fn=lambda: signal.signal(signal.SIGCHLD, signal.SIG_IGN))
        run(program, "--viz=true", code=2, error="take no value")
        run(program, "--", "--viz=true", code=23, output="[--]\n[--viz=true]")
        for argv in ((program, "--", "--viz"), ("--", program, "--viz")):
            expected = ["[--]", "[--viz]"] if argv[0] == program else ["[--viz]"]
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
        for argv in ((program, "--viz"), ("--viz", "run", program),
                     ("--no-viz", program, "--viz")):
            result = run(*argv, output="11 22 33", error="cache hit")
            trace = json.loads(trace_path.read_text())
            assert len(trace["kernels"]) == 1, trace
            assert trace["kernels"][0]["backend"] == "C"
            assert any(step["kind"] == "code" for step in trace["kernels"][0]["steps"])
            assert result.stderr.count("viz: wrote") == 1, result.stderr
            trace_path.unlink()
        if os.name != "nt":
            words = ["it's", "a b", "$HOME", ";"]
            run(program, "--viz", *words, output="11 22 33")
            command = json.loads(trace_path.read_text())["run"]["command"]
            assert shlex.split(command) == ["intellect", *prefix[1:], str(program), "--viz", *words], command
            trace_path.unlink()
        run(program, "--no-viz", env={"VIZ": "1"}, output="11 22 33")
        assert not trace_path.exists()
        emitted = run("emit", program, "--viz", output="void kernel(", error="11 22 33")
        assert len(json.loads(trace_path.read_text())["kernels"]) == 1
        trace_path.unlink()
        run("emit", program, "--no-viz", env={"VIZ": "1"}, output="void kernel(")
        assert not trace_path.exists()
        assert "11 22 33" not in emitted.stdout
        saved = root / "saved.c"
        assert not run("emit", "--output", saved, program).stdout
        assert saved.read_text() == emitted.stdout
        rows = list(csv.DictReader(io.StringIO(run("bench", "--samples", "2", "--warmups", "0",
                                                 program, "--viz", error="11 22 33").stdout)))
        assert len(rows) == 1 and rows[0]["samples"] == "2" and rows[0]["output_elements"] == "3", rows
        assert len(json.loads(trace_path.read_text())["kernels"]) == 1
        trace_path.unlink()
        rows = list(csv.DictReader(io.StringIO(run("bench", "--samples", "2", "--warmups", "1",
                                                 program, "multi", error="40 100 180").stdout)))
        assert [r["kernel_id"] for r in rows] == ["1", "2"], rows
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
        program.write_text('#include "runtime/jit_internal.hpp"\nint main() {\n'
                           'jit_detail::ProgramModule module({}, {}); }\n')
        run("emit", program, code=1, error="no kernels captured")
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
        assert "intellect_kernel" in run(program, code=1, error="compiler failed").stderr
        program.write_text('#include "intellect.hpp"\n#include "cli/kernel_entry.hpp"\n'
                           'std::vector<float> intellect_kernel() { return {}; }\n')
        assert "intellect_kernel" in run(program, code=1, error="compiler failed").stderr
        program.write_text('#include <cstdio>\n#define max(a, b) ((a) > (b) ? (a) : (b))\n'
                           'int main() { std::printf("%d\\n", max(2, 5)); }\n')
        run(program, output="5")
        program.write_text('#include "intellect.hpp"\n#include <iostream>\n'
                           'static JitKernel early = JitKernel::compile(tensor({3}, {1,2,3}) * tensor(2.0f));\n'
                           'int main() { for (auto v : early.run()) std::cout << v << " "; }\n')
        run(program, output="2 4 6")
        assert run("emit", program).stdout.count("// Captured kernel") == 1
        program.write_text('#define _GLIBCXX_DEBUG\n#define _USE_MATH_DEFINES\n'
                           '#include <cmath>\n#include <cstdio>\n#include <vector>\n'
                           'int main() { std::vector<double> v{M_PI}; std::printf("%.2f\\n", v.at(0)); }\n')
        run(program, output="3.14")

        fixture = Path(__file__).resolve().parent
        lifecycle = fixture / "source_capture_lifecycle.cpp"
        ordinary = run(lifecycle, output="capture lifecycle ok", error="cache miss")
        assert ordinary.stderr.splitlines().count("native-call") == 7, ordinary.stderr
        assert run(lifecycle, error="cache hit").stdout == ordinary.stdout
        sampled = run("bench", "--warmups", "1", "--samples", "2", lifecycle,
                      error="capture lifecycle ok")
        rows = list(csv.DictReader(io.StringIO(sampled.stdout)))
        assert [r["kernel_id"] for r in rows] == ["1", "2", "3"], rows
        assert all(r["samples"] == "2" and r["output_elements"] == "1" for r in rows), rows
        assert sampled.stderr.splitlines().count("native-call") == 16, sampled.stderr
        assert run("emit", lifecycle).stdout.count("// Captured kernel") == 4

        no_write = fixture / "source_capture_no_write.cpp"
        for tail in ((), ("nan",)):
            run(no_write, *tail, output="first write verified")
            for warmups in ("0", "1"):
                assert not run("bench", "--warmups", warmups, "--samples", "1", no_write, *tail,
                               code=1, error="benchmark output changed between calls").stdout
        run("bench", "--warmups", "1", "--samples", "2", no_write, "nan", "write",
            output="1,kernel,c,2,1,", error="first write verified")

        resident = fixture / "source_capture_resident.cpp"
        run(resident, output="resident training ok")
        emitted = run("emit", resident, error="resident training ok")
        planned = int(re.search(r"planned stages (\d+)", emitted.stderr)[1])
        captured = re.findall(r"// Captured kernel \d+: (\w+)", emitted.stdout)
        assert planned > 0 and len(captured) == planned and all(
            re.fullmatch(rf"kernel_stage_{i}_[a-z_]+_(scalar|\d+(x\d+)*)", name)
            for i, name in enumerate(captured)), emitted.stdout
        assert not run("bench", resident, code=1, error="does not support Program execution").stdout

        manifest = {key.strip(): json.loads(value) for key, value in
                    (line.split("=", 1) for line in args.config.read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))}

        def shim(name, executable):
            path = root / (name + args.shim.suffix)
            shutil.copy(args.shim, path)
            Path(f"{path}.target").write_text(executable)
            return path

        def utf8_run(*argv, code=0, config=args.config, env=None):
            result = subprocess.run([args.cli, "--config", str(config), "--cache-dir", str(cache), "--verbose",
                                     *map(str, argv)], cwd=root, env={**environment, **(env or {})},
                                    capture_output=True, timeout=180)
            stdout, stderr = result.stdout.decode("utf-8"), result.stderr.decode("utf-8", "replace")
            assert result.returncode == code, (argv, result.returncode, stdout, stderr)
            return stdout, stderr

        unicode_dir = root / "ünïcødé ☃ 日本"
        unicode_dir.mkdir()
        echo = unicode_dir / "écho.cpp"
        echo.write_text('''#include <cstdio>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif
int main(int argc, char **argv) {
#ifdef _WIN32
  // argv uses the ANSI code page; read the arguments as the CLI passed them.
  int count = 0;
  wchar_t **wide = CommandLineToArgvW(GetCommandLineW(), &count);
  for (int i = 1; i < count; ++i) {
    char text[1024];
    WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, text, sizeof text, nullptr, nullptr);
    std::printf("[%s]\\n", text);
  }
#else
  for (int i = 1; i < argc; ++i) std::printf("[%s]\\n", argv[i]);
#endif
}
''', encoding="utf-8")
        words = ["naïve", "日本語", "emoji 😀", 'quote"d', ""]
        stdout, _ = utf8_run(echo, *words)
        assert stdout.splitlines() == [f"[{word}]" for word in words], stdout
        assert utf8_run(echo, *words)[0] == stdout
        listed = subprocess.run([args.cli, "list", "--format", "csv", "--cache-dir", str(cache), "cache"],
                                cwd=root, env=environment, capture_output=True, timeout=180)
        assert str(echo) in listed.stdout.decode("utf-8"), listed

        # Beyond Windows' 260-character limit, a file runs where the system
        # enables long paths and otherwise fails with an explanation.
        deep = str(root)
        while len(deep) < 300:
            deep = os.path.join(deep, "a-fairly-long-directory-name")
            os.mkdir(("\\\\?\\" if os.name == "nt" else "") + deep)
        long_source = os.path.join(deep, "main.cpp")
        with open(("\\\\?\\" if os.name == "nt" else "") + long_source, "w") as stream:
            stream.write('#include <cstdio>\nint main() { std::puts("long path ok"); }\n')
        result = subprocess.run([*prefix, long_source], cwd=root, env=environment, capture_output=True,
                                text=True, timeout=180)
        assert ((result.returncode == 0 and "long path ok" in result.stdout) or
                (os.name == "nt" and result.returncode == 1 and "260 characters" in result.stderr)), result
        # Plain Windows paths cannot remove what they cannot reach.
        shutil.rmtree(("\\\\?\\" if os.name == "nt" else "") + str(root / "a-fairly-long-directory-name"))

        def config_with(name, cxx):
            config = root / name
            config.write_text("\n".join(f"{key} = {json.dumps(str(cxx) if key == 'cxx' else value)}"
                                         for key, value in manifest.items()))
            return config

        def gcc_lto_programs_keep_main():
            lto = root / "lto.toml"
            lto.write_text("\n".join(f"{key} = {json.dumps(value + ['-flto'] if key == 'flags' else value)}"
                                      for key, value in manifest.items()))
            argued = root / "argued.cpp"
            argued.write_text('#include <cstdio>\nint main(int argc, char **argv) { std::puts(argv[argc - 1]); }\n')
            run("--config", lto, argued, "an argument", output="an argument")

        def a_bare_compiler_name_adds_no_empty_path_entry():
            printer = root / "print_path.cpp"
            printer.write_text('#include <cstdio>\n#include <cstdlib>\n'
                               'int main() { std::printf("%s\\n", std::getenv("PATH")); }\n')
            path = run("--config", config_with("bare.toml", bare_cxx), printer).stdout.strip()
            assert not path.startswith(os.pathsep), f"an empty PATH entry is the current directory: {path}"

        def retargeting_a_header_symlink_rebuilds():
            for value in (1, 2):
                (root / f"target{value}.hpp").write_text(f"constexpr int target = {value};\n")
            link = root / "linked.hpp"
            link.symlink_to("target1.hpp")
            linked = root / "linked.cpp"
            linked.write_text('#include "linked.hpp"\nint main() { return target; }\n')
            run(linked, code=1, error="cache miss")
            link.unlink()
            link.symlink_to("target2.hpp")
            run(linked, code=2, error="cache miss")

        def concurrent_first_builds_each_run_their_own_program():
            racing_cache = root / "racing cache"
            racing = [args.cli, "--config", str(args.config), "--cache-dir", str(racing_cache)]
            seed = root / "seed.cpp"
            seed.write_text("int main() { return 0; }\n")
            subprocess.run([*racing, str(seed)], cwd=root, env=environment, check=True, timeout=180)
            record = json.loads(next(racing_cache.glob("*.json")).read_text(encoding="utf-8"))
            indexes_that_lengthen_each_eviction_scan = 2000
            for i in range(indexes_that_lengthen_each_eviction_scan):
                record.update(entry=f"{i:064x}", source=str(root / f"absent {i}.cpp"))
                (racing_cache / f"{i + 1:064x}.json").write_text(json.dumps(record), encoding="utf-8")
            for value in range(15):
                contested = root / f"contested {value}.cpp"
                contested.write_text(f"int main() {{ return {value}; }}\n")
                workers = [subprocess.Popen([*racing, str(contested)], cwd=root, env=environment,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                           for _ in range(4)]
                for worker in workers:
                    stdout, stderr = worker.communicate(timeout=180)
                    assert worker.returncode == value, (value, worker.returncode, stdout, stderr)
            shutil.rmtree(racing_cache)

        if manifest["compiler_id"] == "GNU":
            gcc_lto_programs_keep_main()
        bare_cxx = Path(manifest["cxx"]).name
        if shutil.which(bare_cxx):
            a_bare_compiler_name_adds_no_empty_path_entry()
        if os.name != "nt":
            retargeting_a_header_symlink_rebuilds()
        concurrent_first_builds_each_run_their_own_program()

        def compilers_get_only_standard_streams_and_programs_keep_ours():
            read_end, write_end = os.pipe()
            probe = root / "descriptor probe.sh"
            probe.write_text(f"#!/bin/sh\nif [ -e /dev/fd/{write_end} ]; then echo inherited descriptor >&2; "
                             f'exit 1; fi\nexec {shlex.quote(manifest["cxx"])} "$@"\n')
            probe.chmod(0o755)
            holder = root / "holds_descriptor.cpp"
            holder.write_text(f"#include <fcntl.h>\nint main() {{ return fcntl({write_end}, F_GETFD) == -1 ? 7 : 0; }}\n")
            result = subprocess.run([*prefix, "--config", str(config_with("probe.toml", probe)), str(holder)],
                                    cwd=root, env=environment, capture_output=True, text=True, timeout=180,
                                    pass_fds=(write_end,))
            os.close(read_end)
            os.close(write_end)
            assert result.returncode == 0 and "cache miss" in result.stderr, result

        if os.name != "nt":
            compilers_get_only_standard_streams_and_programs_keep_ours()
        if os.name == "nt":
            # cmd.exe would parse a batch file's command line again, so an
            # argument holding & or % would change meaning.
            batch = root / "batch compiler.cmd"
            batch.write_text(f'@call "{manifest["cxx"]}" %*\n')
            refused = root / "refused.cpp"
            refused.write_text("int main() { return 0; }\n")
            run("--config", config_with("batch.toml", batch), refused, code=1, error="is not an .exe file")

        gated = shim("gated", manifest["cxx"])
        gate, waiting = Path(f"{gated}.gate"), Path(f"{gated}.waiting")
        gated_config = config_with("gated.toml", gated)

        def start_gated(source):
            gate.write_text("closed")
            waiting.unlink(missing_ok=True)
            group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                     else {"start_new_session": True})
            worker = subprocess.Popen([args.cli, "--config", str(gated_config), "--cache-dir", str(cache),
                                       str(source)], cwd=root, env=environment, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, **group)
            deadline = time.monotonic() + 120
            while not waiting.exists():
                assert worker.poll() is None and time.monotonic() < deadline, worker.communicate()
                time.sleep(0.05)
            return worker

        snapshot_header = root / "snapshot.hpp"
        snapshot_header.write_text("constexpr int value = 1;\n")
        snapshot = root / "snapshot.cpp"
        snapshot.write_text('#include "snapshot.hpp"\n#include <cstdio>\nint main() { std::printf("%d\\n", value); }\n')
        worker = start_gated(snapshot)
        stamp = snapshot_header.stat()
        snapshot_header.write_text("constexpr int value = 2;\n")
        os.utime(snapshot_header, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        gate.unlink()
        stdout, stderr = worker.communicate(timeout=180)
        assert worker.returncode == 1 and "changed during compilation" in stderr, (stdout, stderr)
        assert not list(cache.glob("compile-*")), "a rejected build leaves no scratch directory"
        assert utf8_run(snapshot, config=gated_config)[0].splitlines() == ["2"]

        interrupted_source = root / "interrupted.cpp"
        interrupted_source.write_text("int main() { return 0; }\n")
        worker = start_gated(interrupted_source)
        try:
            if os.name == "nt":
                worker.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(worker.pid, signal.SIGINT)
            stdout, stderr = worker.communicate(timeout=60)
            assert worker.returncode == 130 and "interrupted" in stderr, (worker.returncode, stdout, stderr)
            assert not list(cache.glob("compile-*")), "an interrupted build leaves no scratch directory"
        except OSError as error:  # no console to deliver Ctrl+Break to
            print(f"skipped Ctrl+Break delivery: {error}")
            worker.kill()
            worker.communicate()

        if os.name != "nt":
            # A signal between compiler steps, here while the CLI hashes a
            # header that is a FIFO, stops the build as one during a step does.
            fifo = root / "fifo.hpp"
            between = root / "between.cpp"
            for number in (signal.SIGINT, signal.SIGTERM):
                os.mkfifo(fifo)
                between.write_text(f'#include "fifo.hpp"\nint main() {{ return 0; }} // {number}\n')
                worker = subprocess.Popen([*prefix, str(between)], cwd=root, env=environment,
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                          start_new_session=True)

                def writer(alone):
                    """Opens the FIFO once it has a reader and, if alone, the CLI has no child."""
                    deadline = time.monotonic() + 120
                    while True:
                        assert worker.poll() is None and time.monotonic() < deadline, worker.communicate()
                        if not alone or subprocess.run(["pgrep", "-P", str(worker.pid)],
                                                       capture_output=True).returncode == 1:
                            try:
                                return os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                            except OSError:
                                pass
                        time.sleep(0.02)
                os.close(writer(alone=False))  # the compiler's scan reads an empty header
                held = writer(alone=True)
                worker.send_signal(number)
                os.close(held)
                stdout, stderr = worker.communicate(timeout=60)
                fifo.unlink()
                assert worker.returncode == 128 + number and "interrupted" in stderr, (number, worker.returncode, stdout, stderr)
                assert not list(cache.glob("compile-*")), "a build stopped between steps leaves no scratch directory"

            stalled = root / "stalled compiler.sh"
            stalled.write_text('#!/bin/sh\ntouch "$0.waiting"\nexec sleep 600\n')
            stalled.chmod(0o755)
            stalled_waiting = Path(f"{stalled}.waiting")
            worker = subprocess.Popen([args.cli, "doctor", "--config", str(config_with("stalled.toml", stalled)),
                                       "--cache-dir", str(cache)], cwd=root, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, start_new_session=True,
                                      env={**environment, "CUDA_VISIBLE_DEVICES": "-1",
                                           "INTELLECT_DAWN": str(root / "no-dawn")})
            deadline = time.monotonic() + 120
            while not stalled_waiting.exists():
                assert worker.poll() is None and time.monotonic() < deadline, worker.communicate()
                time.sleep(0.05)
            os.killpg(worker.pid, signal.SIGINT)
            stdout, stderr = worker.communicate(timeout=60)
            assert worker.returncode == 130 and "intellect: interrupted" in stderr, (worker.returncode, stdout, stderr)

        worker = start_gated(interrupted_source)
        if os.name == "nt":
            worker.kill()
        else:
            os.killpg(worker.pid, signal.SIGKILL)
        worker.communicate()
        gate.unlink()
        leftovers = list(cache.glob("compile-*"))
        assert leftovers, "the killed build's scratch directory remains"
        user_files = [cache / "compile-fail", cache / "index-old.html"]
        user_files[0].mkdir()
        user_files[1].write_text("<html></html>\n")
        old = time.time() - 2 * 3600
        for path in leftovers + user_files:
            os.utime(path, (old, old))
        run(interrupted_source, error="cache miss")
        assert not any(path.exists() for path in leftovers), list(cache.iterdir())
        assert all(path.exists() for path in user_files), "eviction removed a file the runner did not create"

        def indexes_for(source):
            return [path for path in cache.glob("*.json")
                    if json.loads(path.read_text(encoding="utf-8")).get("source") == str(source.resolve())]
        edited = root / "edited.cpp"
        for value in (1, 2, 1):
            edited.write_text(f"int main() {{ return {value}; }}\n")
            run(edited, code=value, error="cache miss")
            assert len(indexes_for(edited)) == 1, indexes_for(edited)

        def builds_of(source):
            return [path for path in cache.iterdir() if (path / "metadata.json").is_file() and
                    json.loads((path / "metadata.json").read_text(encoding="utf-8"))["source"] == str(source.resolve())]
        budget_header = root / "budget.hpp"
        budget = root / "budget.cpp"
        budget.write_text('#include "budget.hpp"\nint main() { return value; }\n')
        for value in (1, 2, 3):
            budget_header.write_text(f"constexpr int value = {value};\n")
            run(budget, code=value, error="cache miss")
            assert len(builds_of(budget)) == 1, builds_of(budget)

        # Make rules escape $ as $$; a header named with $$ must be tracked, not
        # a neighbour whose name has a single $.
        (root / "pair$.hpp").write_text("constexpr int pair = 9;\n")
        dollars = root / "pair$$.hpp"
        dollars.write_text("constexpr int pair = 2;\n")
        paired = root / "paired.cpp"
        paired.write_text('#include "pair$$.hpp"\nint main() { return pair; }\n')
        run(paired, code=2, error="cache miss")
        stamp = dollars.stat()
        dollars.write_text("constexpr int pair = 3;\n")
        os.utime(dollars, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        run(paired, code=3, error="cache miss")

        # GNU-style drivers, including clang++ targeting the MSVC ABI, take no
        # MSVC options.
        if manifest["compiler_frontend"] == "GNU":
            assert not [flag for flag in manifest["flags"] if flag.startswith("/")], manifest["flags"]

        if os.name != "nt":
            closed = root / "closed_stdin.cpp"
            closed.write_text("int main() { return 0; }\n")
            result = subprocess.run([*prefix, str(closed)], cwd=root, env=environment, capture_output=True,
                                    text=True, timeout=180, preexec_fn=lambda: os.close(0))
            assert result.returncode == 0 and "cache miss" in result.stderr, result

        # The hog holds 384 MiB only together with its child, and the shim runs
        # the hog, so a 256 MiB limit stops the step only when it counts the
        # compiler's grandchildren.
        hogging = shim("hogging", manifest["cxx"])
        Path(f"{hogging}.steps").write_text(str(args.hog))
        hog_config = config_with("hog.toml", hogging)
        hungry = root / "hungry.cpp"
        hungry.write_text("int main() { return 0; }\n")
        markers = {"TMPDIR": str(root), "TMP": str(root), "TEMP": str(root)}
        scratch_before = set(cache.glob("compile-*"))
        run("--config", hog_config, "--compile-memory-limit", "256M", hungry, code=1, env=markers,
            error="intellect: error: the compiler's scan step used more than its 256 MiB memory limit; "
                  "raise it with --compile-memory-limit SIZE")
        result = run("--config", hog_config, hungry, code=1, env=markers)
        assert "memory limit" not in result.stderr, result.stderr
        for size in ("256", "0M", "1.5G", "8g", "-1G"):
            run("--compile-memory-limit", size, hungry, code=2,
                error="--compile-memory-limit takes a size such as 512M or 8G")
        assert set(cache.glob("compile-*")) == scratch_before, "a stopped build leaves no scratch directory"

        compiler = shim("compiler", manifest["cxx"])
        manifest["cxx"] = str(compiler)
        vcvars = None
        if manifest["vcvarsall"]:
            # cmd.exe runs vcvarsall, so it stays a batch file.
            vcvars = root / "vcvars.cmd"
            vcvars.write_text(f'@call "{manifest["vcvarsall"]}" %*\n@exit /b %errorlevel%\n')
            manifest["vcvarsall"] = str(vcvars)
        extra_library = root / "library-input"
        extra_library.write_text("one")
        manifest["libraries"].append(str(extra_library))
        runtime_dir = root / "runtime dir"
        runtime_dir.mkdir()
        manifest["runtime_dirs"].append(str(runtime_dir))
        cached_config = root / "cached.toml"
        cached_config.write_text("\n".join(f"{key} = {json.dumps(value)}" for key, value in manifest.items()))
        cached = root / "cached.cpp"
        cached.write_text('#include <cstdlib>\n#include <iostream>\nint main() {\n'
                          'auto env = [](const char *name) { auto v = std::getenv(name); return v ? v : "-"; };\n'
                          'std::cout << env("PATH") << "\\n" << env("INTELLECT_CAPTURE_MODE") << "\\n"\n'
                          '<< env("SOURCE_RUNNER_INHERITED") << "\\n"; }\n')
        inherited = {"SOURCE_RUNNER_INHERITED": "yes", "INTELLECT_CAPTURE_MODE": "emit"}
        first = run("--config", cached_config, cached, env=inherited, error="cache miss")
        assert str(runtime_dir) in first.stdout and first.stdout.endswith("\n-\nyes\n"), first.stdout
        assert run("--config", cached_config, cached, env=inherited, error="cache hit").stdout == first.stdout
        extra_library.write_text("two")
        run("--config", cached_config, cached, env=inherited, error="cache miss")
        cached_config.write_text(cached_config.read_text() + "\n# changed\n")
        run("--config", cached_config, cached, env=inherited, error="cache miss")
        compiler.unlink()
        if vcvars:
            vcvars.unlink()
        assert run("--config", cached_config, cached, env=inherited, error="cache hit").stdout == first.stdout
        cached.write_text(cached.read_text() + "\n// changed\n")
        run("--config", cached_config, cached, env=inherited, code=1, error="cache miss")

        tiny = {"INTELLECT_CACHE_MAX_MB": "1"}
        first, second = root / "first.cpp", root / "second.cpp"
        for path, fill in ((first, 1), (second, 2)):
            path.write_text(f"static volatile char data[2 << 20] = {{{fill}}};\n"
                            "int main() { return data[0] == 0; }\n")
        run(first, env=tiny, error="cache miss")
        run(second, env=tiny, error="cache miss")
        run(second, env=tiny, error="cache hit")
        run(first, env=tiny, error="cache miss")
        for index in indexes_for(first):
            index.unlink()
        run(second, env=tiny, error="cache miss")
        assert not builds_of(first), builds_of(first)
        for value in ("x", "-1", "1.5"):
            run(first, env={"INTELLECT_CACHE_MAX_MB": value}, code=2, error="INTELLECT_CACHE_MAX_MB")
        cleaned = subprocess.run([args.cli, "cache", "clean", "--cache-dir", str(cache)], cwd=root, env=environment,
                                 capture_output=True, text=True, timeout=180)
        assert cleaned.returncode == 0 and "Removed" in cleaned.stdout, cleaned
        assert not [path for path in cache.iterdir() if path.suffix == ".json" or re.fullmatch("[0-9a-f]{64}", path.name)]
        assert all(path.exists() for path in user_files), "cache clean removed a file the runner did not create"
        run(first, error="cache miss")
    print("source runner checks passed")


if __name__ == "__main__":
    main()
