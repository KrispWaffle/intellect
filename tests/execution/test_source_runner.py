"""Run real C++ programs and kernels, including dependency cache invalidation."""
import argparse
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

        def run(*argv, code=0, output=None, error=None):
            result = subprocess.run([*prefix, *map(str, argv)], cwd=root,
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
        workers = [subprocess.Popen([*prefix, *native, str(kernel)], cwd=root,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                   for _ in range(2)]
        for worker in workers:
            stdout, stderr = worker.communicate(timeout=180)
            assert worker.returncode == 0, (worker.returncode, stdout, stderr)
            assert stdout.strip() == "2 4 6", stdout
        run(*native, kernel, output="2 4 6", error="cache hit")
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
        run("emit", program, code=2, error="main() programs accept run")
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
