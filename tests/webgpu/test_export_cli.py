"""Check `intellect export`: it runs a main() program with an export folder,
moves what the program wrote into --output, and fails when nothing was
written. Exporting needs no GPU or Dawn."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")

PROGRAM = r"""
#include "intellect.hpp"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
  auto x = tensor({3}, {1, 2, 3});
  auto w = tensor({3}, {0.5f, 0.25f, 2.0f});
  const auto out = webgpu_export_directory();
  if (out.empty()) {
    std::cout << "not exporting\n";
    return 0;
  }
  std::cout << "VIZ=" << std::getenv("VIZ") << "\n";
  if (argc > 1 && std::strcmp(argv[1], "--skip") == 0) return 0;
  if (argc > 1 && std::strcmp(argv[1], "--empty-folder") == 0) {
    std::filesystem::create_directories(out / "empty");
    return 0;
  }
  export_webgpu(generate(x * w, {genType::WGSL, "scaled"}), out, {{"x", x}});
  std::ofstream(out / "page.html") << "<!doctype html><title>" << (argc > 1 ? argv[1] : "") << "</title>\n";
  return 0;
}
"""

KERNEL_FILE = r"""
#include "intellect.hpp"
#include "cli/kernel_entry.hpp"
TensorPtr intellect_kernel() { return tensor({3}, {1, 2, 3}) * tensor(2.0f); }
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="export ", dir=args.scratch) as directory:
        root = Path(directory)
        environment = dict(os.environ, VIZ="0", INTELLECT_DAWN=str(root / "no-dawn"))
        if os.name == "nt":
            environment = {key: value for key, value in environment.items()
                           if key.upper() not in ("INCLUDE", "LIB", "LIBPATH")
                           and not key.upper().startswith("VSCMD_")}

        def run(*tail, code=0, **env):
            result = subprocess.run([args.cli, "--config", str(args.config), "--cache-dir", str(root / "cache"),
                                     *map(str, tail)], cwd=root, env=dict(environment, **env),
                                    capture_output=True, text=True, timeout=600)
            assert result.returncode == code, (tail, result.returncode, result.stdout, result.stderr)
            return result

        program = root / "toy.cpp"
        program.write_text(PROGRAM, encoding="utf-8")
        assert "not exporting" in run(program).stdout, "outside export the folder is empty"
        assert "not exporting" in run(program, INTELLECT_EXPORT_DIR=str(root / "stray")).stdout, \
            "a run ignores an inherited export folder"

        exported = run("export", program, "hello", "-o", "out", VIZ="1", VIZ_BROWSER="0")
        assert "VIZ=0" in exported.stdout, exported.stdout
        out = root / "out"
        assert {p.name for p in out.iterdir()} == {
            "scaled.json", "scaled.safetensors", "intellect-webgpu.js", "page.html"}, list(out.iterdir())
        assert "<title>hello</title>" in (out / "page.html").read_text(encoding="utf-8")
        # Pages served from one origin share file names such as vocab.json, so
        # every fetch must revalidate: the runtime's one fetch says so, and the
        # example pages fetch only through it.
        runtime = (out / "intellect-webgpu.js").read_text(encoding="utf-8")
        assert re.findall(r"\bfetch\([^)]*\)", runtime) == ["fetch(url, { cache: 'no-cache' })"], runtime
        examples = Path(__file__).resolve().parents[2] / "examples"
        # docs/webgpu.md exports into examples/webgpu/out, which git ignores:
        # what a developer keeps there is not an example page.
        exports = examples / "webgpu" / "out"
        raw = [str(p) for p in examples.rglob("*.js") if p.name != "intellect-webgpu.js"
               and exports not in p.parents
               and re.search(r"\bfetch\(", p.read_text(encoding="utf-8"))]
        assert not raw, f"fetch through fetchFile instead: {raw}"
        meta = json.loads((out / "scaled.json").read_text(encoding="utf-8"))
        assert list(meta["inputs"]) == ["x"] and meta["output"]["shape"] == [3], meta
        assert not [p for p in root.iterdir() if p.name.startswith(".intellect-export-")], "staging is removed"

        (out / "notes.txt").write_text("mine", encoding="utf-8")
        run("export", "--output", "out", program, "again")
        assert "<title>again</title>" in (out / "page.html").read_text(encoding="utf-8")
        assert (out / "notes.txt").read_text(encoding="utf-8") == "mine"

        failed = run("export", program, "--skip", "-o", "empty", code=1)
        assert "exported nothing" in failed.stderr, failed.stderr
        assert not (root / "empty").exists(), "a failed export writes no folder"
        failed = run("export", program, "--empty-folder", "-o", "empty", code=1)
        assert "exported nothing" in failed.stderr, failed.stderr
        assert not (root / "empty").exists(), "an export of only folders writes no folder"
        assert (run("export", "absent.cpp", "-o", "absent", code=1).stderr ==
                run("absent.cpp", code=1).stderr), "export and run report a missing file alike"

        kernel = root / "kernel.cpp"
        kernel.write_text(KERNEL_FILE, encoding="utf-8")
        assert "main()" in run("export", kernel, "-o", "k", code=2).stderr
        assert "--output" in run("export", program, code=2).stderr
        assert "C++ file" in run("export", "matmul", "-o", "m", code=2).stderr
    print("export command checks passed")


if __name__ == "__main__":
    main()
