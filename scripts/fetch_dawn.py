#!/usr/bin/env python3
"""Download the Dawn release intellect's WebGPU runtime is built against and
turn it into the shared library intellect loads at run time.

Windows only: Dawn's release archives hold a static library, so this links
webgpu_dawn.dll from it with Visual Studio's linker and copies the DirectX
shader compiler DLLs (dxcompiler.dll, dxil.dll) from the Windows SDK beside
it. Point INTELLECT_DAWN at the printed path, or put the folder on PATH.

On Linux and macOS, build Dawn from source at the same commit with
-DDAWN_BUILD_MONOLITHIC_LIBRARY=SHARED and point INTELLECT_DAWN at
libwebgpu_dawn.so or libwebgpu_dawn.dylib.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "v20261016.190333"
COMMIT = "67d4d6e64b0755d638f76549794692badfdbc8ab"
ARCHIVE = f"Dawn-{COMMIT}-windows-latest-Release.tar.gz"
SHA256 = "57402c6aa887e30d3e5710707d6b0677d8292538ab941628c624635022bfa49f"
URL = f"https://github.com/google/dawn/releases/download/{RELEASE}/{ARCHIVE}"

# The release's static library was built with a newer MSVC STL than Visual
# Studio 2022 ships; these are the vectorized algorithm helpers it references.
STL_SHIMS = r"""
#include <cstdint>
#include <cstring>
template <class T> static void *unique(void *first, void *last) {
  T *f = static_cast<T *>(first), *l = static_cast<T *>(last);
  if (f == l) return l;
  T *out = f;
  for (T *p = f + 1; p != l; ++p)
    if (std::memcmp(p, out, sizeof(T)) != 0) *++out = *p;
  return out + 1;
}
template <class T, bool Max> static const void *extreme(const void *first, const void *last) {
  const T *f = static_cast<const T *>(first), *l = static_cast<const T *>(last);
  if (f == l) return l;
  const T *best = f;
  for (const T *p = f + 1; p != l; ++p)
    if (Max ? *best < *p : *p < *best) best = p;
  return best;
}
extern "C" {
void *__stdcall __std_unique_4(void *f, void *l) noexcept { return unique<std::uint32_t>(f, l); }
void *__stdcall __std_unique_8(void *f, void *l) noexcept { return unique<std::uint64_t>(f, l); }
void __stdcall __std_rotate(void *first, void *mid, void *last) noexcept {
  auto reverse = [](unsigned char *a, unsigned char *b) {
    while (a < b) { unsigned char t = *a; *a++ = *--b; *b = t; }
  };
  auto *f = static_cast<unsigned char *>(first), *m = static_cast<unsigned char *>(mid),
       *l = static_cast<unsigned char *>(last);
  reverse(f, m); reverse(m, l); reverse(f, l);
}
const void *__stdcall __std_min_element_4u(const void *f, const void *l) noexcept { return extreme<std::uint32_t, false>(f, l); }
const void *__stdcall __std_min_element_8u(const void *f, const void *l) noexcept { return extreme<std::uint64_t, false>(f, l); }
const void *__stdcall __std_max_element_4u(const void *f, const void *l) noexcept { return extreme<std::uint32_t, true>(f, l); }
}
"""


def download(path):
    print(f"downloading {URL}", flush=True)
    with urllib.request.urlopen(URL) as response, open(path, "wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"fetch_dawn: {ARCHIVE} has SHA-256 {digest}, expected {SHA256}")


def vcvars():
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                   "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not vswhere.is_file():
        sys.exit("fetch_dawn: Visual Studio's vswhere.exe was not found")
    found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                            "-property", "installationPath"],
                           check=True, capture_output=True, text=True).stdout.strip()
    script = Path(found, "VC", "Auxiliary", "Build", "vcvarsall.bat")
    if not found or not script.is_file():
        sys.exit("fetch_dawn: no Visual Studio C++ x64 toolset was found")
    return script


def shader_compiler():
    kits = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Windows Kits", "10", "bin")
    for version in sorted((p for p in kits.glob("10.*") if p.is_dir()), reverse=True):
        x64 = version / "x64"
        if (x64 / "dxcompiler.dll").is_file() and (x64 / "dxil.dll").is_file():
            return [x64 / "dxcompiler.dll", x64 / "dxil.dll"]
    sys.exit("fetch_dawn: no Windows SDK with dxcompiler.dll and dxil.dll was found")


def check_release():
    """RELEASE must be the release intellect's vendored webgpu.h came from."""
    header = (ROOT / "src" / "backends" / "webgpu" / "device.hpp").read_text(encoding="utf-8")
    pinned = re.search(r'webgpu_dawn_release = "([^"]+)"', header)
    if not pinned or pinned.group(1) != RELEASE:
        sys.exit(f"fetch_dawn: device.hpp pins Dawn {pinned and pinned.group(1)} but this script fetches "
                 f"{RELEASE}; update RELEASE, COMMIT and SHA256 together")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "dawn",
                        help="directory for webgpu_dawn.dll (default: build/dawn)")
    args = parser.parse_args()
    check_release()
    if sys.platform != "win32":
        sys.exit(__doc__.split("\n\n")[2])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fetch-dawn-") as work:
        work = Path(work)
        archive = work / ARCHIVE
        download(archive)
        with tarfile.open(archive) as tar:
            wanted = [m for m in tar.getmembers()
                      if m.name.endswith(("/lib/webgpu_dawn.lib", "/include/dawn/webgpu.h"))]
            tar.extractall(work, members=wanted, filter="data")
        library = next(work.glob("Dawn-*/lib/webgpu_dawn.lib"))
        header = next(work.glob("Dawn-*/include/dawn/webgpu.h")).read_text(encoding="utf-8")
        names = sorted(set(re.findall(r"^WGPU_EXPORT [^(]*\b(wgpu\w+)\(", header, re.MULTILINE)))
        (work / "webgpu_dawn.def").write_text(
            "LIBRARY webgpu_dawn\nEXPORTS\n" + "".join(f"  {n}\n" for n in names), encoding="ascii")
        (work / "stl_shims.cpp").write_text(STL_SHIMS, encoding="ascii")
        script = work / "build.cmd"
        script.write_text(
            f'@call "{vcvars()}" x64 >nul\r\n'
            "cl /nologo /c /O2 /MD /std:c++20 stl_shims.cpp || exit /b 1\r\n"
            f'link /nologo /DLL /OUT:"{output / "webgpu_dawn.dll"}" /DEF:webgpu_dawn.def /MACHINE:X64 '
            f'stl_shims.obj "{library}" d3d12.lib dxgi.lib dxguid.lib user32.lib ole32.lib '
            "oleaut32.lib advapi32.lib gdi32.lib shell32.lib onecore.lib\r\n",
            encoding="ascii")
        print(f"linking webgpu_dawn.dll with {len(names)} exports", flush=True)
        result = subprocess.run(["cmd", "/c", str(script)], cwd=work, capture_output=True, text=True)
        if result.returncode:
            sys.exit(f"fetch_dawn: linking failed:\n{result.stdout}{result.stderr}")
    for dll in shader_compiler():
        shutil.copy2(dll, output / dll.name)
    (output / "dawn-release.json").write_text(
        json.dumps({"release": RELEASE, "commit": COMMIT, "archive_sha256": SHA256}, indent=2) + "\n",
        encoding="utf-8")
    print(f"Dawn {RELEASE} is ready. Set INTELLECT_DAWN={output / 'webgpu_dawn.dll'}")


if __name__ == "__main__":
    main()
