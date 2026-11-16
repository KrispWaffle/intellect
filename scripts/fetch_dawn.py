#!/usr/bin/env python3
"""Download the Dawn shared library intellect's WebGPU runtime is built
against, prebuilt for this platform by github.com/KrispWaffle/dawn-prebuilt.

Supports Linux x64 (Vulkan), macOS on Apple silicon (Metal) and Windows x64
(D3D12). Point INTELLECT_DAWN at the printed path, or put the folder on the
platform's library search path.
"""

import argparse
import hashlib
import json
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "v20261016.190333"
COMMIT = "67d4d6e64b0755d638f76549794692badfdbc8ab"
REPOSITORY = "https://github.com/KrispWaffle/dawn-prebuilt"
BUILDS = {
    ("linux", "x86_64"): ("linux-x64", "f4792f6d67c2b20057193a2dd727647e11cae239b0b83aa93426744eacd4b722",
                          "libwebgpu_dawn.so"),
    ("darwin", "arm64"): ("macos-arm64", "01aa44fb406d1c66ea52071ed3f62b394bac42f7039f1fc81c855fceebb0748b",
                          "libwebgpu_dawn.dylib"),
    ("win32", "AMD64"): ("windows-x64", "2df19212cd7e8d92ee077ba2969988e08cf360b80a98319f63db3135f2b4c17c",
                         "webgpu_dawn.dll"),
}


def check_release():
    """RELEASE must be the release intellect's vendored webgpu.h came from."""
    header = (ROOT / "src" / "backends" / "webgpu" / "device.hpp").read_text(encoding="utf-8")
    pinned = re.search(r'webgpu_dawn_release = "([^"]+)"', header)
    if not pinned or pinned.group(1) != RELEASE:
        sys.exit(f"fetch_dawn: device.hpp pins Dawn {pinned and pinned.group(1)} but this script fetches "
                 f"{RELEASE}; update RELEASE, COMMIT and BUILDS together")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "dawn",
                        help="directory for the library (default: build/dawn)")
    args = parser.parse_args()
    check_release()
    target = (sys.platform, platform.machine())
    if target not in BUILDS:
        sys.exit(f"fetch_dawn: no prebuilt Dawn for {target[0]} {target[1]}; build Dawn {RELEASE} from "
                 "source with -DDAWN_BUILD_MONOLITHIC_LIBRARY=SHARED and point INTELLECT_DAWN at it")
    suffix, sha256, library = BUILDS[target]
    archive_name = f"dawn-{RELEASE}-{suffix}.tar.gz"
    url = f"{REPOSITORY}/releases/download/{RELEASE}/{archive_name}"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fetch-dawn-") as work:
        archive = Path(work) / archive_name
        print(f"downloading {url}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
        except OSError as error:
            sys.exit(f"fetch_dawn: cannot download {url}: {error}")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != sha256:
            sys.exit(f"fetch_dawn: {archive_name} has SHA-256 {digest}, expected {sha256}")
        with tarfile.open(archive) as tar:
            # Extraction filters arrived in Python 3.12 and in some 3.9 to 3.11
            # patch releases. The checked SHA-256 already vouches for the archive.
            if hasattr(tarfile, "data_filter"):
                tar.extractall(output, filter="data")
            else:
                tar.extractall(output)
    if not (output / library).is_file():
        sys.exit(f"fetch_dawn: {archive_name} has no {library}")
    (output / "dawn-release.json").write_text(
        json.dumps({"release": RELEASE, "commit": COMMIT, "archive": url, "archive_sha256": sha256},
                   indent=2) + "\n", encoding="utf-8")
    print(f"Dawn {RELEASE} is ready. Set INTELLECT_DAWN={output / library}")


if __name__ == "__main__":
    main()
