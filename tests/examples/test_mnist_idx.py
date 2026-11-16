#!/usr/bin/env python3
"""Run examples/training/mnist.cpp's dataset mode on generated IDX files.

The example must pass on matching test labels and fail on shuffled ones.
"""

import argparse
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def write_split(directory, prefix, labels, shown, rng):
    pixels = bytearray()
    for label in labels:
        image = bytearray(rng.randrange(40) for _ in range(784))
        image[(2 * label + 4) * 28:(2 * label + 6) * 28] = b"\xff" * 56
        pixels += image
    (directory / f"{prefix}-images-idx3-ubyte").write_bytes(struct.pack(">IIII", 2051, len(labels), 28, 28) + pixels)
    (directory / f"{prefix}-labels-idx1-ubyte").write_bytes(struct.pack(">II", 2049, len(shown)) + bytes(shown))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--example", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    shutil.rmtree(args.scratch, ignore_errors=True)
    rng = random.Random(1)
    train = [rng.randrange(10) for _ in range(1280)]
    test = [rng.randrange(10) for _ in range(1000)]
    shuffled = rng.sample(test, len(test))
    failures = []
    for name, shown, code, text in (("matching", test, 0, "test accuracy 100.00%"),
                                    ("shuffled", shuffled, 1, "Test accuracy is below 90%")):
        directory = args.scratch / name
        directory.mkdir(parents=True)
        write_split(directory, "train", train, train, rng)
        write_split(directory, "t10k", test, shown, rng)
        result = subprocess.run([args.cli, "--cache-dir", args.cache_dir, args.example, str(directory)],
                                capture_output=True, text=True, timeout=240)
        output = result.stdout + result.stderr
        print(f"{name} test labels: exit {result.returncode}")
        if result.returncode != code or text not in output:
            failures.append(f"{name} test labels: wanted exit {code} and '{text}', got exit "
                            f"{result.returncode}:\n{output}")
    shutil.rmtree(args.scratch, ignore_errors=True)
    for failure in failures:
        print(f"FAIL {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
