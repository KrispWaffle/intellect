"""Compare intellect's logits with transformers' at every position.

For each FILE in WORK, prints each position's largest logit difference from
WORK/reference.safetensors, relative to that position's largest reference
logit, and whether both pick the same top token. Exits 1 unless every file
has the reference's shape and every position is within --tolerance.

usage: compare.py WORK FILE... [--tolerance 1e-4]
"""
import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

if not __debug__:
    raise SystemExit("run this script without python -O")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    reference = load_file(str(args.work / "reference.safetensors"))["logits"]
    failed = False
    for name in args.files:
        got = load_file(str(args.work / name))["logits"]
        if got.shape != reference.shape:
            print(f"{name}: shape {list(got.shape)}, reference {list(reference.shape)}")
            failed = True
            continue
        worst = 0.0
        for position in range(reference.shape[0]):
            want, have = reference[position], got[position]
            relative = float((have - want).abs().max() / want.abs().max())
            same = int(have.argmax()) == int(want.argmax())
            worst = max(worst, relative)
            print(f"{name} position {position}: {relative:.2e} of the largest logit, top token "
                  f"{'agrees' if same else f'{int(have.argmax())} against {int(want.argmax())}'}")
            failed |= not relative <= args.tolerance
        print(f"{name}: {reference.shape[0]} positions, worst {worst:.2e}, tolerance {args.tolerance:.0e}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
