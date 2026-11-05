#!/usr/bin/env python3
"""Cross-check intellect models against the same float32 PyTorch modules.

For each case in MODELS, PyTorch builds the model and saves its state_dict, an
input and an upstream gradient. intellect_pytorch_modules loads them, with
strict keys, into the intellect model of the same name and saves the forward
output and the gradient of sum(output * upstream) for every parameter. Each
must match PyTorch within the tolerance of test_pytorch_optimizers.py. A case
the worker does not list, or an output it does not write, fails. Exits 77 when
torch or safetensors is missing.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

try:
    import torch
    import safetensors.torch as st
except ImportError as error:
    torch = st = None
    unavailable = error

RTOL, ATOL = 1e-5, 5e-7


def activations():
    """Sequential{Linear, leaky_relu(0.2) lambda, Linear, nn::gelu, Linear}."""
    nn = torch.nn
    model = nn.Sequential(nn.Linear(4, 8), nn.LeakyReLU(0.2), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 3))
    x = 2 * torch.randn(6, 4)
    hidden = model[0](x)
    if not (bool((hidden < 0).any()) and bool((hidden > 0).any())):
        raise RuntimeError("the input must reach both sides of leaky_relu")
    return model, x


MODELS = {"activations": activations}


def compare(actual, expected):
    """Failures, and the largest share of the bar any tensor uses."""
    if set(actual) != set(expected):
        return [f"keys {sorted(set(actual) ^ set(expected))} are not in both"], 0.0
    failures, worst = [], 0.0
    for key in sorted(expected):
        a, e = actual[key].double(), expected[key].double()
        if a.shape != e.shape:
            failures.append(f"{key}: shape {list(a.shape)} versus PyTorch {list(e.shape)}")
        elif not bool(torch.isfinite(a).all()):
            failures.append(f"{key}: nonfinite intellect values")
        else:
            bar = ((a - e).abs() / (ATOL + RTOL * e.abs())).max().item() if e.numel() else 0.0
            worst = max(worst, bar)
            if bar > 1:
                failures.append(f"{key}: max abs error {(a - e).abs().max().item():.3e} uses {bar:.2f} of the bar")
    return failures, worst


def run_case(args, name, build):
    directory = args.work_dir / name
    directory.mkdir(parents=True)
    torch.manual_seed(0)
    model, x = build()
    output = model(x)
    upstream = torch.randn(output.shape)
    (output * upstream).sum().backward()
    st.save_file({key: value.detach().clone() for key, value in model.state_dict().items()},
                 directory / "model.safetensors")
    st.save_file({"input": x, "upstream": upstream}, directory / "data.safetensors")
    expected = {"output": output.detach()}
    expected.update({f"grad.{key}": p.grad for key, p in model.named_parameters()})

    command = [str(args.exe), "--case", name, "--dir", str(directory),
               "--work-root", str(args.work_dir / "native"), "--cc", args.cc]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if result.returncode:
        return [f"worker exited {result.returncode}: {result.stderr.strip()}"], 0.0, 0
    if not (directory / "output.safetensors").is_file():
        return ["worker wrote no output.safetensors"], 0.0, 0
    failures, worst = compare(st.load_file(directory / "output.safetensors"), expected)
    return failures, worst, len(expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="intellect_pytorch_modules executable")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cc", required=True, help="C compiler for the native JIT")
    args = parser.parse_args(argv)
    if torch is None:
        print(f"PyTorch or safetensors unavailable, skipping: {unavailable}")
        return 77
    torch.set_num_threads(1)
    listed = json.loads(subprocess.run([str(args.exe), "--list"], capture_output=True, text=True,
                                       check=True, timeout=60).stdout)
    if sorted(listed) != sorted(MODELS):
        print(f"FAIL: the worker lists {listed}, expected {sorted(MODELS)}")
        return 1
    shutil.rmtree(args.work_dir, ignore_errors=True)
    print(f"float32 torch {torch.__version__}; bar rtol {RTOL:g}, atol {ATOL:g}")
    failed = 0
    for name, build in MODELS.items():
        failures, worst, tensors = run_case(args, name, build)
        failed += bool(failures)
        print(f"{name}: {'FAIL' if failures else 'ok'}; {tensors} tensors, bar used {worst:.3f}")
        for failure in failures:
            print(f"  {failure}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
