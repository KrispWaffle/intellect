#!/usr/bin/env python3
"""Cross-check intellect's modules against float32 PyTorch through safetensors.

Exits 77 when torch or safetensors is missing. For each module in MODULES this
script draws parameter values, an input and an upstream gradient. The intellect
worker builds its module of the same name, saves its initial parameters, loads
the drawn ones by strict state_dict, and saves its output and the gradients of
sum(output * upstream). Initial values must follow torch's init, exactly when
torch's are constant and by a two-sample Kolmogorov-Smirnov test when random.
Outputs and gradients must agree within test_pytorch_state.py's bar.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

try:
    import torch
    import torch.nn as nn
    import safetensors.torch as st
except ImportError as error:
    print(f"PyTorch or safetensors unavailable, skipping: {error}")
    sys.exit(77)
if not hasattr(nn, "RMSNorm"):
    print(f"skipped: torch {torch.__version__} has no nn.RMSNorm; these checks need torch 2.4 or later")
    sys.exit(77)

from test_pytorch_state import ATOL, RTOL, compare, configure

# A correct init fails the test below with about this probability.
KS_ALPHA = 1e-6


def rows(*shape):
    """N(0.5, 2) groups along the first axis, with group 0 small enough that eps
    matters. Constant rows, whose gradients cancel to near 0, are left to the
    float64 cases in test_pytorch_ops.py."""
    x = torch.randn(shape) * 2 + 0.5
    x[0] *= 1e-3
    return {"input": x}


def ids(*shape, high):
    return {"ids": torch.randint(0, high, shape).float()}


MODULES = {
    "embedding": (lambda: nn.Embedding(1000, 64), lambda: ids(2, 3, 4, high=1000)),
    "layer_norm": (lambda: nn.LayerNorm(8), lambda: rows(6, 8)),
    "layer_norm_two_axes": (lambda: nn.LayerNorm([4, 5], eps=1e-3), lambda: rows(3, 4, 5)),
    "layer_norm_no_bias": (lambda: nn.LayerNorm(6, bias=False), lambda: rows(5, 6)),
    "layer_norm_no_affine": (lambda: nn.LayerNorm(6, elementwise_affine=False), lambda: rows(5, 6)),
    "rms_norm": (lambda: nn.RMSNorm(8), lambda: rows(6, 8)),
    "rms_norm_two_axes": (lambda: nn.RMSNorm([4, 5], eps=1e-3), lambda: rows(3, 4, 5)),
    "rms_norm_no_affine": (lambda: nn.RMSNorm(6, elementwise_affine=False), lambda: rows(5, 6)),
    "sequential": (lambda: nn.Sequential(nn.Embedding(50, 8), nn.LayerNorm(8), nn.Linear(8, 8), nn.RMSNorm(8)),
                   lambda: ids(4, 5, high=50)),
    "activations": (lambda: nn.Sequential(nn.Linear(4, 8), nn.LeakyReLU(0.2), nn.Linear(8, 8), nn.GELU(),
                                          nn.Linear(8, 3)),
                    lambda: {"input": 2 * torch.randn(6, 4)}),
}


def ks_distance(a, b):
    a, b = a.flatten().double().sort().values, b.flatten().double().sort().values
    points = torch.cat([a, b])
    cdf = [torch.searchsorted(v, points, right=True).double() / v.numel() for v in (a, b)]
    return (cdf[0] - cdf[1]).abs().max().item()


def check_init(fresh, init, report):
    if set(init) != set(fresh):
        report["failures"].append(f"init keys {sorted(set(init) ^ set(fresh))} are not in both")
        return
    for key, want in fresh.items():
        got = init[key]
        if got.shape != want.shape:
            report["failures"].append(f"init {key}: shape {list(got.shape)} versus PyTorch {list(want.shape)}")
        elif want.numel() and bool((want == want.flatten()[0]).all()):
            if not torch.equal(got, want):
                report["failures"].append(f"init {key}: differs from PyTorch's constant {want.flatten()[0].item()}")
        else:
            n = want.numel()
            critical = math.sqrt(-math.log(KS_ALPHA / 2) / n)
            distance = ks_distance(got, want)
            report["ks"].append(f"{key} {distance:.3f}/{critical:.3f}")
            if distance > critical:
                report["failures"].append(f"init {key}: KS distance {distance:.3f} from PyTorch's init "
                                          f"exceeds {critical:.3f}")


def run_case(directory, name, out, seed):
    make, draw = MODULES[name]
    torch.manual_seed(seed)
    model = make()
    fresh = {key: value.detach().clone() for key, value in model.state_dict().items()}
    report = {"failures": [], "tensors": 0, "abs": 0.0, "bar": 0.0, "worst": "", "ks": []}
    check_init(fresh, {key[5:]: value for key, value in out.items() if key.startswith("init.")}, report)

    inputs = st.load_file(directory / f"{name}.in.safetensors")
    model.load_state_dict({key[6:]: value for key, value in inputs.items() if key.startswith("param.")},
                          strict=True)
    x = inputs.get("input")
    if x is not None:
        x.requires_grad_(True)
        y = model(x)
    else:
        y = model(inputs["ids"].long())
    (y * inputs["upstream"]).sum().backward()
    want = {f"grad.{key}": p.grad for key, p in model.named_parameters()}
    if x is not None:
        want["grad.input"] = x.grad
    want["output"] = y.detach()
    compare(name, {key: value for key, value in out.items() if not key.startswith("init.")}, want, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="intellect_module_tests executable")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cc", required=True, help="C compiler for the native JIT")
    args = parser.parse_args(argv)
    configure()
    listed = json.loads(subprocess.run([str(args.exe), "--module-list"], capture_output=True, text=True,
                                       check=True, timeout=60).stdout)
    if sorted(listed) != sorted(MODULES) or len(listed) != len(MODULES):
        print(f"FAIL: the worker lists {listed}, expected {sorted(MODULES)}")
        return 1
    shutil.rmtree(args.work_dir, ignore_errors=True)
    directory = args.work_dir / "cases"
    directory.mkdir(parents=True)
    for seed, name in enumerate(MODULES):
        torch.manual_seed(1000 + seed)
        drawn = MODULES[name][0]().state_dict()
        inputs = {f"param.{key}": torch.randn(value.shape) * 0.5 + 1 for key, value in drawn.items()}
        inputs.update(MODULES[name][1]())
        probe = MODULES[name][0]()
        probe.load_state_dict({key[6:]: value for key, value in inputs.items() if key.startswith("param.")})
        x = inputs.get("input")
        shape = probe(x if x is not None else inputs["ids"].long()).shape
        inputs["upstream"] = torch.randn(shape)
        st.save_file(inputs, directory / f"{name}.in.safetensors")
    command = [str(args.exe), "--module-worker", "--dir", str(directory),
               "--work-root", str(args.work_dir / "native"), "--cc", args.cc]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode:
        print(f"FAIL: worker exited {result.returncode}: {result.stderr.strip()}")
        return 1
    print(f"float32 torch {torch.__version__}; bar rtol {RTOL:g}, atol {ATOL:g}; init KS alpha {KS_ALPHA:g}")
    failures = 0
    for seed, name in enumerate(MODULES):
        path = directory / f"{name}.out.safetensors"
        if not path.is_file():
            failures += 1
            print(f"{name}: FAIL the worker wrote no {path.name}")
            continue
        report = run_case(directory, name, st.load_file(path), seed)
        failed = bool(report["failures"])
        failures += failed
        print(f"{name}: {'FAIL' if failed else 'ok'}; {report['tensors']} tensors, max abs {report['abs']:.2e}, "
              f"bar used {report['bar']:.3f} ({report['worst']}); KS {', '.join(report['ks']) or 'none'}")
        for failure in report["failures"]:
            print(f"  {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
