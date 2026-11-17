#!/usr/bin/env python3
"""Cross-check intellect's modules against float32 PyTorch through safetensors.

Exits 77 when torch or safetensors is missing. For each module in MODULES this
script draws parameter values, inputs and an upstream gradient. The intellect
worker builds its module of the same name, saves its initial parameters, loads
the drawn ones by strict state_dict, and saves its output and the gradients of
sum(output * upstream), for the parameters and the float inputs. Initial values
must follow torch's init, exactly when torch's are constant and by a two-sample
Kolmogorov-Smirnov test against at least REFERENCE_DRAWS of torch's draws when
random. A tensor too small for that test must vary and stay within the range of
torch's draws. Outputs and gradients must agree within
test_pytorch_state.py's bar. A case with slack may also miss by twice the
distance between float32 and float64 PyTorch on that tensor. Attention and
convolution get it: their parameter gradients sum enough products that float32
PyTorch itself can miss float64 by more than the bar's atol, as attention's do.
"""

import argparse
from collections import namedtuple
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

KS_ALPHA = 1e-6
REFERENCE_DRAWS = 4096


def rows(*shape):
    """N(0.5, 2) groups along the first axis, with group 0 small enough that eps
    matters. Constant rows, whose gradients cancel to near 0, are left to the
    float64 cases in test_pytorch_ops.py."""
    x = torch.randn(shape) * 2 + 0.5
    x[0] *= 1e-3
    return {"input": x}


def ids(*shape, high):
    return {"ids": torch.randint(0, high, shape).float()}


def attention_inputs(embed_dim, query, key=None, mask=None, bias=True):
    drawn = {"param.in_proj_weight": torch.randn(3 * embed_dim, embed_dim) / math.sqrt(embed_dim),
             "param.out_proj.weight": torch.randn(embed_dim, embed_dim) / math.sqrt(embed_dim)}
    if bias:
        drawn["param.in_proj_bias"] = torch.randn(3 * embed_dim) * 0.1
        drawn["param.out_proj.bias"] = torch.randn(embed_dim) * 0.1
    if key is None:
        drawn["input"] = torch.randn(query)
    else:
        drawn.update(query=torch.randn(query), key=torch.randn(key), value=torch.randn(key))
    if mask is not None:
        drawn["attn_mask"] = mask
    return drawn


def unary(model, inputs):
    return model(inputs["input"]) if "input" in inputs else model(inputs["ids"].long())


def attend(is_causal=False):
    def forward(model, inputs):
        q, k, v = [inputs.get(name, inputs.get("input")) for name in ("query", "key", "value")]
        mask = inputs.get("attn_mask")
        if is_causal:
            # PyTorch requires the mask that is_causal promises; intellect builds it.
            mask = torch.full((q.shape[0], k.shape[0]), -math.inf).triu(1)
        return model(q, k, v, attn_mask=mask, need_weights=False, is_causal=is_causal)[0]
    return forward


def scores_mask():
    mask = torch.randn(5, 5)
    mask[1, 3] = -math.inf
    mask[2] = -math.inf
    return mask


Case = namedtuple("Case", "make draw forward slack", defaults=(unary, False))


def attention_case(make, draw, is_causal=False):
    return Case(make, draw, attend(is_causal), slack=True)


MODULES = {
    "embedding": Case(lambda: nn.Embedding(1000, 64), lambda: ids(2, 3, 4, high=1000)),
    "layer_norm": Case(lambda: nn.LayerNorm(8), lambda: rows(6, 8)),
    "layer_norm_two_axes": Case(lambda: nn.LayerNorm([4, 5], eps=1e-3), lambda: rows(3, 4, 5)),
    "layer_norm_no_bias": Case(lambda: nn.LayerNorm(6, bias=False), lambda: rows(5, 6)),
    "layer_norm_no_affine": Case(lambda: nn.LayerNorm(6, elementwise_affine=False), lambda: rows(5, 6)),
    "rms_norm": Case(lambda: nn.RMSNorm(8), lambda: rows(6, 8)),
    "rms_norm_two_axes": Case(lambda: nn.RMSNorm([4, 5], eps=1e-3), lambda: rows(3, 4, 5)),
    "rms_norm_no_affine": Case(lambda: nn.RMSNorm(6, elementwise_affine=False), lambda: rows(5, 6)),
    "sequential": Case(lambda: nn.Sequential(nn.Embedding(50, 8), nn.LayerNorm(8), nn.Linear(8, 8), nn.RMSNorm(8)),
                       lambda: ids(4, 5, high=50)),
    "conv2d": Case(lambda: nn.Conv2d(3, 4, 3, padding=1), lambda: {"input": torch.randn(2, 3, 5, 6)}, slack=True),
    "conv2d_groups": Case(lambda: nn.Conv2d(4, 6, (3, 2), stride=(2, 1), padding=(1, 0), dilation=(1, 2), groups=2,
                                            bias=False),
                          lambda: {"input": torch.randn(2, 4, 7, 8)}, slack=True),
    "cnn": Case(lambda: nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(4, 2, 3),
                                      nn.AvgPool2d(2, ceil_mode=True)),
                lambda: {"input": torch.randn(2, 1, 8, 9)}, slack=True),
    "attention": attention_case(lambda: nn.MultiheadAttention(32, 4), lambda: attention_inputs(32, (5, 32))),
    "attention_cross": attention_case(lambda: nn.MultiheadAttention(8, 4),
                                      lambda: attention_inputs(8, (5, 3, 8), (7, 3, 8))),
    "attention_batch_first_mask": attention_case(lambda: nn.MultiheadAttention(8, 2, batch_first=True),
                                                 lambda: attention_inputs(8, (3, 5, 8), mask=scores_mask())),
    "attention_causal": attention_case(lambda: nn.MultiheadAttention(8, 2),
                                       lambda: attention_inputs(8, (4, 8), (6, 8)), is_causal=True),
    "attention_no_bias": attention_case(lambda: nn.MultiheadAttention(8, 2, bias=False),
                                        lambda: attention_inputs(8, (5, 3, 8), bias=False)),
    "attention_eval": attention_case(lambda: nn.MultiheadAttention(8, 2, dropout=0.5).eval(),
                                     lambda: attention_inputs(8, (5, 3, 8))),
    "attention_no_keys": attention_case(lambda: nn.MultiheadAttention(8, 2),
                                        lambda: attention_inputs(8, (3, 8), (0, 8))),
    "attention_no_queries": attention_case(lambda: nn.MultiheadAttention(8, 2),
                                           lambda: attention_inputs(8, (0, 8), (3, 8))),
    "activations": Case(lambda: nn.Sequential(nn.Linear(4, 8), nn.LeakyReLU(0.2), nn.Linear(8, 8), nn.GELU(),
                                             nn.Linear(8, 3)),
                         lambda: {"input": 2 * torch.randn(6, 4)}),
}
GRADIENT_INPUTS = ("input", "query", "key", "value")


def ks_distance(a, b):
    a, b = a.flatten().double().sort().values, b.flatten().double().sort().values
    points = torch.cat([a, b])
    cdf = [torch.searchsorted(v, points, right=True).double() / v.numel() for v in (a, b)]
    return (cdf[0] - cdf[1]).abs().max().item()


def reference_draws(case, key, want):
    state = torch.get_rng_state()
    draws, seed = [want.flatten()], 1
    while sum(draw.numel() for draw in draws) < REFERENCE_DRAWS:
        torch.manual_seed(seed)
        draws.append(case.make().state_dict()[key].flatten())
        seed += 1
    torch.set_rng_state(state)
    return torch.cat(draws)


def check_init(case, fresh, init, report):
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
            reference = reference_draws(case, key, want)
            n, m = got.numel(), reference.numel()
            critical = math.sqrt(-math.log(KS_ALPHA / 2) / 2 * (n + m) / (n * m))
            ks_can_reject = critical < 1
            if ks_can_reject:
                distance = ks_distance(got, reference)
                report["ks"].append(f"{key} {distance:.3f}/{critical:.3f}")
                if distance > critical:
                    report["failures"].append(f"init {key}: KS distance {distance:.3f} from PyTorch's init "
                                              f"exceeds {critical:.3f}")
                continue
            low, high = reference.min().item(), reference.max().item()
            slack = (high - low) / 100
            report["ks"].append(f"{key} range")
            if got.min().item() < low - slack or got.max().item() > high + slack or bool((got == got.flatten()[0]).all()):
                report["failures"].append(f"init {key}: {got.flatten().tolist()} are constant or leave the "
                                          f"range [{low:.3g}, {high:.3g}] of PyTorch's init")


def parameters(inputs):
    return {key[6:]: value for key, value in inputs.items() if key.startswith("param.")}


def module_inputs(inputs):
    return {key: value for key, value in inputs.items() if not key.startswith("param.") and key != "upstream"}


def torch_result(case, inputs, dtype):
    model = case.make().to(dtype)
    model.load_state_dict({key: value.to(dtype) for key, value in parameters(inputs).items()}, strict=True)
    tensors = {key: value.detach().to(dtype) for key, value in module_inputs(inputs).items()}
    for key in GRADIENT_INPUTS:
        if key in tensors:
            tensors[key].requires_grad_(True)
    y = case.forward(model, tensors)
    (y * inputs["upstream"].to(dtype)).sum().backward()
    result = {f"grad.{key}": p.grad for key, p in model.named_parameters()}
    result.update({f"grad.{key}": tensors[key].grad for key in GRADIENT_INPUTS if key in tensors})
    result["output"] = y.detach()
    return result


def run_case(directory, name, out, seed):
    case = MODULES[name]
    torch.manual_seed(seed)
    fresh = {key: value.detach().clone() for key, value in case.make().state_dict().items()}
    report = {"failures": [], "tensors": 0, "abs": 0.0, "bar": 0.0, "worst": "", "ks": []}
    check_init(case, fresh, {key[5:]: value for key, value in out.items() if key.startswith("init.")}, report)

    inputs = st.load_file(directory / f"{name}.in.safetensors")
    want = torch_result(case, inputs, torch.float32)
    slack = {}
    if case.slack:
        exact = torch_result(case, inputs, torch.float64)
        slack = {key: 2 * (value.double() - exact[key]).abs().max().item() if value.numel() else 0.0
                 for key, value in want.items()}
    compare(name, {key: value for key, value in out.items() if not key.startswith("init.")}, want, report, slack)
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
    for seed, (name, case) in enumerate(MODULES.items()):
        torch.manual_seed(1000 + seed)
        drawn = case.make().state_dict()
        inputs = {f"param.{key}": torch.randn(value.shape) * 0.5 + 1 for key, value in drawn.items()}
        inputs.update(case.draw())
        probe = case.make()
        probe.load_state_dict(parameters(inputs))
        inputs["upstream"] = torch.randn(case.forward(probe, module_inputs(inputs)).shape)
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
