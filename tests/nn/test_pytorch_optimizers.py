#!/usr/bin/env python3
"""Cross-check optimizer trajectories against float32 PyTorch; exits 77 without PyTorch 2.3.

The exact checks in optimizer_trajectory_tests are the main gate. This replays
each case with torch.optim from the same initial weights and batches and
reports the largest error at every step.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import warnings

# Tighter than the mlp workload's bar in examples/benchmarks/compare_pytorch.py (rtol 2e-4,
# atol 2e-6, loss atol 2e-4); see docs/resident-training.md.
RTOL, ATOL, LOSS_ATOL = 1e-5, 5e-7, 5e-7


def float32(value):
    # The worker prints float32 hyperparameters with 9 digits; recover their exact values.
    return struct.unpack("<f", struct.pack("<f", value))[0]


def read(torch, directory, name, shape):
    data = bytearray((directory / f"{name}.f32").read_bytes())
    if len(data) != math.prod(shape) * 4:
        raise ValueError(f"{name}: expected {math.prod(shape) * 4} bytes, got {len(data)}")
    return torch.frombuffer(data, dtype=torch.float32).clone().reshape(shape)


def configure(torch):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends.mkldnn, "matmul"):
        torch.backends.mkldnn.matmul.fp32_precision = "ieee"


def optimizer(torch, config, parameters):
    if config["lr2"] is not None:
        # The first half of the parameters trains at lr, the second half at lr2.
        half = len(parameters) // 2
        parameters = [{"params": parameters[:half]}, {"params": parameters[half:], "lr": float32(config["lr2"])}]
    if config["optimizer"] == "sgd":
        return torch.optim.SGD(parameters, lr=float32(config["lr"]), momentum=float32(config["momentum"]),
                               dampening=0, weight_decay=float32(config["weight_decay"]),
                               nesterov=config["nesterov"], foreach=False, fused=False)
    if config["optimizer"] == "adam":
        return torch.optim.Adam(parameters, lr=float32(config["lr"]),
                                betas=(float32(config["b1"]), float32(config["b2"])),
                                eps=float32(config["eps"]), foreach=False, fused=False)
    if config["optimizer"] == "adamw":
        return torch.optim.AdamW(parameters, lr=float32(config["lr"]),
                                 betas=(float32(config["b1"]), float32(config["b2"])), eps=float32(config["eps"]),
                                 weight_decay=float32(config["weight_decay"]), foreach=False, fused=False)
    if config["optimizer"] == "rmsprop":
        # RMSprop has no fused implementation.
        return torch.optim.RMSprop(parameters, lr=float32(config["lr"]), alpha=float32(config["alpha"]),
                                   eps=float32(config["eps"]), weight_decay=float32(config["weight_decay"]),
                                   momentum=float32(config["momentum"]), centered=config["centered"],
                                   foreach=False)
    raise ValueError(f"unknown optimizer: {config['optimizer']}")


def scheduler(torch, config, optim):
    schedulers = torch.optim.lr_scheduler
    if config["step_size"]:
        return schedulers.StepLR(optim, step_size=config["step_size"], gamma=float32(config["gamma"]))
    if not config["t_max"]:
        return None
    warmup = schedulers.LinearLR(optim, start_factor=float32(config["start_factor"]), end_factor=1.0,
                                 total_iters=config["warmup"])
    cosine = schedulers.CosineAnnealingLR(optim, T_max=config["t_max"], eta_min=float32(config["eta_min"]))
    return schedulers.SequentialLR(optim, [warmup, cosine], milestones=[config["warmup"]])


def reference(torch, meta, directory):
    """Every series the worker recorded, one row per call, from torch.optim."""
    config, calls, rows = meta["config"], meta["calls"], meta["rows"]
    accumulation = config["accumulation"]
    shapes = {series["name"]: series["shape"] for series in meta["series"]}
    names = ["w1", "b1", "w2", "b2"]
    parameters = [read(torch, directory, "initial." + name, shapes[name]).requires_grad_() for name in names]
    batches = read(torch, directory, "batches", [calls, rows, meta["features"]])
    labels = read(torch, directory, "labels", [calls, rows]).long()
    optim = optimizer(torch, config, parameters)
    expected = {name: [] for name in shapes}
    clipped = 0
    # SequentialLR passes an epoch to CosineAnnealingLR at its milestone, which warns.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        schedule = scheduler(torch, config, optim)
        w1, b1, w2, b2 = parameters
        for call in range(calls):
            logits = torch.relu(batches[call] @ w1 + b1) @ w2 + b2
            loss = torch.nn.functional.cross_entropy(logits, labels[call])
            # Gradients sum over microsteps until the update.
            loss.backward()
            expected["loss"].append(loss.detach().clone())
            expected["lr"].append(torch.tensor(optim.param_groups[0]["lr"], dtype=torch.float32))
            if "lr.1" in expected:
                expected["lr.1"].append(torch.tensor(optim.param_groups[1]["lr"], dtype=torch.float32))
            if (call + 1) % accumulation == 0:
                if config["max_grad_norm"] is not None:
                    norm = torch.nn.utils.clip_grad_norm_(parameters, float32(config["max_grad_norm"]),
                                                          foreach=False)
                    clipped += bool(norm > float32(config["max_grad_norm"]))
                optim.step()
                if schedule:
                    schedule.step()
                optim.zero_grad(set_to_none=True)
            if "microsteps" in expected:
                expected["microsteps"].append(torch.tensor((call + 1) % accumulation, dtype=torch.float32))
            for name, parameter in zip(names, parameters):
                if f"grad.{name}" in expected:
                    grad = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                    expected[f"grad.{name}"].append(grad.detach().clone())
                expected[name].append(parameter.detach().clone())
                state = optim.state[parameter]
                for key in ("exp_avg", "exp_avg_sq", "momentum_buffer", "square_avg", "grad_avg"):
                    if f"{key}.{name}" in expected:
                        # Before the first update PyTorch has no state; intellect's starts at zero.
                        value = state[key] if key in state else torch.zeros_like(parameter)
                        expected[f"{key}.{name}"].append(value.detach().clone())
            if "step" in expected:
                state = optim.state[parameters[0]]
                expected["step"].append(state["step"].float().clone() if "step" in state else torch.tensor(0.0))
    # A clipping case must exercise both outcomes, or it does not check the scale.
    updates = calls // accumulation
    if config["max_grad_norm"] is not None and not 0 < clipped < updates:
        raise ValueError(f"clipping engaged on {clipped} of {updates} updates; pick a max_grad_norm that splits them")
    return {name: torch.stack(values) for name, values in expected.items()}


def compare(torch, meta, directory, rtol, atol, loss_atol):
    """Per-step maxima over all series: absolute error, relative error, and bar usage."""
    expected = reference(torch, meta, directory)
    per_step = [{"abs": 0.0, "rel": 0.0, "bar": 0.0, "worst": ""} for _ in range(meta["calls"])]
    for series in meta["series"]:
        name, shape = series["name"], series["shape"]
        actual = read(torch, directory, name, [series["rows"], *shape])
        reference_rows = expected[name]
        if actual.shape != reference_rows.shape:
            raise ValueError(f"{name}: shape {list(actual.shape)} versus PyTorch {list(reference_rows.shape)}")
        if not torch.isfinite(actual).all():
            raise ValueError(f"{name}: nonfinite intellect values")
        error = (actual.double() - reference_rows.double()).abs()
        magnitude = reference_rows.double().abs()
        # atol is relative to a series of magnitude at most 1. RMSprop's momentum
        # buffers sum normalized steps near 10, whose float32 spacing alone exceeds it.
        tolerance = loss_atol if name == "loss" else atol * max(1.0, magnitude.max().item())
        for step in range(meta["calls"]):
            e, m = error[step].reshape(-1), magnitude[step].reshape(-1)
            row = per_step[step]
            bar = (e / (tolerance + rtol * m)).max().item()
            row["abs"] = max(row["abs"], e.max().item())
            # Below atol / rtol an element is governed by atol, so relative error is not reported.
            significant = m > atol / rtol
            if significant.any():
                row["rel"] = max(row["rel"], (e[significant] / m[significant]).max().item())
            if bar > row["bar"]:
                row["bar"], row["worst"] = bar, name
    return per_step


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="optimizer_trajectory_tests executable")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cc", help="C compiler for CPU runs")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--require", action="store_true", help="fail instead of skipping without CUDA")
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--rtol", type=float, default=RTOL)
    parser.add_argument("--atol", type=float, default=ATOL)
    parser.add_argument("--loss-atol", type=float, default=LOSS_ATOL)
    args = parser.parse_args(argv)
    try:
        import torch
    except ImportError as error:
        print(f"PyTorch unavailable, skipping: {error}")
        return 77
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 3):
        print(f"skipped: torch {torch.__version__} is older than 2.3, the first whose SGD takes fused=False")
        return 77
    configure(torch)
    cases = json.loads(subprocess.run([str(args.exe), "--list"], capture_output=True, text=True,
                                      check=True, timeout=60).stdout)
    if args.cases:
        cases = [case for case in cases if case["name"] in args.cases]
    device = "cuda" if args.cuda else "cpu"
    shutil.rmtree(args.work_dir, ignore_errors=True)
    print(f"float32 torch {torch.__version__} versus intellect {device}; bar rtol {args.rtol:g}, "
          f"atol {args.atol:g} (loss atol {args.loss_atol:g}); host checkpoint before call 7, then the other path")
    failures = 0
    for case in cases:
        for path in ("host", "resident"):
            directory = args.work_dir / device / path / case["name"]
            command = [str(args.exe), "--trajectory", case["name"], "--path", path, "--out", str(directory)]
            command += ["--cuda"] if args.cuda else ["--work-root", str(args.work_dir / "native"), "--cc", args.cc]
            if args.require:
                command.append("--require")
            result = subprocess.run(command, capture_output=True, text=True, timeout=600)
            if result.returncode == 77:
                print(f"CUDA unavailable: {result.stdout.strip()}")
                return 77
            label = f"{device} {path:8} {case['name']}"
            try:
                if result.returncode:
                    raise RuntimeError(f"worker exited {result.returncode}: {result.stderr.strip()}")
                per_step = compare(torch, json.loads(result.stdout), directory, args.rtol, args.atol,
                                   args.loss_atol)
            except Exception as error:
                failures += 1
                print(f"{label}: FAIL {type(error).__name__}: {error}")
                continue
            worst = max(per_step, key=lambda row: row["bar"])
            failed = worst["bar"] > 1
            failures += failed
            print(f"{label}: {'FAIL' if failed else 'ok'}; max abs {max(r['abs'] for r in per_step):.2e}, "
                  f"max rel {max(r['rel'] for r in per_step):.2e}, bar used {worst['bar']:.3f} ({worst['worst']})")
            print("  per-step max abs: " + " ".join(f"{row['abs']:.1e}" for row in per_step))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
