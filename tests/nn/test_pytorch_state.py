#!/usr/bin/env python3
"""Resume training across float32 PyTorch and intellect through safetensors files.

Exits 77 when torch or safetensors is missing, or torch is older than 2.3. For each optimizer case, PyTorch
trains torch.nn.Sequential(Linear(4, 8), ReLU(), Linear(8, 3)) and saves its
model and optimizer state; the intellect worker loads both (strict key sets),
continues, and saves its own, which a fresh PyTorch model and optimizer load
and continue from. Every model tensor, optimizer tensor and loss must agree
within the tolerance of test_pytorch_optimizers.py.
"""

import argparse
import inspect
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

try:
    import torch
    import safetensors.torch as st
except ImportError as error:
    torch = st = None
    unavailable = error

RTOL, ATOL = 1e-5, 5e-7
RESUME_AT, STEPS, ROWS = 3, 4, 6
CASES = {"sgd_momentum", "sgd_nesterov", "adam", "adamw", "rmsprop", "rmsprop_centered_momentum"}
OUTPUTS = ["losses", "intellect.model", "intellect.optim", "continued.model", "continued.optim",
           "fresh.model", "fresh.optim"]


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def configure():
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


def flatten_optimizer(optimizer):
    """A torch.optim SGD, Adam, AdamW or RMSprop's state_dict() as intellect's flat keys."""
    state_dict = optimizer.state_dict()
    (group,) = state_dict["param_groups"]
    # Only recent torch records decoupled_weight_decay in the group.
    decoupled = isinstance(optimizer, torch.optim.AdamW) or group.get("decoupled_weight_decay")
    if group.get("maximize") or group.get("amsgrad") or (
            "betas" in group and group["weight_decay"] and not decoupled):
        raise ValueError("intellect has no maximize, amsgrad, or Adam L2 weight decay")
    if "betas" in group:
        names = ["lr", "betas", "eps", "weight_decay"]
    elif "alpha" in group:
        names = ["lr", "alpha", "eps", "weight_decay", "momentum", "centered"]
    else:
        names = ["lr", "momentum", "dampening", "weight_decay", "nesterov"]
    flat = {f"param_groups.0.{name}": torch.tensor(group[name], dtype=torch.float32) for name in names + ["params"]}
    for index, state in state_dict["state"].items():
        for name, value in state.items():
            flat[f"state.{index}.{name}"] = torch.as_tensor(value, dtype=torch.float32).detach().clone()
    return flat


def unflatten_optimizer(flat, optimizer):
    """intellect's flat keys as a state_dict for optimizer.load_state_dict()."""
    template = optimizer.state_dict()
    (group,) = template["param_groups"]
    state = {}
    for key, value in flat.items():
        kind, index, name = key.split(".", 2)
        if kind == "state":
            state.setdefault(int(index), {})[name] = value
        elif name == "betas":
            group[name] = tuple(value.tolist())
        elif name in ("nesterov", "centered"):
            group[name] = bool(value)
        elif name == "params":
            group[name] = [int(index) for index in value.tolist()]
        else:
            group[name] = value.item()
    return {"state": state, "param_groups": [group]}


def converter_rejects_unsupported_options():
    parameters = [torch.nn.Parameter(torch.zeros(1))]

    def as_older_torch(optimizer):
        optimizer.param_groups[0].pop("decoupled_weight_decay", None)
        return optimizer

    for unsupported in (torch.optim.Adam(parameters, weight_decay=0.1),
                        as_older_torch(torch.optim.Adam(parameters, weight_decay=0.1)),
                        torch.optim.Adam(parameters, amsgrad=True), torch.optim.SGD(parameters, lr=0.1, maximize=True),
                        torch.optim.RMSprop(parameters, maximize=True)):
        try:
            flatten_optimizer(unsupported)
        except ValueError:
            continue
        return f"flatten_optimizer accepted {unsupported.state_dict()['param_groups'][0]}"
    for supported in (torch.optim.AdamW(parameters, weight_decay=0.1),
                      as_older_torch(torch.optim.AdamW(parameters, weight_decay=0.1)),
                      torch.optim.SGD(parameters, lr=0.1, weight_decay=0.1),
                      torch.optim.RMSprop(parameters, momentum=0.9, centered=True)):
        try:
            flatten_optimizer(supported)
        except ValueError as error:
            return f"flatten_optimizer rejected {supported.state_dict()['param_groups'][0]}: {error}"
    return None


def make_optimizer(config, parameters):
    if config["optimizer"] == "sgd":
        return torch.optim.SGD(parameters, lr=float32(config["lr"]), momentum=float32(config["momentum"]),
                               dampening=0, weight_decay=float32(config["weight_decay"]),
                               nesterov=config["nesterov"], foreach=False, fused=False)
    betas = (float32(config["b1"]), float32(config["b2"]))
    if config["optimizer"] == "adam":
        return torch.optim.Adam(parameters, lr=float32(config["lr"]), betas=betas, eps=float32(config["eps"]),
                                foreach=False, fused=False)
    if config["optimizer"] == "adamw":
        return torch.optim.AdamW(parameters, lr=float32(config["lr"]), betas=betas, eps=float32(config["eps"]),
                                 weight_decay=float32(config["weight_decay"]), foreach=False, fused=False)
    if config["optimizer"] == "rmsprop":
        # RMSprop has no fused implementation.
        return torch.optim.RMSprop(parameters, lr=float32(config["lr"]), alpha=float32(config["alpha"]),
                                   eps=float32(config["eps"]), weight_decay=float32(config["weight_decay"]),
                                   momentum=float32(config["momentum"]), centered=config["centered"],
                                   foreach=False)
    raise ValueError(f"unknown optimizer: {config['optimizer']}")


class Trainer:
    def __init__(self, config, seed, x, y):
        torch.manual_seed(seed)
        self.x, self.y = x, y
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
        self.optim = make_optimizer(config, self.model.parameters())

    def train(self, first, last):
        losses = []
        for step in range(first, last):
            self.optim.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(self.model(self.x[step]), self.y[step])
            loss.backward()
            self.optim.step()
            losses.append(loss.detach().clone())
        return torch.stack(losses)

    def model_state(self):
        return {key: value.detach().clone() for key, value in self.model.state_dict().items()}

    def optim_state(self):
        return flatten_optimizer(self.optim)


def new_report():
    return {"failures": [], "tensors": 0, "abs": 0.0, "bar": 0.0, "worst": ""}


def compare_rejects_nonfinite_references():
    for reference in (float("nan"), float("inf")):
        report = new_report()
        compare("check", {"t": torch.tensor([1.0])}, {"t": torch.tensor([reference])}, report)
        if not any(failure.startswith("check t:") for failure in report["failures"]):
            return f"compare accepted a PyTorch value of {reference} where intellect's is finite"
    return None


def compare(label, actual, expected, report, slack=None):
    """slack maps a key to absolute error allowed on top of the bar."""
    if set(actual) != set(expected):
        report["failures"].append(f"{label}: keys {sorted(set(actual) ^ set(expected))} are not in both")
        return
    for key in sorted(expected):
        a, e = actual[key].double(), expected[key].double()
        name = f"{label} {key}"
        if a.shape != e.shape:
            report["failures"].append(f"{name}: shape {list(a.shape)} versus PyTorch {list(e.shape)}")
            continue
        if not torch.isfinite(a).all():
            report["failures"].append(f"{name}: nonfinite intellect values")
            continue
        if not torch.isfinite(e).all():
            report["failures"].append(f"{name}: nonfinite PyTorch values")
            continue
        error = (a - e).abs()
        allowed = ATOL + (slack or {}).get(key, 0.0) + RTOL * e.abs()
        bar = (error / allowed).max().item() if error.numel() else 0.0
        worst = error.max().item() if error.numel() else 0.0
        report["tensors"] += 1
        if bar > report["bar"]:
            report["bar"], report["worst"] = bar, name
        report["abs"] = max(report["abs"], worst)
        if bar > 1:
            report["failures"].append(f"{name}: max abs error {worst:.3e} uses {bar:.2f} of the bar")


def magnitude_slack(expected):
    """compare() slack that multiplies atol by a tensor's largest magnitude above 1, as test_pytorch_optimizers.py does."""
    return {key: ATOL * (max(1.0, value.abs().max().item()) - 1.0) for key, value in expected.items() if value.numel()}


def run_case(args, config):
    directory = args.work_dir / config["name"]
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    total = RESUME_AT + 2 * STEPS
    torch.manual_seed(1234)
    x = torch.randn(total, ROWS, 4)
    y = torch.randint(0, 3, (total, ROWS))
    st.save_file({"x": x, "y": y}, directory / "batches.safetensors")

    reference = Trainer(config, 0, x, y)
    st.save_file(reference.model_state(), directory / "initial.model.safetensors")
    fresh_optim = reference.optim_state()
    if any(key.startswith("state.") for key in fresh_optim):
        raise RuntimeError("PyTorch saved optimizer state before its first step")
    st.save_file(fresh_optim, directory / "torch.fresh.optim.safetensors")
    states = {}
    losses = []
    for step in range(RESUME_AT + STEPS):
        losses.append(reference.train(step, step + 1))
        states[step + 1] = reference.model_state(), reference.optim_state()
    losses = torch.cat(losses)
    st.save_file(states[RESUME_AT][0], directory / "torch.model.safetensors")
    st.save_file(states[RESUME_AT][1], directory / "torch.optim.safetensors")

    for name in OUTPUTS:
        (directory / f"{name}.safetensors").unlink(missing_ok=True)
    command = [str(args.exe), "--pytorch-worker", config["name"], "--dir", str(directory),
               "--resume-at", str(RESUME_AT), "--steps", str(STEPS),
               "--work-root", str(args.work_dir / "native"), "--cc", args.cc]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise RuntimeError(f"worker exited {result.returncode}: {result.stderr.strip()}")
    missing = [name for name in OUTPUTS if not (directory / f"{name}.safetensors").is_file()]
    if missing:
        raise RuntimeError(f"worker wrote no {', '.join(missing)}")
    out = {name: st.load_file(directory / f"{name}.safetensors") for name in OUTPUTS}

    report = new_report()
    final_model, final_optim = states[RESUME_AT + STEPS]
    if set(out["intellect.model"]) != set(reference.model.state_dict()):
        report["failures"].append("model keys differ from torch's state_dict()")
    if set(out["intellect.optim"]) != set(final_optim):
        report["failures"].append("optimizer keys differ from torch's flattened state_dict()")
    compare("torch->intellect loss", {"loss": out["losses"]["resume"]},
            {"loss": losses[RESUME_AT:]}, report)
    compare("torch->intellect model", out["intellect.model"], final_model, report)
    compare("torch->intellect optimizer", out["intellect.optim"], final_optim, report, magnitude_slack(final_optim))
    compare("fresh loss", {"loss": out["losses"]["fresh"]}, {"loss": losses[:STEPS]}, report)
    compare("fresh model", out["fresh.model"], states[STEPS][0], report)
    compare("fresh optimizer", out["fresh.optim"], states[STEPS][1], report, magnitude_slack(states[STEPS][1]))

    resumed = Trainer(config, 1, x, y)
    resumed.model.load_state_dict(st.load_file(directory / "intellect.model.safetensors"), strict=True)
    resumed.optim.load_state_dict(unflatten_optimizer(out["intellect.optim"], resumed.optim))
    compare("intellect->torch loss", {"loss": resumed.train(RESUME_AT + STEPS, total)},
            {"loss": out["losses"]["continue"]}, report)
    compare("intellect->torch model", resumed.model_state(), out["continued.model"], report)
    compare("intellect->torch optimizer", resumed.optim_state(), out["continued.optim"], report,
            magnitude_slack(out["continued.optim"]))
    return report


def check_docs():
    docs = (Path(__file__).resolve().parents[2] / "docs" / "api.md").read_text(encoding="utf-8")
    for function in (flatten_optimizer, unflatten_optimizer):
        if inspect.getsource(function) not in docs:
            print(f"FAIL: docs/api.md does not show the {function.__name__} this test runs")
            return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="intellect_module_tests executable")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cc", required=True, help="C compiler for the native JIT")
    args = parser.parse_args(argv)
    if torch is None:
        print(f"PyTorch or safetensors unavailable, skipping: {unavailable}")
        return 77
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 3):
        print(f"skipped: torch {torch.__version__} is older than 2.3, the first whose SGD takes fused=False")
        return 77
    configure()
    if check_docs():
        return 1
    for problem in (converter_rejects_unsupported_options(), compare_rejects_nonfinite_references()):
        if problem:
            print(f"FAIL: {problem}")
            return 1
    cases = json.loads(subprocess.run([str(args.exe), "--list"], capture_output=True, text=True,
                                      check=True, timeout=60).stdout)
    if {case["name"] for case in cases} != CASES or len(cases) != len(CASES):
        print(f"FAIL: the worker lists {[case['name'] for case in cases]}, expected {sorted(CASES)}")
        return 1
    shutil.rmtree(args.work_dir, ignore_errors=True)
    print(f"float32 torch {torch.__version__}; bar rtol {RTOL:g}, atol {ATOL:g}; torch trains {RESUME_AT} "
          f"steps, intellect resumes for {STEPS}, then torch resumes from intellect for {STEPS}")
    failures = 0
    for config in cases:
        try:
            report = run_case(args, config)
        except Exception as error:
            failures += 1
            print(f"{config['name']}: FAIL {type(error).__name__}: {error}")
            continue
        failed = bool(report["failures"])
        failures += failed
        print(f"{config['name']}: {'FAIL' if failed else 'ok'}; {report['tensors']} tensors, "
              f"max abs {report['abs']:.2e}, bar used {report['bar']:.3f} ({report['worst']})")
        for failure in report["failures"]:
            print(f"  {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
