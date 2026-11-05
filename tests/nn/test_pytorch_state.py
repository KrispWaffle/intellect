#!/usr/bin/env python3
"""Resume training across float32 PyTorch and intellect through safetensors files.

Exits 77 when torch or safetensors is missing. For each optimizer case, PyTorch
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
# The worker's --list must name exactly these, so a case it drops fails here.
CASES = {"sgd_momentum", "sgd_nesterov", "adam", "adamw"}
OUTPUTS = ["losses", "intellect.model", "intellect.optim", "continued.model", "continued.optim",
           "fresh.model", "fresh.optim"]


def float32(value):
    # The worker prints float32 hyperparameters with 9 digits; recover their exact values.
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


def flatten_optimizer(state_dict):
    """A torch.optim SGD, Adam or AdamW state_dict as intellect's flat keys."""
    (group,) = state_dict["param_groups"]
    if group.get("maximize") or group.get("amsgrad") or (
            group.get("decoupled_weight_decay") is False and group["weight_decay"]):
        raise ValueError("intellect has no maximize, amsgrad, or Adam L2 weight decay")
    names = ["lr", "betas", "eps", "weight_decay"] if "betas" in group else [
        "lr", "momentum", "dampening", "weight_decay", "nesterov"]
    flat = {f"param_groups.0.{name}": torch.tensor(group[name], dtype=torch.float32) for name in names}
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
        elif name == "nesterov":
            group[name] = bool(value)
        else:
            group[name] = value.item()
    return {"state": state, "param_groups": [group]}


def converter_rejects_unsupported_options():
    parameters = [torch.nn.Parameter(torch.zeros(1))]
    for unsupported in (torch.optim.Adam(parameters, weight_decay=0.1), torch.optim.Adam(parameters, amsgrad=True),
                        torch.optim.SGD(parameters, lr=0.1, maximize=True)):
        try:
            flatten_optimizer(unsupported.state_dict())
        except ValueError:
            continue
        return f"flatten_optimizer accepted {unsupported.state_dict()['param_groups'][0]}"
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
    raise ValueError(f"unknown optimizer: {config['optimizer']}")


class Trainer:
    """A torch model and optimizer, and the batches both sides train on."""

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
        return flatten_optimizer(self.optim.state_dict())


def compare(label, actual, expected, report):
    """Every key of both dicts within the bar; records each tensor's errors."""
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
        error = (a - e).abs()
        bar = (error / (ATOL + RTOL * e.abs())).max().item() if error.numel() else 0.0
        worst = error.max().item() if error.numel() else 0.0
        report["tensors"] += 1
        if bar > report["bar"]:
            report["bar"], report["worst"] = bar, name
        report["abs"] = max(report["abs"], worst)
        if bar > 1:
            report["failures"].append(f"{name}: max abs error {worst:.3e} uses {bar:.2f} of the bar")


def run_case(args, config):
    directory = args.work_dir / config["name"]
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    total = RESUME_AT + 2 * STEPS
    torch.manual_seed(1234)
    x = torch.randn(total, ROWS, 4)
    y = torch.randint(0, 3, (total, ROWS))
    st.save_file({"x": x, "y": y.float()}, directory / "batches.safetensors")

    reference = Trainer(config, 0, x, y)
    st.save_file(reference.model_state(), directory / "initial.model.safetensors")
    fresh_optim = reference.optim_state()
    if any(key.startswith("state.") for key in fresh_optim):
        raise RuntimeError("PyTorch saved optimizer state before its first step")
    st.save_file(fresh_optim, directory / "fresh.optim.safetensors")
    # The model and optimizer after every step count.
    states = {}
    losses = []
    for step in range(RESUME_AT + STEPS):
        losses.append(reference.train(step, step + 1))
        states[step + 1] = reference.model_state(), reference.optim_state()
    losses = torch.cat(losses)
    st.save_file(states[RESUME_AT][0], directory / "torch.model.safetensors")
    st.save_file(states[RESUME_AT][1], directory / "torch.optim.safetensors")

    command = [str(args.exe), "--pytorch-worker", config["name"], "--dir", str(directory),
               "--resume-at", str(RESUME_AT), "--steps", str(STEPS),
               "--work-root", str(args.work_dir / "native"), "--cc", args.cc]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise RuntimeError(f"worker exited {result.returncode}: {result.stderr.strip()}")
    # The directory was emptied before the inputs were written, so every
    # output present was written by this run.
    missing = [name for name in OUTPUTS if not (directory / f"{name}.safetensors").is_file()]
    if missing:
        raise RuntimeError(f"worker wrote no {', '.join(missing)}")
    out = {name: st.load_file(directory / f"{name}.safetensors") for name in OUTPUTS}

    report = {"failures": [], "tensors": 0, "abs": 0.0, "bar": 0.0, "worst": ""}
    final_model, final_optim = states[RESUME_AT + STEPS]
    if set(out["intellect.model"]) != set(reference.model.state_dict()):
        report["failures"].append("model keys differ from torch's state_dict()")
    if set(out["intellect.optim"]) != set(final_optim):
        report["failures"].append("optimizer keys differ from torch's flattened state_dict()")
    compare("torch->intellect loss", {"loss": out["losses"]["resume"]},
            {"loss": losses[RESUME_AT:]}, report)
    compare("torch->intellect model", out["intellect.model"], final_model, report)
    compare("torch->intellect optimizer", out["intellect.optim"], final_optim, report)
    compare("fresh loss", {"loss": out["losses"]["fresh"]}, {"loss": losses[:STEPS]}, report)
    compare("fresh model", out["fresh.model"], states[STEPS][0], report)
    compare("fresh optimizer", out["fresh.optim"], states[STEPS][1], report)

    resumed = Trainer(config, 1, x, y)
    resumed.model.load_state_dict(st.load_file(directory / "intellect.model.safetensors"), strict=True)
    resumed.optim.load_state_dict(unflatten_optimizer(out["intellect.optim"], resumed.optim))
    compare("intellect->torch loss", {"loss": resumed.train(RESUME_AT + STEPS, total)},
            {"loss": out["losses"]["continue"]}, report)
    compare("intellect->torch model", resumed.model_state(), out["continued.model"], report)
    compare("intellect->torch optimizer", resumed.optim_state(), out["continued.optim"], report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="intellect_module_tests executable")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cc", required=True, help="C compiler for the native JIT")
    args = parser.parse_args(argv)
    if torch is None:
        print(f"PyTorch or safetensors unavailable, skipping: {unavailable}")
        return 77
    configure()
    # docs/api.md says this test runs the converter it shows.
    docs = (Path(__file__).resolve().parents[2] / "docs" / "api.md").read_text()
    for function in (flatten_optimizer, unflatten_optimizer):
        if inspect.getsource(function) not in docs:
            print(f"FAIL: docs/api.md does not show the {function.__name__} this test runs")
            return 1
    accepted = converter_rejects_unsupported_options()
    if accepted:
        print(f"FAIL: {accepted}")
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
