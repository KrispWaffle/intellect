#!/usr/bin/env python3
"""Check nn::Dropout against float32 PyTorch, given the masks intellect drew.

Exits 77 when torch or safetensors is missing. PyTorch's dropout multiplies x by
noise that is 0 or 1 / (1 - p), so this first checks that F.dropout drops a
fraction near p and scales survivors by exactly the value intellect's masks
hold. The intellect worker runs Sequential{Linear(4, 8), relu, Dropout(p),
Linear(8, 3)}: one training-mode forward with its gradients, SGD steps on the
host and in a resident session, and an eval() forward, saving every mask it
used. PyTorch loads the same parameters, multiplies by those masks where
nn.Dropout would draw its own, and must match logits, gradients, losses and
parameters within the tolerance of test_pytorch_state.py. In eval mode
PyTorch runs its own nn.Dropout.

MultiheadAttention drops attention weights: PyTorch's own module in training
mode must drop a fraction near p and keep weights times the same scale. Given
the weight mask intellect drew for MultiheadAttention(8, 2, p), a PyTorch
reference that multiplies its attention weights by that mask, and matches
PyTorch's module in eval mode, must reproduce intellect's output and gradients.
"""

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import sys

import test_pytorch_state as shared
from test_pytorch_state import compare, configure, float32, st, torch

P, LR, STEPS, ROWS = float32(0.3), float32(0.1), 4, 6
SAMPLES = 2 ** 20
# Hoeffding: P(|dropped - n p| >= t) <= 2 exp(-2 t^2 / n), which is 2e^-72 for
# t = 6144 and n = 2^20, so no seed fails.
DROPPED_BOUND = 6144
OUTPUTS = ["initial.model", "forward", "host", "host.model", "resident", "resident.model", "eval", "attention.model",
           "attention"]


def torch_scale(failures):
    """The survivor scale of F.dropout, after checking its fraction and that survivors are x * scale."""
    torch.manual_seed(0)
    ones = torch.nn.functional.dropout(torch.ones(SAMPLES), P, training=True)
    scales = torch.unique(ones[ones != 0])
    if scales.numel() != 1:
        failures.append(f"F.dropout(ones) keeps {scales.numel()} distinct values, not one scale")
        return None
    scale = scales[0]
    x = torch.rand(SAMPLES) + 0.5
    y = torch.nn.functional.dropout(x, P, training=True)
    kept = y != 0
    if not torch.equal(y[kept], x[kept] * scale):
        failures.append("F.dropout's survivors are not x * scale")
    for name, sample in (("ones", ones), ("x", y)):
        dropped = int((sample == 0).sum())
        if abs(dropped - SAMPLES * P) >= DROPPED_BOUND:
            failures.append(f"F.dropout({name}) drops {dropped} of {SAMPLES}, not about {SAMPLES * P:.0f}")
    print(f"F.dropout(p={P:.9g}) keeps survivors times {scale.item():.9g} and drops "
          f"{int((ones == 0).sum())} of {SAMPLES}")
    return scale


def attention_scale(scale, failures):
    """Check that nn.MultiheadAttention's training dropout drops a fraction near P
    and keeps scale times each weight. With zero query and key projections every
    weight is 1/64, and with identity value and output projections on identity
    input each output element is one dropped or kept weight."""
    embed = 64
    model = torch.nn.MultiheadAttention(embed, 4, dropout=P)
    with torch.no_grad():
        model.in_proj_weight.zero_()
        model.in_proj_weight[2 * embed:] = torch.eye(embed)
        model.in_proj_bias.zero_()
        model.out_proj.weight.copy_(torch.eye(embed))
        model.out_proj.bias.zero_()
        x = torch.eye(embed).unsqueeze(1).expand(embed, SAMPLES // embed ** 2, embed)
        y = model(x, x, x, need_weights=False)[0]
    kept = torch.unique(y[y != 0]) * embed
    dropped = int((y == 0).sum())
    if kept.numel() != 1 or not torch.equal(kept[0], scale):
        failures.append(f"MultiheadAttention keeps weights times {kept.tolist()}, not F.dropout's {scale.item():.9g}")
    if abs(dropped - SAMPLES * P) >= DROPPED_BOUND:
        failures.append(f"MultiheadAttention drops {dropped} of {SAMPLES} weights, not about {SAMPLES * P:.0f}")
    print(f"nn.MultiheadAttention(dropout={P:.9g}) drops {dropped} of {SAMPLES} weights and keeps the rest "
          f"times {kept.tolist()}")


def attention_reference(model, x, noise):
    """model(x, x, x) on [L, N, E] input, with the attention weights times noise
    where nn.MultiheadAttention would draw its own dropout."""
    length, batch, embed = x.shape
    head = embed // model.num_heads

    def heads(t):
        return t.reshape(length, batch, model.num_heads, head).permute(1, 2, 0, 3)

    q, k, v = map(heads, torch.nn.functional.linear(x, model.in_proj_weight, model.in_proj_bias).chunk(3, -1))
    weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(head), -1) * noise
    return model.out_proj((weights @ v).permute(2, 0, 1, 3).reshape(length, batch, embed))


def check_attention(out, x, upstream, report):
    """Returns the number of tensors it compares: the reference against PyTorch's
    module, then intellect's output and its input and parameter gradients."""
    model = torch.nn.MultiheadAttention(8, 2, dropout=P)
    model.load_state_dict(out["attention.model"], strict=True)
    mask = out["attention"]["mask"]
    with torch.no_grad():
        compare("attention reference", {"output": attention_reference(model, x, torch.ones_like(mask))},
                {"output": model.eval()(x, x, x, need_weights=False)[0]}, report)

    def masked_result(dtype):
        reference = torch.nn.MultiheadAttention(8, 2, dropout=P).to(dtype)
        reference.load_state_dict(out["attention.model"], strict=True)
        inputs = x.detach().to(dtype).requires_grad_(True)
        y = attention_reference(reference, inputs, mask.to(dtype))
        (y * upstream.to(dtype)).sum().backward()
        result = {"output": y.detach(), "grad.input": inputs.grad}
        result.update({f"grad.{name}": parameter.grad for name, parameter in reference.named_parameters()})
        return result

    # As in test_pytorch_modules.py, attention gradients may also miss by twice
    # float32 PyTorch's own distance from float64.
    expected, exact = masked_result(torch.float32), masked_result(torch.float64)
    slack = {key: 2 * (value.double() - exact[key]).abs().max().item() for key, value in expected.items()}
    compare("attention", {key: value for key, value in out["attention"].items() if key != "mask"}, expected, report,
            slack)
    return 3 + len(out["attention.model"])


def check_masks(label, masks, scale, failures):
    for i, mask in enumerate(masks):
        values = set(mask.unique().tolist())
        if values != {0.0, scale.item()}:
            failures.append(f"{label} mask {i} holds {sorted(values)}, not 0 and torch's {scale.item():.9g}")
        if i and torch.equal(mask, masks[i - 1]):
            failures.append(f"{label} mask {i} repeats mask {i - 1}")


def model_from(state):
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Dropout(P), torch.nn.Linear(8, 3))
    model.load_state_dict(state, strict=True)
    return model


def masked(model, x, mask):
    """model(x) in training mode with intellect's mask as nn.Dropout's noise."""
    return model[3](model[1](model[0](x)) * mask)


def run(args, scale):
    directory = args.work_dir
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    torch.manual_seed(1234)
    x = torch.randn(STEPS, ROWS, 4)
    y = torch.randint(0, 3, (STEPS, ROWS))
    st.save_file({"x": x, "y": y.float()}, directory / "batches.safetensors")
    attention_x, attention_upstream = torch.randn(5, 3, 8), torch.randn(5, 3, 8)
    st.save_file({"input": attention_x, "upstream": attention_upstream}, directory / "attention.in.safetensors")
    command = [str(args.exe), "--dropout-worker", str(directory), "--p", f"{P:.9g}", "--lr", f"{LR:.9g}",
               "--steps", str(STEPS), "--work-root", str(directory / "native"), "--cc", args.cc]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise RuntimeError(f"worker exited {result.returncode}: {result.stderr.strip()}")
    missing = [name for name in OUTPUTS if not (directory / f"{name}.safetensors").is_file()]
    if missing:
        raise RuntimeError(f"worker wrote no {', '.join(missing)}")
    out = {name: st.load_file(directory / f"{name}.safetensors") for name in OUTPUTS}

    report = {"failures": [], "tensors": 0, "abs": 0.0, "bar": 0.0, "worst": ""}
    initial = out["initial.model"]
    check_masks("forward", out["forward"]["mask"].unsqueeze(0), scale, report["failures"])

    model = model_from(initial)
    logits = masked(model, x[0], out["forward"]["mask"])
    torch.nn.functional.cross_entropy(logits, y[0]).backward()
    expected = {"logits": logits.detach()}
    expected.update({f"grad.{name}": parameter.grad for name, parameter in model.named_parameters()})
    compare("training forward", {key: value for key, value in out["forward"].items() if key != "mask"},
            expected, report)

    for path in ("host", "resident"):
        masks = out[path]["mask"]
        check_masks(path, masks, scale, report["failures"])
        model = model_from(initial)
        optim = torch.optim.SGD(model.parameters(), lr=LR, foreach=False)
        losses = []
        for step in range(STEPS):
            optim.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(masked(model, x[step], masks[step]), y[step])
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        compare(f"{path} losses", {"loss": out[path]["loss"]}, {"loss": torch.stack(losses)}, report)
        compare(f"{path} model", out[f"{path}.model"], model.state_dict(), report)

    model = model_from(initial).eval()
    compare("eval forward", out["eval"], {"logits": model(x[0]).detach()}, report)

    check_masks("attention", out["attention"]["mask"].unsqueeze(0), scale, report["failures"])
    attention_tensors = check_attention(out, attention_x, attention_upstream, report)

    parameters = len(initial)
    expected_tensors = 1 + parameters + 2 * (1 + parameters) + 1 + attention_tensors
    if report["tensors"] != expected_tensors:
        report["failures"].append(f"compared {report['tensors']} tensors, expected {expected_tensors}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="intellect_module_tests executable")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cc", required=True, help="C compiler for the native JIT")
    args = parser.parse_args(argv)
    if torch is None:
        print(f"PyTorch or safetensors unavailable, skipping: {shared.unavailable}")
        return 77
    configure()
    print(f"float32 torch {torch.__version__}")
    failures = []
    scale = torch_scale(failures)
    if scale is not None:
        attention_scale(scale, failures)
        try:
            report = run(args, scale)
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
        else:
            failures += report["failures"]
            print(f"{report['tensors']} tensors, max abs {report['abs']:.2e}, "
                  f"bar used {report['bar']:.3f} ({report['worst']})")
    for failure in failures:
        print(f"FAIL {failure}")
    if not failures:
        print("ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
