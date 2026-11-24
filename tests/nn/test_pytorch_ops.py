"""Cross-check intellect ops and their gradients against PyTorch in float64.

Runs intellect_pytorch_cases, which prints each case's inputs, forward values,
input gradients and jvp along fixed tangents, recomputes them with the PyTorch
reference in OPS, and fails when an error exceeds that op's tolerance. Errors are
|intellect - torch| / max(1, |torch|), the nn_tests convention. NaN must match
NaN and infinities must match exactly, or the error is infinite. Exits 77 when
PyTorch cannot be imported. Before torch 2.14 the clamp cases are skipped, since
PyTorch gave clamp a gradient of 1 at a bound. To add an op, add a case to pytorch_cases.cpp and
its reference here; a case without a reference, or a reference without a case,
fails.
"""

import argparse
import json
import math
import struct
import subprocess
import sys
from typing import Callable, NamedTuple

try:
    import torch
    import torch.nn.functional as F
except ImportError as error:
    print(f"skipped: PyTorch is not importable ({error})")
    sys.exit(77)
CLAMP_GRADIENT_CASES = (
    {"clamp", "clamp_zero_bound", "clamp_infinite_gradient"}
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 14) else set())


def take(table, ids, axis):
    rows = torch.index_select(table, axis, ids.reshape(-1).long())
    return rows.reshape(table.shape[:axis] + ids.shape + table.shape[axis + 1:])


def put(table, ids, values, axis, add):
    axis %= table.dim()
    index = ids.reshape(-1).long()
    source = values.reshape(table.shape[:axis] + index.shape + table.shape[axis + 1:])
    return (torch.index_add if add else torch.index_copy)(table, axis, index, source)


class Op(NamedTuple):
    reference: Callable
    forward_tolerance: float
    gradient_tolerance: float


FLOAT32_ULP_AT_1 = 2.0 ** -23


def math_library(reference, ulps=4):
    return Op(reference, forward_tolerance=ulps * FLOAT32_ULP_AT_1,
              gradient_tolerance=ulps * FLOAT32_ULP_AT_1)


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def leaky_relu(negative_slope):
    # PyTorch's float32 kernel rounds the slope to float32.
    return Op(lambda x: torch.nn.functional.leaky_relu(x, float32(negative_slope)),
              forward_tolerance=FLOAT32_ULP_AT_1 / 2, gradient_tolerance=FLOAT32_ULP_AT_1 / 2)


FLOAT32_EPS = torch.finfo(torch.float32).eps


def norm(reference):
    return Op(reference, forward_tolerance=4 * FLOAT32_ULP_AT_1,
              gradient_tolerance=8 * FLOAT32_ULP_AT_1)


def constant_rows(reference):
    return Op(reference, forward_tolerance=4 * FLOAT32_ULP_AT_1,
              gradient_tolerance=FLOAT32_ULP_AT_1 / math.sqrt(1e-5))


def running_sum(reference):
    return Op(reference, forward_tolerance=8 * FLOAT32_ULP_AT_1,
              gradient_tolerance=8 * FLOAT32_ULP_AT_1)


def indexed_add(axis):
    return Op(lambda table, ids, values: put(table, ids, values, axis, True),
              forward_tolerance=4 * FLOAT32_ULP_AT_1, gradient_tolerance=0.0)


def convolution(reference):
    return Op(reference, forward_tolerance=4 * FLOAT32_ULP_AT_1,
              gradient_tolerance=8 * FLOAT32_ULP_AT_1)


def pooling(reference, forward_tolerance):
    return Op(reference, forward_tolerance=forward_tolerance,
              gradient_tolerance=2 * FLOAT32_ULP_AT_1)


def loss(reference):
    return Op(reference, forward_tolerance=4 * FLOAT32_ULP_AT_1,
              gradient_tolerance=4 * FLOAT32_ULP_AT_1)


OPS = {
    "argmax": Op(lambda x: torch.argmax(x, 1), forward_tolerance=0.0, gradient_tolerance=0.0),
    "argmin": Op(lambda x: torch.argmin(x, -1), forward_tolerance=0.0, gradient_tolerance=0.0),
    "argmax_axis0_keepdims": Op(lambda x: torch.argmax(x, 0, keepdim=True),
                                forward_tolerance=0.0, gradient_tolerance=0.0),
    "cumsum": running_sum(lambda x: torch.cumsum(x, 1)),
    "cumsum_axis0": running_sum(lambda x: torch.cumsum(x, 0)),
    "cumsum_edges": running_sum(lambda x: torch.cumsum(x, -1)),
    "gather": Op(lambda table, ids: take(table, ids, 0),
                 forward_tolerance=0.0, gradient_tolerance=1e-7),
    "gather_middle_axis": Op(lambda table, ids: take(table, ids, 1),
                             forward_tolerance=0.0, gradient_tolerance=1e-7),
    "scatter": Op(lambda table, ids, values: put(table, ids, values, 0, False),
                  forward_tolerance=0.0, gradient_tolerance=0.0),
    "scatter_middle_axis": Op(lambda table, ids, values: put(table, ids, values, 1, False),
                              forward_tolerance=0.0, gradient_tolerance=0.0),
    "scatter_add": indexed_add(0),
    "scatter_add_last_axis": indexed_add(-1),
    "softmax": math_library(lambda x: torch.softmax(x, -1)),
    "softmax_middle_axis": math_library(lambda x: torch.softmax(x, 1)),
    "softmax_edges": math_library(lambda x: torch.softmax(x, -1)),
    "softmax_empty_axis": math_library(lambda x: torch.softmax(x, -1)),
    "log_softmax": math_library(lambda x: torch.log_softmax(x, -1)),
    "log_softmax_axis0": math_library(lambda x: torch.log_softmax(x, 0)),
    "log_softmax_edges": math_library(lambda x: torch.log_softmax(x, -1)),
    "logsumexp": math_library(lambda x: torch.logsumexp(x, -1)),
    "logsumexp_axis0_keepdims": math_library(lambda x: torch.logsumexp(x, 0, keepdim=True)),
    "logsumexp_edges": math_library(lambda x: torch.logsumexp(x, -1)),
    "logsumexp_empty_axis": math_library(lambda x: torch.logsumexp(x, -1)),
    "abs": Op(torch.abs, forward_tolerance=0.0, gradient_tolerance=0.0),
    "clamp": Op(lambda x: torch.clamp(x, -0.5, 1.0), forward_tolerance=0.0,
                gradient_tolerance=0.0),
    "clamp_zero_bound": Op(lambda x: torch.clamp(x, 0.0, 1.0), forward_tolerance=0.0,
                           gradient_tolerance=0.0),
    "relu_infinite_gradient": math_library(lambda x: torch.sqrt(torch.relu(x))),
    "clamp_infinite_gradient": math_library(lambda x: torch.sqrt(1 - torch.clamp(x, 0.0, 1.0))),
    "maximum": Op(torch.maximum, forward_tolerance=0.0, gradient_tolerance=0.0),
    "minimum": Op(torch.minimum, forward_tolerance=0.0, gradient_tolerance=0.0),
    "maximum_broadcast": running_sum(torch.maximum),
    "tanh": math_library(torch.tanh, ulps=1),
    "erf": math_library(torch.erf, ulps=1),
    "pow": math_library(torch.pow),
    "pow_scalar": math_library(lambda x: torch.pow(x, 3.0)),
    "pow_zero_exponent": Op(lambda x: torch.pow(x, 0.0), forward_tolerance=0.0, gradient_tolerance=0.0),
    "sin": math_library(torch.sin, ulps=1),
    "cos": math_library(torch.cos, ulps=1),
    "sigmoid": math_library(torch.sigmoid, ulps=2),
    "silu": math_library(torch.nn.functional.silu),
    "gelu_tanh": math_library(lambda x: torch.nn.functional.gelu(x, approximate="tanh")),
    "gelu": math_library(torch.nn.functional.gelu),
    "leaky_relu": leaky_relu(0.01),
    "leaky_relu_zero_slope": leaky_relu(0.0),
    "layer_norm": norm(lambda x, w, b: F.layer_norm(x, [8], w, b)),
    "layer_norm_two_axes_eps": norm(lambda x, w, b: F.layer_norm(x, [3, 4], w, b, 1e-3)),
    "layer_norm_edges": norm(lambda x, w, b: F.layer_norm(x, [4], w, b)),
    "layer_norm_constant_rows": constant_rows(lambda x, w, b: F.layer_norm(x, [7], w, b)),
    "layer_norm_constant_edges": constant_rows(lambda x, w, b: F.layer_norm(x, [4], w, b)),
    "layer_norm_single": norm(lambda x, w, b: F.layer_norm(x.reshape(16, 1), [1], w, b)),
    "layer_norm_plain": norm(lambda x: F.layer_norm(x, [5])),
    "layer_norm_empty_batch": norm(lambda x, w, b: F.layer_norm(x, [4], w, b)),
    "rms_norm": norm(lambda x, w: F.rms_norm(x, [8], w, FLOAT32_EPS)),
    "rms_norm_two_axes_eps": norm(lambda x, w: F.rms_norm(x, [3, 4], w, 1e-3)),
    "rms_norm_edges": norm(lambda x, w: F.rms_norm(x, [4], w, FLOAT32_EPS)),
    "rms_norm_constant_edges": norm(lambda x, w: F.rms_norm(x, [4], w, FLOAT32_EPS)),
    "rms_norm_single": norm(lambda x, w: F.rms_norm(x.reshape(16, 1), [1], w, FLOAT32_EPS)),
    "rms_norm_plain": norm(lambda x: F.rms_norm(x, [5], eps=FLOAT32_EPS)),
    "dropout_p1": Op(lambda x: torch.nn.functional.dropout(x, 1.0), forward_tolerance=0.0,
                     gradient_tolerance=0.0),
    "dropout_p0": Op(lambda x: torch.nn.functional.dropout(x, 0.0), forward_tolerance=0.0,
                     gradient_tolerance=0.0),
    "dropout_eval": Op(lambda x: torch.nn.functional.dropout(x, 0.5, training=False),
                       forward_tolerance=0.0, gradient_tolerance=0.0),
    "slice": Op(lambda x: x[:, 1:6:2], forward_tolerance=0.0, gradient_tolerance=0.0),
    "slice_negative": Op(lambda x: x[-6:-1:3], forward_tolerance=0.0, gradient_tolerance=0.0),
    "pad": Op(lambda x: F.pad(x, (2, 1, 1, 0), value=1.5), forward_tolerance=0.0,
              gradient_tolerance=0.0),
    "concat": Op(lambda a, b: torch.cat([a, b], 1), forward_tolerance=0.0, gradient_tolerance=0.0),
    "stack": Op(lambda a, b: torch.stack([a, b], 1), forward_tolerance=0.0, gradient_tolerance=0.0),
    "split": Op(lambda x: torch.cat(torch.split(x, 3, 1)[::-1], 1), forward_tolerance=0.0,
                gradient_tolerance=0.0),
    "conv2d": convolution(lambda x, w, b: F.conv2d(x, w, b, padding=1)),
    "conv2d_stride_dilation_groups": convolution(
        lambda x, w: F.conv2d(x, w, stride=(2, 3), padding=(1, 2), dilation=(2, 1), groups=2)),
    "conv2d_depthwise": convolution(lambda x, w, b: F.conv2d(x, w, b, stride=2, padding=1, groups=3)),
    "max_pool2d": pooling(lambda x: F.max_pool2d(x, 3, 2, 1), 0.0),
    "max_pool2d_ceil_dilation": pooling(
        lambda x: F.max_pool2d(x, (3, 2), (2, 1), 1, (1, 2), ceil_mode=True), 0.0),
    "max_pool2d_ties": pooling(lambda x: F.max_pool2d(x, 2, 1), 0.0),
    "avg_pool2d": pooling(lambda x: F.avg_pool2d(x, 2), 2 * FLOAT32_ULP_AT_1),
    "avg_pool2d_ceil_exclude_pad": pooling(
        lambda x: F.avg_pool2d(x, 3, 2, 1, ceil_mode=True, count_include_pad=False), 2 * FLOAT32_ULP_AT_1),
    "avg_pool2d_ceil_include_pad": pooling(
        lambda x: F.avg_pool2d(x, (3, 2), 2, (1, 0), ceil_mode=True), 2 * FLOAT32_ULP_AT_1),
    "mse_loss": loss(F.mse_loss),
    "mse_loss_sum": loss(lambda x, t: F.mse_loss(x, t, reduction="sum")),
    "mse_loss_none": loss(lambda x, t: F.mse_loss(x, t, reduction="none")),
    "mse_loss_empty": loss(F.mse_loss),
    "l1_loss": loss(F.l1_loss),
    "l1_loss_none": loss(lambda x, t: F.l1_loss(x, t, reduction="none")),
    "huber_loss": loss(F.huber_loss),
    "huber_loss_delta": loss(lambda x, t: F.huber_loss(x, t, reduction="sum", delta=0.5)),
    "binary_cross_entropy_with_logits": loss(F.binary_cross_entropy_with_logits),
    "binary_cross_entropy_with_logits_none": loss(
        lambda x, t: F.binary_cross_entropy_with_logits(x, t, reduction="none")),
    "cross_entropy": loss(lambda x, t: F.cross_entropy(x, torch.softmax(t, 1))),
    "cross_entropy_label_smoothing": loss(
        lambda x, t: F.cross_entropy(x, t, reduction="sum", label_smoothing=0.2)),
    "cross_entropy_none": loss(
        lambda x, t: F.cross_entropy(x, t, reduction="none", label_smoothing=0.1)),
    "nll_loss": loss(lambda x, labels: F.nll_loss(x, labels.long())),
    "nll_loss_ignore_index": loss(lambda x, labels: F.nll_loss(x, labels.long(), ignore_index=1)),
    "nll_loss_none_ignore_index": loss(
        lambda x, labels: F.nll_loss(x, labels.long(), reduction="none", ignore_index=-100)),
    "sparse_categorical_crossentropy": loss(lambda x, labels: F.cross_entropy(x, labels.long())),
    "sparse_categorical_crossentropy_sum": loss(
        lambda x, labels: F.cross_entropy(x, labels.long(), reduction="sum")),
    "sparse_categorical_crossentropy_ignore_index": loss(
        lambda x, labels: F.cross_entropy(x, labels.long(), ignore_index=-100)),
    "sparse_categorical_crossentropy_none": loss(
        lambda x, labels: F.cross_entropy(x, labels.long(), reduction="none")),
}


def max_error(got, want):
    got = torch.tensor(got, dtype=torch.float64).reshape(want.shape)
    special = ~torch.isfinite(want)
    same = torch.where(torch.isnan(want), torch.isnan(got), got == want)
    if not bool(same[special].all()) or not bool(torch.isfinite(got[~special]).all()):
        return math.inf
    finite = ~special
    if not bool(finite.any()):
        return 0.0
    return ((got - want).abs()[finite] / want.abs()[finite].clamp(min=1.0)).max().item()


# Cases whose jvp is checked against torch.func.jvp, PyTorch's forward mode,
# instead of torch.autograd.functional.jvp, which differentiates the vjp with
# respect to its cotangent as jvp() does, and why.
FORWARD_MODE_JVP = {
    # x^0 at x = 0: PyTorch's base gradient masks y == 0 after multiplying by
    # y x^(y-1) = NaN, so differentiating it masks first and gives NaN. jvp()
    # masks the factor too and gives forward mode's 0.
    "pow",
    # The mean of no elements: forward mode and jvp() give NaN, the mean of no
    # tangents; functional.jvp gives 0.
    "mse_loss_empty",
}


def jvp_tolerance(op, differentiable):
    adding_terms = FLOAT32_ULP_AT_1 / 2 if differentiable > 1 else 0.0
    return max(op.forward_tolerance, op.gradient_tolerance, adding_terms)


def reference_jvp(name, reference, inputs, tangents):
    wanted = [i for i, x in enumerate(inputs) if x.requires_grad]
    fixed = [x.detach() for x in inputs]

    def moved(*values):
        args = list(fixed)
        for i, value in zip(wanted, values):
            args[i] = value
        return reference(*args)

    if not wanted:
        return torch.zeros_like(reference(*fixed))
    primals = tuple(fixed[i] for i in wanted)
    if name in FORWARD_MODE_JVP:
        return torch.func.jvp(moved, primals, tuple(tangents))[1]
    return torch.autograd.functional.jvp(moved, primals, tuple(tangents))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, help="intellect_pytorch_cases executable")
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--cc")
    args = parser.parse_args()
    command = [args.cases, "--work-root", args.work_root]
    if args.cc:
        command += ["--cc", args.cc]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout + result.stderr)
        return 1
    cases = json.loads(result.stdout)["cases"]
    names = [case["name"] for case in cases]
    failures = [f"{name}: no PyTorch reference" for name in names if name not in OPS]
    failures += [f"{name}: no intellect case" for name in OPS if name not in names]
    print(f"torch {torch.__version__}, float64 references")
    for case in cases:
        if case["name"] not in OPS:
            continue
        if case["name"] in CLAMP_GRADIENT_CASES:
            print(f"{case['name']}: skipped, torch {torch.__version__} gives clamp a gradient of 1 at a bound")
            continue
        reference, forward_tolerance, gradient_tolerance = OPS[case["name"]]
        inputs = [torch.tensor(i["values"], dtype=torch.float64).reshape(i["shape"])
                  .requires_grad_(i["differentiable"]) for i in case["inputs"]]
        out = reference(*inputs)
        forward = max_error(case["forward"], out.detach())
        upstream = torch.tensor(case["upstream"], dtype=torch.float64).reshape(out.shape)
        if out.requires_grad:
            (out * upstream).sum().backward()
        wanted = [x for x in inputs if x.requires_grad]
        if len(wanted) != len(case["gradients"]):
            failures.append(f"{case['name']}: {len(case['gradients'])} gradients for "
                            f"{len(wanted)} differentiable inputs")
            continue
        gradient = max((max_error(g, x.grad) for g, x in zip(case["gradients"], wanted)),
                       default=0.0)
        tangents = [torch.tensor(t, dtype=torch.float64).reshape(x.shape)
                    for t, x in zip(case["tangents"], wanted)]
        jvp = max_error(case["jvp"], reference_jvp(case["name"], reference, inputs, tangents)
                        .reshape(out.shape))
        jvp_allowed = jvp_tolerance(OPS[case["name"]], len(wanted))
        print(f"{case['name']}: forward max error {forward:.3g} (tolerance "
              f"{forward_tolerance:g}), gradient max error {gradient:.3g} (tolerance "
              f"{gradient_tolerance:g}), jvp max error {jvp:.3g} (tolerance {jvp_allowed:g})")
        if forward > forward_tolerance:
            failures.append(f"{case['name']}: forward error {forward:.3g}")
        if gradient > gradient_tolerance:
            failures.append(f"{case['name']}: gradient error {gradient:.3g}")
        if jvp > jvp_allowed:
            failures.append(f"{case['name']}: jvp error {jvp:.3g}")
    for failure in failures:
        print(f"FAIL {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
