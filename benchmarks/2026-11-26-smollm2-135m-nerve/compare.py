"""Compare SmolLM2's logits from logits.cpp on Nerve, CUDA and the CPU with
PyTorch on the same bf16 checkpoint and tokens, as
benchmarks/2026-11-18-smollm2-bf16-pytorch/compare.py does, and Nerve's with
CUDA's for the same path, which must be equal bit for bit: both run the same
CUDA source compiled with the same NVRTC options.

usage: compare.py MODEL_DIR POSITIONS DEVICE:PATH:LOGITS [...]

POSITIONS is how many positions every file must hold (the prompt's tokens and
the decoded ones), DEVICE is cpu, cuda or nerve and PATH cached or kernel. The
script fails unless every file holds POSITIONS finite rows of the checkpoint's
vocabulary, every run decoded the same tokens, each matches PyTorch f32 to
float32 rounding with the same top token everywhere, and each path given on
Nerve is also given on CUDA and equal to it.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

FLOAT32_ROUNDING_OF_LARGEST_LOGIT = 1e-4

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O")


def read_logits(path):
    data = Path(path).read_bytes()
    positions, vocab = struct.unpack_from("<ii", data)
    ids = list(struct.unpack_from(f"<{positions}i", data, 8))
    logits = np.frombuffer(data, dtype="<f4", offset=8 + 4 * positions).reshape(positions, vocab)
    return ids, logits


def llama(weights, config, ids, dtype):
    def w(name):
        return weights[name].to(dtype)

    width, heads, kv_heads = config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"]
    d, eps, n = width // heads, config["rms_norm_eps"], len(ids)

    def norm(x, name):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
        return w(name) * x32.to(dtype)

    inv_freq = 1.0 / (config["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d))
    angles = torch.arange(n).float()[:, None] * inv_freq[None, :]
    cos = torch.cat([angles, angles], -1).cos().to(dtype)
    sin = torch.cat([angles, angles], -1).sin().to(dtype)

    def rotate(x):
        half = torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)
        return x * cos + half * sin

    mask = torch.full((n, n), float("-inf")).triu(1)
    h = w("model.embed_tokens.weight")[torch.tensor(ids)]
    for layer in range(config["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        x = norm(h, p + "input_layernorm.weight")
        q = (x @ w(p + "self_attn.q_proj.weight").T).view(n, heads, d).transpose(0, 1)
        k = (x @ w(p + "self_attn.k_proj.weight").T).view(n, kv_heads, d).transpose(0, 1)
        v = (x @ w(p + "self_attn.v_proj.weight").T).view(n, kv_heads, d).transpose(0, 1)
        q, k = rotate(q), rotate(k)
        k = k.repeat_interleave(heads // kv_heads, 0)
        v = v.repeat_interleave(heads // kv_heads, 0)
        scores = (q @ k.transpose(1, 2)) * (d ** -0.5) + mask.to(dtype)
        attention = torch.softmax(scores, -1, dtype=torch.float32).to(dtype)
        o = (attention @ v).transpose(0, 1).reshape(n, width)
        h = h + o @ w(p + "self_attn.o_proj.weight").T
        x = norm(h, p + "post_attention_layernorm.weight")
        gate = torch.nn.functional.silu(x @ w(p + "mlp.gate_proj.weight").T)
        h = h + (gate * (x @ w(p + "mlp.up_proj.weight").T)) @ w(p + "mlp.down_proj.weight").T
    return (norm(h, "model.norm.weight") @ w("model.embed_tokens.weight").T).float().numpy()


def distance(a, b):
    worst = np.abs(a.astype(np.float64) - b).max(axis=1)
    agree = a.argmax(axis=1) == b.argmax(axis=1)
    return worst, agree


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    torch.set_num_threads(4)
    model = Path(sys.argv[1])
    positions = int(sys.argv[2])
    assert positions > 1, "compare at least two positions"
    config = json.loads((model / "config.json").read_text())
    weights = load_file(model / "model.safetensors")
    assert all(t.dtype == torch.bfloat16 for t in weights.values()), "the checkpoint is bf16"
    runs = {}
    for spec in sys.argv[3:]:
        device, path, file = spec.split(":", 2)
        assert device in ("cpu", "cuda", "nerve") and path in ("cached", "kernel"), f"unknown run {spec}"
        assert (device, path) not in runs, f"{device} {path} is given twice"
        ids, logits = read_logits(file)
        assert logits.shape == (positions, config["vocab_size"]), f"{file} holds {logits.shape}, not {positions} positions"
        assert np.isfinite(logits).all(), f"{file} has a non-finite logit"
        runs[device, path] = (file, ids, logits)
    nerve = [path for device, path in runs if device == "nerve"]
    assert nerve, "no Nerve run to compare"
    ids = next(iter(runs.values()))[1]
    assert all(r[1] == ids for r in runs.values()), "every run decoded the same tokens"
    with torch.no_grad():
        f32 = llama(weights, config, ids, torch.float32)
        bf16 = llama(weights, config, ids, torch.bfloat16)

    scale = np.abs(f32).max()
    noise, noise_agree = distance(bf16, f32)
    print(f"{len(ids)} positions, vocabulary {f32.shape[1]}, largest |logit| {scale:.2f}")
    print(f"PyTorch bf16 vs PyTorch f32: max |diff| {noise.max():.4f}, {noise[1:].max():.4f} after the first "
          f"position (median {np.median(noise):.4f}), top token agrees at {noise_agree.sum()}/{len(ids)} positions")
    compared = 0
    for (device, path), (file, _, logits) in sorted(runs.items()):
        exact, exact_agree = distance(logits, f32)
        loose, loose_agree = distance(logits, bf16)
        print(f"{device} {path} ({file}): vs PyTorch f32 max |diff| {exact.max():.6f}, top token {exact_agree.sum()}/{len(ids)}; "
              f"vs PyTorch bf16 max |diff| {loose.max():.4f}, {loose[1:].max():.4f} after the first position, top token {loose_agree.sum()}/{len(ids)}")
        assert exact.max() <= FLOAT32_ROUNDING_OF_LARGEST_LOGIT * scale, f"{file} is not PyTorch f32 to float32 rounding"
        assert exact_agree.all(), f"{file} picks another top token than PyTorch f32"
        compared += 1
    for path in nerve:
        assert ("cuda", path) in runs, f"Nerve's {path} run has no CUDA run to compare with"
        a, b = runs["nerve", path][2], runs["cuda", path][2]
        differ = int((a.view(np.uint32) != b.view(np.uint32)).sum())
        print(f"nerve {path} vs cuda {path}: {differ} of {a.size} logits differ in their bits")
        assert differ == 0, f"Nerve's {path} logits are not CUDA's bit for bit"
        compared += 1
    assert compared == len(runs) + len(nerve), "every run was compared"
    print(f"compared {len(runs)} runs with PyTorch and {len(nerve)} Nerve runs with CUDA")


if __name__ == "__main__":
    main()
