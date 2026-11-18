"""Compare intellect's SmolLM2 logits (from logits.cpp) with PyTorch on the same
bf16 checkpoint and the same tokens. PyTorch runs Hugging Face's Llama
(eager attention, transformers 4.42) written out in plain torch, twice:

  bf16  weights and activations in bfloat16, as LlamaForCausalLM runs with
        torch_dtype=torch.bfloat16: RMSNorm and softmax in float32, cast back.
  f32   the same bf16 weights widened to float32 and every step in float32.

intellect keeps the weights bf16 and computes in float32, so it should match
the f32 run to float32 rounding, and differ from the bf16 run by about as much
as PyTorch's own two runs differ from each other.

usage: compare.py MODEL_DIR LOGITS [LOGITS ...]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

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
    """Per position: the largest logit difference and whether the top token agrees."""
    worst = np.abs(a.astype(np.float64) - b).max(axis=1)
    agree = a.argmax(axis=1) == b.argmax(axis=1)
    return worst, agree


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    torch.set_num_threads(4)
    model = Path(sys.argv[1])
    config = json.loads((model / "config.json").read_text())
    weights = load_file(model / "model.safetensors")
    assert all(t.dtype == torch.bfloat16 for t in weights.values()), "the checkpoint is bf16"
    runs = [(path, *read_logits(path)) for path in sys.argv[2:]]
    ids = runs[0][1]
    assert all(r[1] == ids for r in runs), "every run decoded the same tokens"
    with torch.no_grad():
        f32 = llama(weights, config, ids, torch.float32)
        bf16 = llama(weights, config, ids, torch.bfloat16)

    scale = np.abs(f32).max()
    noise, noise_agree = distance(bf16, f32)
    print(f"{len(ids)} positions, vocabulary {f32.shape[1]}, largest |logit| {scale:.2f}")
    print(f"PyTorch bf16 vs PyTorch f32: max |diff| {noise.max():.4f}, {noise[1:].max():.4f} after the first "
          f"position (median {np.median(noise):.4f}), top token agrees at {noise_agree.sum()}/{len(ids)} positions")
    for path, _, logits in runs:
        assert np.isfinite(logits).all(), f"{path} has a non-finite logit"
        exact, exact_agree = distance(logits, f32)
        loose, loose_agree = distance(logits, bf16)
        print(f"{path}: vs PyTorch f32 max |diff| {exact.max():.6f}, top token {exact_agree.sum()}/{len(ids)}; "
              f"vs PyTorch bf16 max |diff| {loose.max():.4f}, {loose[1:].max():.4f} after the first position, top token {loose_agree.sum()}/{len(ids)}")
        # Tolerances, justified in README.md.
        assert exact.max() <= 1e-4 * scale, f"{path} is not PyTorch f32 to float32 rounding"
        assert exact_agree.all(), f"{path} picks another top token than PyTorch f32"
        assert (loose <= noise + 1e-4 * scale).all(), f"{path} is farther from PyTorch bf16 than bf16 rounding explains"


if __name__ == "__main__":
    main()
