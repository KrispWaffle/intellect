# SmolLM2 with bf16 weights against PyTorch

Card #142, the check #138 left open. intellect keeps SmolLM2-1.7B's bf16
weights and computes in float32. This folder compares its decode logits with
PyTorch on the same checkpoint and the same tokens, on the CPU, CUDA and
WebGPU.

| File | What |
|---|---|
| `logits.cpp` | loads the checkpoint with its bf16 weights kept, runs a 21-token chat prompt one token at a time through SmolLM2's cached decode step (`examples/webgpu/smollm.hpp`, resident `jit()`), decodes 40 greedy tokens, and writes the token ids and every position's logits |
| `compare.py` | runs Hugging Face's Llama in plain PyTorch on the same tokens twice, at bf16 and at float32, and checks each intellect run against both |
| `results.txt` | its output for the three runs below |

```sh
intellect benchmarks/2026-11-18-smollm2-bf16-pytorch/logits.cpp MODEL_DIR cpu.logits --cpu
intellect benchmarks/2026-11-18-smollm2-bf16-pytorch/logits.cpp MODEL_DIR cuda.logits --cuda
intellect benchmarks/2026-11-18-smollm2-bf16-pytorch/logits.cpp MODEL_DIR webgpu.logits --webgpu
python benchmarks/2026-11-18-smollm2-bf16-pytorch/compare.py MODEL_DIR cpu.logits cuda.logits webgpu.logits
```

Run on anja: Ryzen 7 7800X3D, GCC 15.2.0, RTX 5070 (driver 595.99.02, Dawn
on Vulkan), debug build of the library (kernels compile the same either way),
PyTorch 2.15.0 on the CPU, SmolLM2-1.7B-Instruct.

## The two PyTorch runs

- **bf16** follows the eager path of transformers 4.42's LlamaForCausalLM
  loaded with `torch_dtype=torch.bfloat16`, written out in plain torch since
  transformers is not installed here: weights and activations are bfloat16,
  RMSNorm and softmax compute in float32 and cast back. This is
  "PyTorch at bf16", what a user of the checkpoint gets.
- **f32** is the same code with the bf16 weights widened to float32 and every
  step in float32. It is the computation intellect claims to do.

## Results

Over 61 positions, logits up to 47.97 in magnitude:

| Run | Largest difference from PyTorch f32 | from PyTorch bf16 | Top token, against either |
|---|---|---|---|
| intellect CPU | 0.00085 | 13.82; 0.60 after the first position | 61/61 |
| intellect CUDA | 0.00049 | 13.82; 0.60 after the first position | 61/61 |
| intellect WebGPU | 0.00071 | 13.82; 0.60 after the first position | 61/61 |
| PyTorch bf16 | 13.82; 0.60 after the first position | | 61/61 |

All three devices decoded the same 40 tokens. The first position is the lone
`<|im_start|>` token, whose hidden state is far larger than the others', so
bf16's relative rounding moves its logits by up to 13.8. From the second
position on, PyTorch's bf16 run moves the logits by 0.13 to 0.60 (median
0.31), and intellect's CPU run differs from PyTorch f32 by at most 0.00013.

## Tolerances

`compare.py` fails a run unless all three hold:

1. **Within 1e-4 of the largest logit of PyTorch f32**, 0.0048 here. Both
   compute the same float32 model and differ only in the order of float32
   additions: sums over up to 8192 terms in each of 24 layers, and on WebGPU
   whatever the shader compiler fuses. The measured worst case is 1.8e-5 of
   the largest logit, so the bound leaves five times that, and it stays more
   than 25 times below the 0.13 that bf16 activations moved any position.
2. **The same top token as PyTorch f32 at every position.** The smallest gap
   between PyTorch f32's top two logits was 0.020, four times the bound above.
3. **No farther from PyTorch bf16 than PyTorch bf16 is from PyTorch f32, plus
   the bound in 1, at every position.** bf16 activations round each value to
   8 significant bits, so PyTorch's bf16 run is the reference that carries the
   noise, and its distance from float32 is the tolerance it earns. intellect
   does not compute at bf16, so it cannot be held closer to that run than the
   run is to exact float32 arithmetic on the same weights.

Feeding PyTorch's bf16 logits to `compare.py` as if intellect wrote them
fails check 1, as it should.
