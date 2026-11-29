# The real SmolLM2-135M checkpoint on Nerve

Card #145, what #144 left open: Nerve had run SmolLM2-135M's 30-layer
kernel only on random weights, against CUDA. This folder runs the real
checkpoint, `HuggingFaceTB/SmolLM2-135M-Instruct` (bf16, 269 MB,
`model.safetensors` sha256 `5af571cb…68ab8c`), on Nerve, CUDA and the CPU,
and compares every run with PyTorch on the same tokens.

| File | What |
|---|---|
| `logits.cpp` | the 21-token chat prompt of `benchmarks/2026-11-18-smollm2-bf16-pytorch/logits.cpp`, then 40 greedy tokens, on `--cpu`, `--cuda` or `--nerve`; through the cached decode step (a resident `jit()` program, as `examples/webgpu/smollm.hpp`'s `Cached`) or with `--kernel` the whole 128-token context in one kernel per token (`Recompute`). Every position's logits are filled with NaN before the call that writes them, and the run fails if any is left. It prints the median time of a decoded token. |
| `compare.py` | `benchmarks/2026-11-18-smollm2-bf16-pytorch/compare.py`'s PyTorch reference and tolerances, given an inventory: the number of positions every file must hold and each file's device and path. It fails unless every run matches PyTorch f32 and each Nerve path is CUDA's bit for bit. |
| `rejects.sh` | feeds `compare.py` inputs that compare nothing or less than they should, and fails unless it rejects each |
| `run.sh` | two passes of the four GPU runs under the exclusive quiet lock and the GPU lock, then the CPU run and `compare.py` over all five |
| `rtx3060ti/` | `runs.txt`, `compare.txt` and `rejects.txt` from user1pc |
| `rtx5070/` | `runs.txt` and `compare.txt` from anja (RTX 5070, driver 595.99.02), at `e1a6a620` |

```sh
benchmarks/2026-11-26-smollm2-135m-nerve/run.sh build/release MODEL_DIR OUT
benchmarks/2026-11-26-smollm2-135m-nerve/rejects.sh MODEL_DIR OUT
```

`MODEL_DIR` holds the checkpoint's `model.safetensors`, `config.json`,
`vocab.json` and `merges.txt`. The logits files (12 MB each) stay in `OUT`
and are not committed.

## Conditions

Intel Core i7-12700, RTX 3060 Ti (driver 575.57.08), clang 18 for the source
runner, a release build of this branch, CUDA 12.9's NVRTC, PyTorch 2.15 on
the CPU. Load 0.6 to 0.7 during the passes, nothing else on the GPU
(`runs.txt` records both).

## Results

All five runs decode the same 40 tokens: "The sea appears blue because the
blue light from the sun is scattered by the water, making it appear blue.
This phenomenon is known as Rayleigh scattering, where shorter wavelengths
of light, such as blue".

| Run | Largest difference from PyTorch f32 | Top token as PyTorch f32 | Bits that differ from CUDA's |
|---|---:|---:|---:|
| Nerve, cached step | 0.000050 | 61/61 | 0 of 2,998,272 |
| Nerve, whole-context kernel | 0.000111 | 61/61 | 0 of 2,998,272 |
| CUDA, cached step | 0.000050 | 61/61 | |
| CUDA, whole-context kernel | 0.000111 | 61/61 | |
| CPU, cached step | 0.000046 | 61/61 | |

The tolerance is 1e-4 of the largest logit, 0.0036 here (35.54), as the
earlier comparison sets it. PyTorch at bf16 differs from PyTorch f32 by up to
1.42 and picks another top token at 4 of the 61 positions.

Decoded tokens per second, the median token of 40 in each pass:

| Path | Nerve | CUDA backend |
|---|---:|---:|
| Cached step | 454.2 and 454.1 (2.202 and 2.202 ms a token) | 396.6 and 396.9 (2.522 and 2.520 ms) |
| Whole-context kernel | 46.0 and 46.0 (21.73 and 21.75 ms) | 44.8 and 44.6 (22.31 and 22.40 ms) |

The CPU's cached step decodes 87.5 tokens per second.

On the RTX 5070 (`rtx5070/`) both Nerve paths again write CUDA's logits bit
for bit and match PyTorch f32 within 0.000132 with its top token at all 61
positions. Nerve's cached step decodes 678.0 and 673.7 tokens/s against
CUDA's 636.4 and 637.0, and the whole-context kernel 100.1 and 99.9 against
99.2 and 99.0. The cached step's
first call compiles its program: 3.5 s on Nerve and 0.4 s on CUDA with a
warm cache (Nerve has no compile cache set here, so it runs NVRTC for each
stage; that is #185).

## The checks the comparison makes

`rejects.txt` shows `compare.py` failing on no runs, no Nerve run, a Nerve
path with no CUDA run, a file with a position missing, one Nerve logit off by
one bit, a NaN logit and a run that decoded another token, and accepting the
good pair. `logits.cpp` fails a call that leaves any logit unwritten.
