# SmolLM2 decode without per-call work on captured weights

Card #141. #138's decode profile ([2026-11-17-narrow-weights](../2026-11-17-narrow-weights/README.md))
found that most of a decoded token was not its kernels. A resident CUDA
program compared every captured weight with a host snapshot on every call, and
a resident CPU program copied every captured weight into its own storage on
every call. Now a CUDA program uploads a captured tensor only when its
`version` moved, as Nerve and WebGPU programs already did, and a resident CPU
program reads captured tensors in place, as other CPU functions already did.

| File | What |
|---|---|
| `run.sh` | runs `../2026-11-17-narrow-weights/decode.cpp` on two builds, `BEFORE` and `AFTER`, alternating them for bf16 and float32 weights, 3 processes each, into `results-DEVICE.txt` with each process's peak host memory. Each process waits for the quiet lock, the GPU lock on CUDA, and until no build or test runs on the machine |
| `results-cuda.txt`, `results-cpu.txt` | its output |

```sh
BEFORE=OLD/build/release/intellect AFTER=build/release/intellect \
  benchmarks/2026-11-18-captured-weights/run.sh cuda MODEL_DIR
```

anja: Ryzen 7 7800X3D (16 threads, DDR5), RTX 5070 (driver 595.99.02, NVRTC
12.8), GCC 15.2.0 for the library and the JIT, release builds, SmolLM2-1.7B,
context 512, default schedule. Before is main `9c50844`; after is this
change. 9 rounds of 32 tokens per side, after 31 warm-up tokens per process.
Before and after printed the same tokens and the same logits hash on each
device: `c538387f12821ec6` on CUDA and `1417e8a75070eb00` on the CPU, the
hashes #138 recorded.

## CUDA

| Weights | Before, tokens/s | After, tokens/s | Per token | Peak host memory |
|---|---|---|---|---|
| float32 | 4.11 (3.59 to 4.13) | 73.27 (73.25 to 73.30) | 243 → 13.6 ms | 13.2 → 6.8 GiB |
| bf16 | 7.98 (7.87 to 8.03) | 97.82 (97.77 to 97.87) | 125 → 10.2 ms | 6.8 → 3.6 GiB |

Medians, with the range of the 9 rounds. A token now takes as long as its
kernels: #138 profiled them at 13.6 ms for float32 and 10.1 ms for bf16 weights.
The peak host memory halves because the program no longer holds a pinned copy
of every weight beside the checkpoint.

## CPU

| Weights | Before, tokens/s | After, tokens/s | Per token | Peak host memory |
|---|---|---|---|---|
| float32 | 1.58 (1.57 to 1.59) | 3.94 (3.62 to 3.97) | 633 → 254 ms | 13.4 → 7.0 GiB |
| bf16 | 2.41 (2.02 to 2.43) | 4.54 (4.44 to 4.58) | 415 → 220 ms | 7.0 → 3.8 GiB |

Again the kernels remain: #138 profiled them at 256 ms (float32) and 226 ms
(bf16) per token. They are bound by computation, not memory, because the MLP's
down projection recomputes `silu(gate) * up` for each of its rows (#143).
