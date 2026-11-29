# One device copy of a captured tensor per CUDA `jit()` function

Card #117. Each shape specialization of a CUDA `jit()` function had its own
`ProgramExecutor`, which uploaded its own device copy of every tensor the
function captures and, without `compile.cuda.context`, created its own
context. Now the function's first trace makes one context and one copy of each
captured tensor, and every specialization binds its captured values to those
copies.

| File | What |
|---|---|
| `results-user1pc.txt` | the output of both builds |
| `captured_copies.cpp` | GPT-2's logits (`examples/webgpu/gpt2.hpp`) as a `jit()` function, called for a 32-token and then a 64-token prompt. After each call it prints the device memory used since before the first compile (`cuMemGetInfo`), the bytes of the plan's captured tensors and how many of them the first plan also captured, and a hash of the logits. It exits 1 if a logit is not finite. `--context shared` passes `compile.cuda.context`; `--context own` leaves it unset |

```sh
build/release/intellect benchmarks/2026-11-22-jit-captured-copies/captured_copies.cpp \
    MODEL_DIR --context shared
```

user1pc: Intel Core i7-12700, RTX 3060 Ti (driver 575.57.08), NVRTC 12.9,
GCC 13.3, release builds, GPT-2 (124M) widened to float32. Before is main
`2390260`; after is this change. Each process held the GPU lock, so no other
process allocated device memory during it. The 64-token call's hash is
`3acae27110d8c5f7` on both builds: the logits are bit-identical.

| Device memory above the start | 32 tokens | 64 tokens added |
|---|---|---|
| Before, `--context shared` | 871 MiB | 734 MiB |
| Before, `--context own` | 871 MiB | 871 MiB |
| After, either | 871 MiB | 294 MiB |

The 64-token plan captures 475 MiB of tensors, and 394 MiB of them are tensors
the 32-token plan already captured. Before, it uploaded all 475 MiB again;
after, it adds only the 81 MiB of tensors that are new to its trace. Those are
the query, key and value weights: `gpt2::columns` slices each layer's combined
weight into new tensors every time the function is traced, so no plan can share
them. Without a shared context, the second specialization's own context cost
another 137 MiB.

At the default `max_specializations` of 16, GPT-2's 394 MiB of shared weights
would have been held up to 16 times, 6.3 GB on this 8 GB device.
