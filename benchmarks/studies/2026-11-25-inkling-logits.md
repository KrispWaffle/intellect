# Inkling-2-Mini against transformers

Card #193. `examples/inkling` runs
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a
26B-parameter mixture of experts, from its 20 GB checkpoint. This folder
checks the port's logits against transformers 5.24's own model in float32,
position by position, and records how fast it decodes.

| File | What |
|---|---|
| `reference.py` | writes the prompt's token ids and transformers' logits at every position. The float32 model is about 106 GB, so accelerate keeps what does not fit in `--memory` of RAM in an offload folder on disk, 86 GB of it here |
| `logits.cpp` | decodes those ids one position at a time with `examples/inkling/inkling.hpp` and writes the logits at every position, on the CPU or with `--gpu-layers` on a GPU |
| `compare.py` | each position's largest logit difference, relative to that position's largest reference logit, and whether both pick the same top token. It exits 1 unless every position is within `--tolerance`, 1e-4 by default |
| `long_prompt.txt` | a prompt of 1,356 tokens, 332 more than a sliding layer's window holds |
| `results.txt` | `compare.py`'s last line for each run, and the decode speeds below |

```sh
uv venv --python 3.12 build/inkling/venv
uv pip install --python build/inkling/venv/bin/python \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match torch==2.15.0 transformers==5.24.0 accelerate
build/inkling/venv/bin/python -I benchmarks/2026-11-25-inkling-logits/reference.py MODEL_DIR WORK
build/release/intellect benchmarks/2026-11-25-inkling-logits/logits.cpp MODEL_DIR WORK cpu.safetensors --cpu
build/release/intellect benchmarks/2026-11-25-inkling-logits/logits.cpp MODEL_DIR WORK cuda.safetensors \
    --cuda --gpu-layers 6:18
build/inkling/venv/bin/python -I benchmarks/2026-11-25-inkling-logits/compare.py WORK cpu.safetensors cuda.safetensors
```

`MODEL_DIR` holds the checkpoint's `config.json`, `tokenizer.json`,
`model.safetensors.index.json` and `model-00001-of-00001.safetensors`. For the
long prompt, give `reference.py` another `WORK` and
`--prompt "$(cat benchmarks/2026-11-25-inkling-logits/long_prompt.txt)"`.

transformers has no quantizer for the checkpoint's `"modelopt"` method, so
`reference.py` writes a text-only config without `quantization_config` beside
links to the weights, and transformers' conversion mapping dequantizes the
experts to float32 as it loads them.

The test `example.inkling` checks the same port against transformers on a
miniature checkpoint, without these 20 GB
([testing](../../docs/testing.md)).

## Logits

anja: Ryzen 7 7800X3D (16 threads, 29 GB RAM), RTX 5070 (12 GB, driver
595.99.02), clang 21.1.8 for the JIT, PyTorch 2.15.0 on the CPU and
transformers 5.24.0, 2026-11-25. The reference took 16 minutes to load and
164 s for the 25-token prompt's forward pass, 459 s for the long one's.

The 25-token prompt, "What is the capital of France? Answer in one sentence."
in the chat template. Every position's top token agrees, and the largest
difference at any position, relative to that position's largest logit, is:

| Run | Worst position |
|---|---|
| CPU | 4.32e-6 |
| layers 6 to 17 on CUDA | 4.90e-6 |
| layers 6 to 17 and the head on CUDA | 4.92e-6 |
| layers 2 to 17 on CUDA | 5.48e-6 |

The long prompt, 1,356 tokens. A layer with a sliding window keeps its last
1,024 positions in a ring, so from position 1,024 on its logits come from
rings that have wrapped.

| Run | Positions | Largest difference |
|---|---|---|
| CPU | 0 to 1,286 | 9.84e-6 (median 1.3e-6) |
| | 1,287 | 1.59e-4 |
| | 1,288 to 1,355 | 5.09e-5 |
| layers 6 to 17 and the head on CUDA | 0 to 429 | 4.82e-6 |
| | 430 | 5.45e-2 |
| | 431 to 1,355 | 4.40e-2 (median 5.3e-5; 263 of 925 over 1e-4) |

On the CPU every top token agrees. The 263 positions from 1,024 to 1,286,
all past the window, are within 9.65e-6, like the positions before them.
`compare.py` still fails both runs, because one position on the CPU and many
on the split are over its 1e-4.

Position 430 is an expert tie. Each layer routes a token to the 8 of its 128
experts with the highest scores, and what the others would add is dropped, so
the result jumps when the eighth and ninth swap. A one-off probe of the
scores, not kept here (the example with each layer pass's scores as extra
outputs, decoding on the CPU and with layers 6 to 17 on CUDA side by side),
found one layer pass at position 430 where the eighth and ninth scores are 8.9e-8 apart on the CPU and 1.6e-7
on the split, while the two runs' scores themselves differ by 3.0e-7. Which
expert wins there is decided by rounding. In that probe both runs picked the
same one and their logits agreed within 1.4e-6 at positions 427 to 432; in
the run above the split picked the other, its logits moved by 5%, one top
token differed (position 435), and the positions after it attend to keys and
values computed from the other expert. transformers on another machine, or
with another BLAS, could land on either side as well.

Position 1,287 on the CPU is not explained. No layer pass there has its
eighth and ninth scores closer than 1e-5, and the CPU and split runs picked
the same experts. They differ from each other by 1.5e-5 at that position,
where they differ by 1e-6 at its neighbors, so the position amplifies rounding
some 15 times; why is not known.

## Speed

Context 4096, the checkpoint read into the page cache before each run,
`inkling_chat.cpp` under `intellect profile` with `--temperature 0` generating
128 tokens after a 26-token prompt, each run alone on the machine (the quiet
and GPU locks held). A position's time is the sum of the step's programs'
`function` rows, hand-overs between the CPU and the GPU included. The first
call also pages in or uploads the weights it touches, 1.2 to 4.6 s here
depending on what the page cache still held, so the table gives the mean of
the other 153 calls:

| On CUDA | ms per position | Positions per second | Peak GPU memory |
|---|---|---|---|
| Nothing | 225.0 | 4.4 | |
| Layers 6 to 17 | 96.3 | 10.4 | 8,466 MiB |
| Layers 6 to 17 and the head | 79.1 | 12.6 | 9,352 MiB |
| Layers 4 to 17 | 84.8 | 11.8 | 9,758 MiB |
| Layers 4 to 17 and the head | 69.8 | 14.3 | 10,642 MiB |
| Layers 2 to 17 | 78.4 | 12.8 | 11,008 MiB |

Layers 6 to 17 are the looped ones, which run three times a token, so they go
to the GPU first. The head is the final norm and the unembedding, 0.9 GB of
bf16 that the CPU otherwise reads for every token.

Main before this stack (7fb5f744, with the example keeping the whole context
in every layer's cache) took 946.4 ms per position on the CPU and 301.4 ms
with layers 6 to 17 on CUDA, at a peak of 10,314 MiB. Three changes account
for the difference:

- #196 and #194: a token's 8 experts per layer are read from their NVFP4 or
  MXFP8 codes inside the sum that uses them, at the full vector width, where
  each layer pass had copied them out as 255 MB of float32 first. With these
  two and the old caches, layers 6 to 17 on CUDA took 116.7 ms and 9,894 MiB.
- #195: a sliding layer's cache holds 1,024 positions, not the context's
  4,096: 88.1 ms and 8,466 MiB in the same round of runs (the table's round
  ran the same configuration at 96.3 ms; its CPU stages were about 10% slower
  throughout).
- `--gpu-head`.
