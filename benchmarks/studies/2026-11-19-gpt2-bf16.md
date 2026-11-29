# GPT-2 with its float32 weights rounded to bf16

Card #160. GPT-2's checkpoint holds float32, so `nn::load` kept 548 MB that
every token reads. `nn::load(path, nn::HalfFloats::Keep,
nn::Float32s::RoundToBF16)` rounds each float32 to the nearest bf16, ties to
even, as it reads the file, which halves the weights. Unlike keeping a bf16
checkpoint's bits, this changes the weights, so this folder measures what it
does to the logits.

| File | What |
|---|---|
| `compare.cpp` | loads GPT-2 (124M) both ways, runs a fixed 54-token text through each, and at every position compares the logits, the most likely next token and the probability of the token the text continues with |
| `results-cpu.txt` | its output on the CPU |

```sh
intellect benchmarks/2026-11-19-gpt2-bf16/compare.cpp MODEL_DIR --cpu
```

`MODEL_DIR` holds `model.safetensors`, `vocab.json` and `merges.txt` from
[openai-community/gpt2](https://huggingface.co/openai-community/gpt2).

## Result

anja: Ryzen 7 7800X3D, GCC 15.2.0, release build, C backend, default
schedule. The comparison is deterministic, so one run.

| | float32 | bf16 |
|---|---|---|
| Weights | 548.1 MB | 274.0 MB |
| Perplexity of the text | 84.08 | 83.20 |

- The logits move by at most 0.72% of the largest logit at a position, 0.42%
  on average (up to 0.69 in absolute terms, with logits up to 160 in
  magnitude).
- The most likely next token is the same at 51 of 53 positions. At the other
  two (positions 13 and 31) the two runs put a different token first.
- The text's perplexity is within 1% either way: bf16 assigns this text
  slightly higher probability, which is noise, not an improvement.

So rounding GPT-2 to bf16 changes greedy decoding wherever two tokens are
nearly tied, as here at 2 of 53 positions, and leaves the model's predictions
otherwise as good. A bf16 checkpoint, such as SmolLM2's, keeps its bits instead
and changes nothing (`benchmarks/2026-11-17-narrow-weights`).
