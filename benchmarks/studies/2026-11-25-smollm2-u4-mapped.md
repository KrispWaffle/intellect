# SmolLM2-360M with u4 weights mapped from the file

Cards #175 and #189. `nn::load` maps a checkpoint's tensors instead of
copying them, u4 codes included, and a GPU that keeps its copy of a mapped
tensor gives the host pages back. This folder checks that a real model
quantized to 4 bits decodes correctly from mapped codes, and that the codes
are the file's pages: none held after loading, all held after a CPU decode,
which reads them in place, and none after a CUDA or WebGPU decode.

| File | What |
|---|---|
| `decode.cpp` | `--quantize` quantizes `MODEL_DIR/model.safetensors` to 4 bits as MLX does and saves `WORK_DIR/smollm2-360m-u4.safetensors`. `--cpu`, `--cuda` or `--webgpu` loads that file with `nn::load`, keeping every U8 tensor as u4 codes, greedily decodes 12 tokens after "The capital of France is" with `examples/webgpu/smollm.hpp`, and compares each step's logits with a double-precision host forward pass over the same dequantized weights. It exits nonzero unless every weight the quantizer quantizes in `model.safetensors` loads as u4 codes that are the file's bytes, the worst difference is within 1e-4 of the largest logit, and every chosen token is the reference's top token. |
| `run.sh` | quantizes, then runs the three devices into `results.txt`, and exits nonzero if any step failed |
| `results.txt` | its output |
| `suite-llm.txt` | `benchmarks/suite/llm.cpp` on each device, whose `smollm2-360m-decode` workload checks the `smollm-2-layers u4` case against its host reference before it times anything |

From the repository root, with a debug build in `build/debug` and the
Hugging Face checkpoint `HuggingFaceTB/SmolLM2-360M` in `MODEL_DIR`:

```sh
export INTELLECT_DAWN=$PWD/build/dawn/libwebgpu_dawn.so
benchmarks/2026-11-25-smollm2-u4-mapped/run.sh MODEL_DIR build/smollm2-u4
```

## Quantization

Each 2-D weight, the tied embedding included, becomes MLX's affine 4-bit
form: per group of 64 values along a row, a scale `(max - min) / 15` and a
bias `min`, both rounded to bf16 as MLX stores them for a bf16 model, and
codes rounded against those stored values. The codes sit beside
`NAME.scales` and `NAME.biases`, as in MLX's checkpoints. `nn::save` writes
u4 `[n, k]` as U8 `[n, k / 2]` where MLX writes U32 `[n, k / 8]`; both are
the same bytes, low nibble first. The file holds 203,614,080 bytes, of which
180,879,360 are codes, against 723,642,240 for the bf16 checkpoint.

The host reference dequantizes as `nn::dequantize` does, the code times its
scale and then plus its bias, each rounded to float32, and computes the rest
in double. It compares a quantized model with itself, so it checks the
loading and the kernels, not what 4 bits cost against bf16.

## Results

Run on anja on 2026-11-25 on #186's branch at `61f20654`, which holds #175's
branch and main with #320 merged: Ryzen 7 7800X3D, GCC 15.2.0 building the
program, clang 21.1.8 compiling CPU kernels, an RTX 5070 (driver 595.99.02)
through CUDA 12.8 and through Dawn on Vulkan, a debug build of the library.
`results.txt` is a rerun on #175's branch in the commit that made `decode.cpp`
check the quantizer's inventory and `run.sh` exit nonzero on a failed step,
with the same numbers.

| | CPU | CUDA | WebGPU |
|---|---|---|---|
| u4 tensors that are the file's bytes | 225 of 225 | 225 of 225 | 225 of 225 |
| code pages held after loading | 0 of 43,935 | 0 | 0 |
| code pages held after decoding | 43,935 | 0 | 0 |
| worst difference / largest logit | 7.84e-7 | 5.03e-7 | 6.87e-7 |
| top token agrees | 12 of 12 | 12 of 12 | 12 of 12 |

All three decode "Paris, a city known for its iconic landmarks, charming
neighborhoods". The largest logits run from 17.9 to 25.1 and the worst
difference at any step is 1.51e-5. The page counts come from
`/proc/self/pagemap` and cover the whole pages inside the codes.

`suite-llm.txt` ran `benchmarks/suite/llm.cpp` at `e1063359`, the commit
before `61f20654`, which changed only `AGENTS.md` and `docs/cli.md`. Its
throughputs are from a debug build and a shared machine, so read them only as
proof that each workload ran: every device passed the suite's checks,
including the u4 model's three tokens within 1e-4 of their host reference.
