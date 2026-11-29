# Inkling-2-Mini's experts against transformers

Card #186. Inkling-2-Mini ships its MoE experts as NVFP4 (layers 0 to 19) and
MXFP8 (layers 20 to 23). intellect loads them as e2m1, e4m3 and e8m0 codes and
widens each code where a kernel loads it. This folder checks one expert of
each kind against transformers' own dequantization, and every code of the
three formats against PyTorch, bit for bit, on the CPU, CUDA, Nerve and
WebGPU.

| File | What |
|---|---|
| `fetch.py` | reads the checkpoint's safetensors header, then only expert 3's tensors in layers 0 and 20, 12.7 MB of the 20 GB file, with HTTP range requests, into `expert.safetensors`. It needs only Python's standard library. |
| `reference.py` | dequantizes those tensors to float32 with transformers 5.24's `Inkling2LoopDequantizeExperts` and widens every e2m1, e4m3 and e8m0 code with PyTorch, into `reference.safetensors`. It also writes the codes as the checkpoint stores them into `codes.safetensors`. |
| `dequantize.cpp` | loads both files with `nn::load`, keeping the codes, dequantizes with `nn::dequantize` and copies the codes on one device, and counts the values whose bits differ from the reference. It exits nonzero if any value differs or if it compared fewer than the four expert weights and three code tables, each with its full count. |
| `results.txt` | its output on the four devices |

From the repository root, with a debug build in `build/debug`:

```sh
uv venv build/inkling/venv
uv pip install --python build/inkling/venv/bin/python \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match torch==2.15.0 transformers==5.24.0 expecttest
python3 -I benchmarks/2026-11-24-inkling-dequantize/fetch.py build/inkling/data
build/inkling/venv/bin/python -I benchmarks/2026-11-24-inkling-dequantize/reference.py build/inkling/data
export INTELLECT_DAWN=$PWD/build/dawn/libwebgpu_dawn.so
for device in cpu cuda nerve webgpu; do
  build/debug/intellect benchmarks/2026-11-24-inkling-dequantize/dequantize.cpp build/inkling/data --$device
done
```

`expecttest` is there because PyTorch's test helpers, which `reference.py`
imports for e2m1, need it. The checkpoint is not gated. `fetch.py` pins its
revision, `7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6`.

Run on anja on 2026-11-24 at `a27e82b0`, the commit before this folder, and
again on 2026-11-25 on #186's branch with the mapped loads of #189 merged,
after the host division below, with the same output:
Ryzen 7 7800X3D, GCC 15.2.0 building the program, clang 21.1.8 compiling CPU
kernels, RTX 5070 (driver 595.99.02) for CUDA and Nerve and through Dawn
v20261016.190333 on Vulkan for WebGPU, a debug build of the library, PyTorch
2.15.0 on the CPU and transformers 5.24.0.

## Results

Every value has the reference's bits on all four devices:

| | CPU | CUDA | Nerve | WebGPU |
|---|---|---|---|---|
| layer 0, NVFP4: w13 [2304, 2304] and w2 [2304, 1152], 7,962,624 values | 0 differ | 0 | 0 | 0 |
| layer 20, MXFP8: w13 [2304, 2304] and w2 [2304, 1152], 7,962,624 values | 0 differ | 0 | 0 | 0 |
| all 16 e2m1, 256 e4m3 and 256 e8m0 codes | 0 differ, apart from e8m0's 255 | 0 | 0 | 0 |

`nn::load` kept the expert's 12 tensors in 12,690,448 bytes, against
66,686,992 as float32.

Given three safetensors files that hold no tensors, `dequantize.cpp` names
the seven tensors it expected and compared none of, and exits 1; before it
counted them, it printed `0 values differ` and exited 0. Given an empty
directory, `nn::load` cannot open `expert.safetensors` and it exits 1.
`results.txt` was rerun on #186's branch with that check, with the same
values.

## Why the bar is bit equality

Each dequantized value takes at most two roundings, and intellect makes the
same ones in the same order as transformers. An e2m1 code times its e4m3
scale is exact in float32, since their significands have 2 and 4 bits. NVFP4
then multiplies by the expert's factor, `amax / denominator`, rounded once
when it is divided and once in the product. transformers computes
`(e2m1 * scale) * (amax / denominator)` too, dividing on the host in float32,
and `dequantize.cpp` divides there as well, so the kernels only multiply, and
`nn::dequantize` without biases adds nothing that could turn a -0 into +0.
IEEE 754, CUDA and WGSL all round a float32 product correctly, so every value
must match on any conforming device. An earlier version divided in the graph:
WGSL allows a division 2.5 ulp of error, so its WebGPU equality held on the
RTX 5070 only because that device happened to round the division correctly.
The smallest product here is far above float32's subnormals, so a device that
flushes them changes nothing. An e4m3 value times an e8m0
power of two is exact unless it overflows, and this expert's MXFP8 scales run
from 2^-14 to 2^-10. No sum is involved, so no order of additions can differ,
and every value must match.

The MXFP8 weights hold 374 and 223 subnormal e4m3 values, which the
every-code check covers as well. That check also covers what this expert does
not hold: no scale here is e8m0's 0 or 255, and no value or scale is an e4m3
NaN.

e8m0's 255 is NaN. intellect widens it to the quiet NaN `0x7FC00000`, and
PyTorch's `float8_e8m0fnu` gives `0x7F800001`, a signaling NaN, so
`dequantize.cpp` reports that one difference and accepts it. transformers
computes `2 ** (255 - 127)` instead, which is infinity.

PyTorch cannot cast `float4_e2m1fn_x2` to float32, so `reference.py` widens
e2m1 with `_floatx_unpacked_to_f32`, the conversion PyTorch's own tests use,
packs the codes with their `pack_uint4`, and checks the widened values
against transformers' `E2M1_VALUES` table.

Without a model to name a parameter's dtype, `Inkling2LoopDequantizeExperts`
dequantizes to bfloat16, as it does when it loads the model. Given that
output as the reference, `dequantize.cpp` reports 4,942,704 of layer 0's
5,308,416 w13 values and 2,473,171 of its 2,654,208 w2 values different, as
it should. Layer 20's values all pass:
an e4m3 value times a power of two has 4 significant bits, which bfloat16
holds, so its MXFP8 weights lose nothing in bfloat16.

The quantization config says `weight_block_shape: [32, 32]` for MXFP8, but
the file holds one scale per 32 values along each row: layer 20's w13 is
`[128, 2304, 2304]` with scales `[128, 2304, 72]`.
