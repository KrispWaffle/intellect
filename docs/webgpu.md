# WebGPU execution

intellect generates WGSL in every build and runs it through
[Dawn](https://dawn.googlesource.com/dawn), Chrome's WebGPU implementation,
when Dawn is installed. The same kernels export to a folder that runs in a
browser with WebGPU and nothing else installed.

Source generation never needs Dawn. intellect loads Dawn when a program first
asks for a WebGPU device, so a build without Dawn compiles, links, and runs
everything else. An explicit WebGPU request without Dawn fails; it never falls
back to the CPU.

## Install Dawn

intellect is built against the `webgpu.h` of one Dawn release
(`src/backends/webgpu/dawn/webgpu.h`), which `webgpu_dawn_release` names and
`intellect doctor` prints, and loads a library built from that release. Dawn's
C interface changes between releases, so a library from another release can
fail to load or misbehave.

`scripts/fetch_dawn.py` downloads that library, prebuilt from the release by
[dawn-prebuilt](https://github.com/KrispWaffle/dawn-prebuilt), and checks its
SHA-256:

```sh
python scripts/fetch_dawn.py --output build/dawn
```

| Platform | Library | Backend | Needs |
| --- | --- | --- | --- |
| Linux x64 | `libwebgpu_dawn.so` | Vulkan | glibc 2.38+ (Ubuntu 24.04 or newer), a Vulkan driver |
| macOS on Apple silicon | `libwebgpu_dawn.dylib` | Metal | macOS 13+ |
| Windows x64 | `webgpu_dawn.dll`, `dxcompiler.dll` | D3D12 | Windows 10+, the Visual C++ runtime |

Then point intellect at the library the script prints, for example:

```sh
export INTELLECT_DAWN=$PWD/build/dawn/libwebgpu_dawn.so
```

On other platforms, build Dawn from source at the same release with
`-DDAWN_BUILD_MONOLITHIC_LIBRARY=SHARED` and point `INTELLECT_DAWN` at it.

intellect looks for Dawn in this order:

1. The file `INTELLECT_DAWN` names.
2. `webgpu_dawn.dll`, `libwebgpu_dawn.so`, or `libwebgpu_dawn.dylib` through
   the platform's library search: the executable's directory and `PATH` on
   Windows, `LD_LIBRARY_PATH` and the system directories on Linux.

Programs that `intellect` compiles run from its cache, so set
`INTELLECT_DAWN` rather than relying on the copy beside `intellect.exe`.

Check the setup with the CLI:

```sh
intellect doctor
intellect list devices --probe
```

`doctor` prints the Dawn library it loaded and its adapters, or why Dawn did
not load. `list devices` shows one `webgpu:N` row per adapter, and `--probe`
runs `x * 2 + 1` on each.

## Run a kernel

Pass `Device::webgpu()` where you would pass `Device::cpu()` or
`Device::cuda()`:

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto w = tensor({3, 2}, {1, 0, 0, 1, 1, 1});
    auto kernel = Kernel::compile(matmul(x, w), Device::webgpu());
    for (float value : kernel.run())
        std::cout << value << ' ';
    std::cout << '\n'; // 4 5 10 11
}
```

Adapter 0 is the one Dawn picks for high performance. Adapter 1, when it is a
different device, is the one it picks for low power, such as an integrated GPU
beside a discrete one. `webgpu_adapters()` lists them and
`webgpu_availability(n)` says whether one can run. On Windows intellect uses
Dawn's D3D12 backend, on Linux Vulkan, and on macOS Metal.

`Kernel` is the only WebGPU executor. Shared programs (`Optimizer::compile`
programs, resident training) support the CPU and CUDA only and reject a WebGPU
device. A WebGPU `jit()` function compiles a `Kernel` per output.

### What a run does

Compiling creates one compute pipeline per stage, each from a module that
holds only that stage, and allocates every buffer once. Scratch buffers whose
lifetimes do not overlap share storage: each buffer takes the smallest free
slot that already fits it. Stable Diffusion's denoising step needs 2.4 GB of
scratch this way, beside 3.4 GB of weights. The device requests the adapter's
largest limits, because some kernels bind more than WebGPU's 128 MiB default:
GPT-2's 154 MB token embedding table, for example.

Each `run()` or `run_into()` uploads the inputs that may have changed,
dispatches all stages in one compute pass, and reads the output back. An input
counts as changed when its tensor's writable `values()` was called since the
last run (an optimizer's in-place update counts too), when `bind_input()` or
`reset_inputs()` changed what it reads, or always when it is a borrowed
span. Writing through a span that an earlier `values()` call returned is not
seen: call `values()` again before writing a run's new values. Skipping
unchanged weights matters: GPT-2's 500 MB of weights took about 130 ms to
upload on every token.

## Generate WGSL

`generate(expression, {genType::WGSL})` returns one WGSL module with an entry
point per stage, `kernel_stage_0`, `kernel_stage_1`, and so on. Each entry
point declares only the buffers its stage binds, in group 0 from binding 0:
the buffers it reads, in argument order, then the one it writes.
`GeneratedKernel::launches` gives each stage's buffers, workgroup count, and
`source`, a module with only that stage's entry point and the helper functions
it calls.

Most stages use 256 invocations per workgroup, one per output. With
`ScheduleMode::Default`, a reduction of 64 or more contiguous terms instead
gets one workgroup of 64, 128, or 256 invocations per output
(`ScheduleKind::WgslTreeReduction`). The invocations read neighboring terms
and add their partial results in a tree, so a sum rounds differently from the
sequential loop. `ScheduleMode::Baseline` keeps every stage a scalar loop.

```sh
intellect --emit wgsl emit matmul
intellect --emit wgsl run matmul
```

## Export for the browser

`export_webgpu(kernel, dir, runtime_inputs)` writes a generated WGSL kernel
into a folder:

| File | Contents |
| --- | --- |
| `NAME.json` | Buffers, stages with each stage's WGSL module, named inputs, the output, and the limits the kernel needs. |
| `NAME.safetensors` | Every other input's current values. |
| `intellect-webgpu.js` | The browser runtime that loads and runs them. |

`runtime_inputs` names the inputs a page sets on each run, such as token ids.
Every other input is stored as float16 unless a finite value would overflow
float16 or an integer value would change; those inputs stay float32. The
runtime widens float16 back to float32 when it loads.

`intellect export` runs a program with an export folder:

```sh
intellect export examples/webgpu/gpt2_chat.cpp path/to/gpt2 -o examples/webgpu/out/gpt2-chat
python -m http.server --directory examples/webgpu/out/gpt2-chat
```

The program reads the folder with `webgpu_export_directory()`, which is empty
when the program runs any other way, and writes it with `export_webgpu()`
along with any page files it copies there. The CLI runs the program in a fresh
folder and copies its files into `-o` only after a successful exit. A program
that writes nothing fails. `-o DIR` is also accepted after the program's
arguments. Exporting does not need Dawn or a GPU.

In a page, `loadKernel(name)` from `intellect-webgpu.js` fetches the two
files, requests a device with the adapter's largest limits, and returns an
object whose `run({input: Float32Array})` resolves to the output:

```js
import { loadKernel } from './intellect-webgpu.js';
const gpt2 = await loadKernel('gpt2');
const logits = await gpt2.run({ tokens, last });
```

It fetches with `cache: 'no-cache'`, so the browser asks the server whether a
cached file is current; `python -m http.server` answers an unchanged file with
304. Load a page's other files with the module's `fetchFile(url)` for the same
reason. Pages served one after another from one address share file names such
as `vocab.json`, and a plain `fetch` can reuse another page's cached copy
without asking.

[gpt2_chat/](https://github.com/KrispWaffle/intellect/tree/main/examples/webgpu/gpt2_chat)
holds the chat page `gpt2_chat.cpp` exports: a Web Worker runs the tokenizer,
the model, and sampling, and the page streams each token as it arrives.

## Stable Diffusion

[stable_diffusion.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/webgpu/stable_diffusion.cpp)
generates a 512x512 image with Stable Diffusion 1.5 from the diffusers
files of
[stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
(`text_encoder/`, `unet/`, `vae/`, and `tokenizer/`; the fp16 files load too):

```sh
intellect examples/webgpu/stable_diffusion.cpp path/to/sd-v1-5 "a horse in space" -o horse.png
```

It compiles three fixed-shape kernels and drives the loop from the host: CLIP's
text encoder (77 token ids to `[1, 77, 768]`), one DDIM step (the UNet at
batch 2 with and without the prompt, classifier-free guidance, and the update
to the next latent `[1, 4, 64, 64]`), and the VAE decoder (latent to
`[3, 512, 512]`), whose output the host writes as a PNG. GroupNorm, SiLU,
GEGLU, nearest 2x upsampling, and attention are composed from intellect's
operations in the example. Everything runs in float32.

On an RTX 5070 with D3D12, compiling the three kernels takes about 21 s, each
of the 20 default steps about 1.3 s, and decoding about 6 s.

To run it in a browser instead, export it and serve the folder:

```sh
intellect export examples/webgpu/stable_diffusion.cpp path/to/sd-v1-5 -o examples/webgpu/out/sd-web
python -m http.server --directory examples/webgpu/out/sd-web
```

The page in
[stable_diffusion/](https://github.com/KrispWaffle/intellect/tree/main/examples/webgpu/stable_diffusion)
takes a prompt, step count, guidance scale, and seed, and draws the image on a
canvas with a download link. A Web Worker runs a port of the CLIP tokenizer and
the same DDIM loop, so the three kernels and their 2.1 GB of float16 weights
share one GPU device and one pool of scratch memory (`createScratch()`), so
the page needs about 6.9 GB of GPU memory. With less free, it reports the
error instead of drawing. Its noise generator differs from the C++ example's, so
one seed gives different images in the two. In headless Chrome on the same GPU
the page loads in about 17 s from a local server and generates a 20-step image
in about 33 s.

## Numerical behavior

WGSL does not promise IEEE-correct rounding, so WebGPU results are compared
with host references within a tolerance rather than bit for bit. The WebGPU
tests run the shared numeric corpus with relative tolerance `1e-5`, or `1e-4`
for math functions, plus an absolute `1e-6`. On an RTX 5070 with D3D12 and
an RTX 3060 Ti with Vulkan:

- Subnormal inputs flush to zero. `log` of the smallest negative subnormal is
  `-inf` instead of NaN, and gradients that branch on a subnormal's sign
  treat it as zero.
- `sin` and `cos` reduce their argument by `pi / 2` and stay within 4 ulp of
  the exact result for `|x| <= 1e5`. Beyond that they return some value in
  `[-1, 1]`, and infinities and NaN return NaN.
- WGSL has no `erf`; intellect evaluates a polynomial within one float32 ulp.
- `pow` follows C's `powf` for negative bases, signed zeros, and the bases
  and exponents C fixes at 1, which WGSL's `pow` leaves undefined.
- The shader compiler may fuse a multiply and an add into one rounding. A sum
  of large products that cancels, or a result that divides by one, can then
  differ by more than the tolerance.
- WGSL lets an implementation assume no infinity or NaN occurs. On D3D12
  infinities keep their sign and NaN stays NaN. On Vulkan the compiler folds
  `x - x` to 0, so softmax over a single `inf` or NaN gives 1 instead of NaN.
  An RTX 5070 with Vulkan on Linux (driver 595) also makes an infinity that
  the shader holds as a constant, or computes from constants, 0, and folds
  `0 * x` to 0: `x * inf` gives 0, leaky ReLU with slope 0 gives 0 for `-inf`,
  and `pow(-inf, 0.5)` gives NaN instead of `inf`. An infinity read from a
  buffer keeps its value.

`tests/webgpu/hardware_tests.cpp` lists each corpus case that differs, with its
reason, and still runs it to check that every output is written.

## Limits

- Matmuls and the reductions that stay scalar run their inner loop
  sequentially in each invocation.
- A stage may bind at most the adapter's `maxStorageBuffersPerShaderStage`
  buffers, and each buffer may hold at most its `maxStorageBufferBindingSize`
  bytes. Compiling checks both.
- A stage's workgroup count must fit in two dimensions of
  `maxComputeWorkgroupsPerDimension`.
