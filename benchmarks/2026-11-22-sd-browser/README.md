# The exported Stable Diffusion page in headless Chromium

Card #120. `docs/webgpu.md` said the exported page had not been timed since
PR #215, and PR #273's body gave 0.436 s a step from its branch. This times
the page as main exports it.

| File | What |
|---|---|
| `sd.html` | loads the page's `worker.js`, as `index.html` does, waits until it reports ready, generates `?rounds=` images of `?steps=` steps of "a photo of an astronaut riding a horse" (seed 1, guidance 7.5), and posts the worker's own timings: each step, each image from prompt to pixels, and the load from starting the worker to ready. It first retries `requestAdapter` until Chromium has an adapter and refuses a fallback one |
| `sd.py` | serves the exported page with `sd.html` beside it, opens it in headless Chromium with the flags that reach the GPU on Linux, and prints the report |
| `run.sh` | exports the page, then runs two Chromium processes of two 20-step images each, into `results.txt` |

```sh
benchmarks/2026-11-22-sd-browser/run.sh build/release/intellect path/to/sd-v1-5 path/to/chrome OUT_DIR
```

anja: RTX 5070 (driver 595.99.02), Chromium 141.0.7390.37 headless on
Vulkan, the page exported by a release build of main `2390260` with #171's
upload change, which does not change what `intellect export` writes, fp16
weights served from a local server, holding the quiet lock exclusively and
the GPU lock.

| | Process 1 | Process 2 |
|---|---|---|
| Load, worker start to ready (2.1 GB of weights) | 4.84 s | 4.62 s |
| A step, all 40 | 0.429 to 0.433 s | 0.428 to 0.431 s |
| A 20-step image, prompt to pixels | 9.02, 8.99 s | 9.00, 8.99 s |

The first step of each image is as fast as the others. The same step takes
0.219 to 0.220 s in `stable_diffusion.cpp --webgpu` on native Dawn with the
same plans (`benchmarks/2026-11-22-wgsl-buffer-cap/results-models.txt`), so Chromium runs it at
about half the native speed.
