# SmolLM2-1.7B in the browser

Card #160. The SmolLM2 chat page could not load SmolLM2-1.7B: the runtime read
its 3.4 GB `smollm.safetensors` into one `ArrayBuffer`, which a browser does
not allocate. `intellect-webgpu.js` now writes each tensor to its GPU buffer as
the bytes arrive, through an 8 MiB staging array, so no part of the page holds
the whole file. The largest buffer the 1.7B page needs is its 201 MB token
table, within the RTX 5070's limits in Chromium.

The page also gave other logits than the terminal program for the same prompt,
on main too: `export_webgpu` stored a float32 input as float16 when that moved
no value by more than 2^-11 of the input's largest one, and SmolLM2's rotary
tables were such inputs. The export now stores a float32 input as float16
only when float16 holds every value bit for bit, so the page computes on the
values the program held. SmolLM2-360M showed the change: on main its page's
16-token hash was `f919c4e84a09e188` and the terminal's `4b83b8ba8007a678`.

| File | What |
|---|---|
| `decode.html` | loads the exported step, decodes greedily from `decode.cpp`'s prompt with the exported tokenizer, hashing every logit as `benchmarks/2026-11-17-narrow-weights/decode.cpp` does, and posts the result |
| `decode.py` | copies `decode.html` into an exported page, serves it, opens it in headless Chromium on the GPU and prints the page's report |
| `results.txt` | three runs of `decode.py` on SmolLM2-1.7B, 32 warm-up tokens and 3 timed rounds of 32 |

```sh
intellect export examples/webgpu/smollm_chat.cpp MODEL_DIR -o PAGE_DIR --context 512
python3 benchmarks/2026-11-19-smollm2-browser/decode.py PAGE_DIR CHROMIUM --tokens 32 --rounds 3
INTELLECT_DAWN=path/to/libwebgpu_dawn.so intellect benchmarks/2026-11-17-narrow-weights/decode.cpp \
  MODEL_DIR --webgpu --context 512 --tokens 32 --rounds 3
```

## Result

anja: RTX 5070 (driver 595.99.02), Chromium 141 headless with the Vulkan
adapter (`--use-angle=vulkan --enable-features=Vulkan
--disable-vulkan-surface`), the page served by Python's `http.server` from
local disk, release build at this card's head, 2026-11-19, each run holding
the machine's quiet lock exclusively.

| | Page in Chromium | `decode.cpp --webgpu` |
|---|---|---|
| Logits hash, 128 steps | `4ae17c146311260c` | `4ae17c146311260c` |
| Loading the 3.4 GB of weights | 4.8 s, 6.6 s, 7.1 s | |
| Decoding, tokens/s | 76 to 81 | 103 to 106 |

The third run used the loader after review, which checks every tensor's size
and the errors of each write. All three runs of the page decoded the same 128 tokens as the terminal program's
six runs in `benchmarks/2026-11-17-narrow-weights/results-webgpu.txt`, with the
same hash. A token takes about 3 ms longer in the page; each run writes its
inputs, submits the stages and maps the logits back through Chromium's GPU
process, which the terminal program does in its own process (inferred, not
profiled).
