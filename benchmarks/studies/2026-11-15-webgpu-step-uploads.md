# Uploads per WebGPU training step

Card #59. `TrainStep` bumped the `version` of every array a step reads, so a
WebGPU kernel uploaded every input on every step, frozen weights included. The
fix writes Adam's bias corrections and the accumulation flag through
`values()` and drops that bump. This folder measures the uploads and the step
time before and after.

| File | What |
|---|---|
| `step_uploads.cpp` | an MLP 784-256-256-10, batch 128, Adam, on WebGPU: `full` trains every layer, `head` only the last one. 3 warm-up steps, then 3 rounds of 50 steps; each round prints uploads, bytes and milliseconds per step, and the last loss |
| `upload_counter.c` | counts `wgpuQueueWriteBuffer` calls and bytes, then forwards each to Dawn |
| `run.sh` | runs `step_before` and `step_after` alternately, 5 times each |
| `results.txt` | its output, without the warnings Dawn prints at start-up |

Build the counter against Dawn and keep the dependency, which `--as-needed`
drops because the counter calls Dawn only through `dlsym`. Link
`step_uploads.cpp` twice, once against each side's release libraries, with the
flags and libraries that `build/release/intellect.toml` lists:

```sh
gcc -O2 -shared -fPIC upload_counter.c -o libupload_counter.so \
  -Wl,--no-as-needed -L$DAWN -lwebgpu_dawn -Wl,-rpath,$DAWN
c++ -O3 -DNDEBUG -std=c++20 -fno-fast-math -ffp-contract=off -Isrc step_uploads.cpp \
  -o step_before <release libraries of 3ca1ea6>
flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock ./run.sh
```

## Results

anja: Ryzen 7 7800X3D, RTX 5070 (driver 595.99.02), Dawn v20261016.190333 on
Vulkan, GCC 15.2.0, release build, `ScheduleMode::Default`. Before is
`3ca1ea6`, after is the fix. 15 rounds per side; every before and after round
printed the same loss bit for bit.

| Model | Uploads per step | Bytes per step | ms per step, median (range) |
|---|---|---|---|
| `head`, before | 24 | 3,036,292 | 0.606 (0.599 to 0.643) |
| `head`, after | 17 | 906,252 | 0.433 (0.430 to 0.476) |
| `full`, before | 58 | 14,510,316 | 2.534 (2.476 to 2.548) |
| `full`, after | 53 | 14,510,116 | 2.481 (2.424 to 2.503) |

With a frozen backbone, the loss kernel and the head's gradient kernel no
longer upload `w1` (802,816 bytes) and `w2` (262,144 bytes): 4 uploads and
2,129,920 bytes. The other 3 uploads and 120 bytes, and the 5 uploads and 200
bytes of `full`, are the two 10-element arrays that
`sparse_categorical_crossentropy` builds, the class indices and the gather
table, which nothing writes. Every array that a full step reads, other than
those two, changes on every step, so `full` uploads the same parameters,
moments, gradients and batch as before.

The 2.13 MB that `head` no longer uploads took 0.17 ms, about 12.5 GB/s. At
that rate the 0.91 MB it still uploads takes about 0.07 ms of the remaining
0.43 ms. The rest is inferred, not profiled: each of the step's 5 kernels
submits its own command buffer and waits for its readback.
