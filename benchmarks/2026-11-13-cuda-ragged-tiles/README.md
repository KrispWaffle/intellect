# Padded CUDA matmul tiles against the handwritten tiles

Card #93: a CUDA matmul tile written as loop transformations, `shared_tile`,
on outputs its tile does not divide. A `Pad` transformation rounds M and N up
to whole tiles; lanes past the output store nothing, and copies into a shared
tile past an operand take its row or column 0. These sweeps time that recipe
against the handwritten tile (`ScheduleKind::CudaMatmul`), which the change
then deleted.

The programs compile at commit `0e27bf8`, kept as the branch
`bench/2026-11-13-cuda-ragged-tiles`, which has both the recipe and the
handwritten tile; later commits have no handwritten tile to compare with.
RTX 5070, CUDA 12.8, Release build, nothing else on the machine. GPU-event
medians of 7 samples after a warm-up, the variant order rotating, every call
compared bit for bit with the scalar stage over two alternating input sets.
Two passes each, fixed beforehand; `passes.log` has their exit codes, row
counts and load.

| File | What |
|---|---|
| `ragged_sweep.cpp` | scalar, both handwritten tiles and `shared_tile(stage, 1)` and `(stage, 4)` on 178 shapes: `--set small`, `edges`, `large`, `batched`, `cited` and `chunks`; `--view right` or `left` reads that operand through a transposed view |
| `run_gpu_passes.sh` | compiles the sweep once and runs each pass under the machine's GPU lock |
| `ragged-pass{1,2}.csv`, `transposed-{right,left}-pass{1,2}.csv` | the passes |
| `analyze_ragged.py` | ratios of recipe to tile over every shape, by what the tile does not divide, by family, and where `Default` picks the tile |
| `analysis.txt`, `analysis-transposed-{right,left}.txt` | its output for the plain, right and left passes |
| `default_tiles.cpp`, `default-tiles-pass{1,2}.csv` | `Default` plans whose tile pads M or N, against the same plans with the handwritten tile of the same size |
| `short-chunks-before.csv` | 20 of the `chunks` shapes one commit earlier (`1432f8b`, an ancestor on that branch), where a last chunk of fewer steps was copied cut to its steps |
| `latency-step-probe.csv` | outputs from 32x80 to 128x80 at K = 108, 111 and 112 |

```sh
INTELLECT=build/release/intellect benchmarks/2026-11-13-cuda-ragged-tiles/run_gpu_passes.sh ragged-pass1 ragged-pass2
SWEEP_ARGS="--set all --view right" INTELLECT=build/release/intellect benchmarks/2026-11-13-cuda-ragged-tiles/run_gpu_passes.sh transposed-right-pass1 transposed-right-pass2
python3 analyze_ragged.py ragged-pass1.csv ragged-pass2.csv
flock /tmp/intellect-gpu.lock build/release/intellect default_tiles.cpp > default-tiles-pass1.csv
```

## Results

Ratios are the recipe's time over the handwritten tile's.

| Operands | Recipe against tile | Shapes | Median | Range | More than 2% slower |
|---|---|---:|---:|---|---:|
| plain | 1 lane against 16x16x16 | 178 | 0.99 | 0.58 to 1.51 | 5 |
| plain | the same, where `Default` picks that tile | 5 | 0.98 | 0.96 to 0.98 | 0 |
| plain | 4 lanes against 64x64x16 | 178 | 0.83 | 0.73 to 1.04 | 2 |
| plain | the same, where `Default` picks that tile | 71 | 0.85 | 0.73 to 0.92 | 0 |
| transposed right | 1 lane against 16x16x16 | 132 | 0.98 | 0.70 to 1.05 | 7 |
| transposed right | 4 lanes against 64x64x16 | 132 | 0.82 | 0.65 to 1.01 | 0 |
| transposed left | 1 lane against 16x16x16 | 132 | 0.99 | 0.66 to 1.04 | 3 |
| transposed left | 4 lanes against 64x64x16 | 132 | 0.96 | 0.73 to 1.09 | 2 |

The passes of a pair agree within 1.6%, 1.5% and 0.9%. `Default` plans ran in
0.81 to 0.98 of the time of the same plans on the handwritten tile.

Two things the first run of the sweep showed:

- A last chunk of one step was slow in the recipe whether or not the tile
  divided the output: 64x65x80 took 0.00197 ms against 0.00137 for the
  handwritten tile, and 65x97x81 1.44 times its time. Cut to the chunk's
  steps, the tile's few elements fell to the block's first 16 threads, so one
  warp loaded a column of the left operand. The copy of a short chunk now
  keeps the whole tile's deal (`0e27bf8`); `short-chunks-before.csv` is the
  state before.
- At a few microseconds the time of a launch steps from about 0.0017 ms to
  between 0.0026 and 0.0030 ms as K grows, whatever M and N are: for the
  recipe between K = 96 and 112, for the handwritten tile between 112 and
  113. That is the 1.51 of 64x112x80 and the 0.58 of 65x113x81. A likely cause,
  read from the compiled code and not timed separately: the compiler unrolls
  the recipe's loop over chunks completely up to six chunks (K = 96) and keeps
  it as a loop from seven (K = 112), and the handwritten tile's up to K = 112.
