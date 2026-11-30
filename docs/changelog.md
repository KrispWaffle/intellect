---
hide:
  - toc
---

# Changelog

Notable changes to intellect, newest release first. Versions follow
[Semantic Versioning](https://semver.org/); before 1.0, a minor release may change
the public API. Links in parentheses point to the pull requests.

<!-- Record each merged change in the ???+ release "Unreleased" block. To cut a
release, raise VERSION in the root CMakeLists.txt, rename that block to
"<version> - <date>", and change the previous release's ???+ to ???, so it starts
collapsed. -->

???+ release "Unreleased"

    ### Breaking changes

    - The CUDA first-run matmul tuner is gone: `CudaTuneOptions`,
      `CudaJitOptions::tune`, `CudaExecutionOptions::tune`,
      `CudaJitKernel::tuning()` and the `CudaTune*` types are removed. On six
      matmul+bias kernels under `Default` on an RTX 5070 its selection ran
      within 0.7% of the `Default` kernel's time on five and 1.8% slower on the
      sixth, because its tiled candidate is the tile `Default` already plans,
      and its first call took 29 to 65 ms. Programs refuse it. Use the [schedule search](performance.md#schedule-search) instead:
      `search_schedule` for one kernel, or `BEAM=N` or `set_compile_search`
      to search every compile.
    - `CudaOpGradient` is now `CustomGradient`, the rule type that
      `custom_gradient()` takes. ([#318](https://github.com/KrispWaffle/intellect/pull/318))
    - `storage_bytes(type)` is gone, since a u4 element is half a byte:
      `storage_size(type, count)` gives the bytes `count` elements take, and
      `storage_bits(type)` the bits of one.
    - `webgpu_export_directory()` is now `export_directory()`, since `intellect
      export` also writes C. ([#288](https://github.com/KrispWaffle/intellect/pull/288))
    - The CPU JIT compiles C, assembly and LLVM IR kernels with clang only. GCC
      and other compilers are refused with an error that says to install clang:
      the `clang` package on Linux (Ubuntu's `build-essential` ships GCC only),
      Xcode's command line tools on macOS, LLVM's installer on Windows in place
      of MinGW GCC. The CMake settings `INTELLECT_JIT_CC`, `INTELLECT_TEST_CC`,
      `INTELLECT_CLANG` and `INTELLECT_REQUIRE_LLVM` are gone;
      `INTELLECT_JIT_CLANG` names the compiler for the JIT and the tests.
      ([#303](https://github.com/KrispWaffle/intellect/pull/303))
    - C kernels compute `exp`, `log`, `tanh`, `erf`, `sin` and `cos` with
      intellect's own float32 functions instead of the C library's, so their
      results can differ from before by 1 ulp; each is within 1 ulp of the exact
      result over every float32 input. `pow` still calls `powf`, except that a
      constant exponent of 1, 2, -1 or 0.5 is `x`, `x * x`, `1 / x` or a square
      root whatever the compiler.
      A kernel can no longer be named after a name generated C defines, such
      as `intellect_expf`.
      ([#305](https://github.com/KrispWaffle/intellect/pull/305))
    - With `reuse_device_buffers`, a CUDA kernel skips an input whose tensor's
      `version` has not moved since its last upload, as Nerve and WebGPU kernels do
      and CUDA `jit()` functions do for captured tensors, instead of comparing it
      with a host copy. A write through a span kept from an earlier
      `values()` call is no longer uploaded, and a span bound with `bind_input`
      uploads on every run. ([#270](https://github.com/KrispWaffle/intellect/pull/270))
    - `nn::Adam` and `nn::AdamW` take `betas` as one `std::pair<float, float>`, in
      PyTorch's argument order: `Adam(params, lr, {b1, b2}, eps)`. A positional
      `nn::AdamW(params, 3e-4f, 0.01f)` no longer compiles; before, it set `b1` to
      0.01. Saved optimizer states load unchanged. ([#153](https://github.com/KrispWaffle/intellect/pull/153))
    - `kaiming_*` and `xavier_*` read a rank-2 shape as `[out, in]`, as `nn::Linear`
      stores its weight. Code that multiplies `x @ W` creates `W` as `[out, in]` and
      multiplies by `transpose(W)`. ([#190](https://github.com/KrispWaffle/intellect/pull/190))
    - `ScheduleSearchOptions::budget` is a `std::optional` and unset by default, and
      the search has no round limit: it stops after a round that gains less than 2%.
      `compile_timeout` (10 s) bounds each C or LLVM trial compile. The schedule cache
      format is `intellect-schedule-moves-2`. ([#182](https://github.com/KrispWaffle/intellect/pull/182))
    - A kernel name starts with an ASCII letter. An empty `JitOptions::work_root` is
      the system temporary directory, not `./.intellect-jit`. ([#200](https://github.com/KrispWaffle/intellect/pull/200))
    - Downloading an intermediate value of a CPU program throws `std::logic_error`
      once a later value took its storage, as on CUDA. ([#189](https://github.com/KrispWaffle/intellect/pull/189))
    - `CudaTuneMeasurement::tile16` is now `tiled`. The tiled candidate keeps the
      blocks a stage's requested plan has, such as `Default`'s 64x64 tile, so it is not
      always the 16x16 tile. ([#232](https://github.com/KrispWaffle/intellect/pull/232))
    - `StageSchedule::reduction_chunk` is now `row_threads`. Plan printouts and error
      messages say `threads=` instead of `chunk=`. ([#231](https://github.com/KrispWaffle/intellect/pull/231))
    - Fields that nothing in intellect read are gone: `nn::ResidentProgramInfo::state_bytes`,
      and `WebGpuAdapter`'s `vendor`, `driver`, `max_buffer_size` and
      `max_storage_buffers_per_shader_stage`. ([#229](https://github.com/KrispWaffle/intellect/pull/229), [#224](https://github.com/KrispWaffle/intellect/pull/224))
    - `intellect list cache` refuses `--config`. ([#227](https://github.com/KrispWaffle/intellect/pull/227))
    - The relay refuses an upload that is not sent as `application/json`, with HTTP 415.
      Programs that send through `VIZ_RELAY` already use that type. ([#225](https://github.com/KrispWaffle/intellect/pull/225))
    - The Makefile and `tools/build.py` are gone. Build with the CMake presets.
      ([#223](https://github.com/KrispWaffle/intellect/pull/223))
    - `cuda_bench` writes `config.json` schema 7 and `cpu_schedule_bench` schema 2. Both
      name layouts as the library does (`cuda_tree`, `shared_tile`, `unroll_flat`), the
      CPU worker times only `scalar` and the block schedules that block a stage, and
      older captures no longer validate. ([#220](https://github.com/KrispWaffle/intellect/pull/220))
    - `nn::load(path)` keeps F16 and BF16 tensors as f16 and bf16 tensors instead of
      widening them to float32. Optimizers and x86-64 assembly need float32: load with
      `nn::HalfFloats::Widen`, or `widen()` the tensor. `Module::load_state_dict` still
      widens an f16 or bf16 entry into its float32 parameter. ([#257](https://github.com/KrispWaffle/intellect/pull/257))

    ### Added

    - `CudaJitOptions::compile_timeout` and `CompileOptions::cuda.compile_timeout`
      stop an NVRTC compile that runs longer, and the schedule search gives each
      CUDA trial its `compile_timeout`, 10 s by default, as it does C and LLVM
      trials. Both need NVRTC 12.8 or later. NVRTC stops at its next check of the time, which can come seconds
      late; the driver's compile of the PTX at module load stays unbounded.
    - **Inkling-2-Mini example:** `examples/inkling/inkling_chat.cpp` chats
      with Thinking Machines' 26B-parameter mixture of experts in the terminal,
      and `examples/inkling/chat/server.py` serves a chat page around it. The
      model's 20 GB of NVFP4 and MXFP8 experts run from the mapped file, and
      `--gpu-layers BEGIN:END` places a range of layers on a GPU. On a Ryzen 7
      7800X3D it decodes 4.4 positions per second on the CPU alone and 14.3
      with layers 4 to 17 and the output head on an RTX 5070, at context 4096.
      Its logits match transformers 5.24's within 6e-6 of the largest logit on
      a 25-token prompt. See [examples](api.md#examples).
    - **e2m1, e4m3 and e8m0 inputs:** `packed()` keeps the element and scale
      formats NVFP4 and MXFP8 weights are built from: `StorageType::E2M1`, 4-bit
      floats two to a byte in NVFP4's order, `E4M3`, PyTorch's
      `float8_e4m3fn`, and `E8M0`, a power of two a byte. Every one of their
      values is a float32, and C, LLVM, CUDA, Nerve and WGSL kernels widen each
      exactly as they load it, so scales stay ordinary float32 graph math.
      `nn::load` keeps F8_E4M3 tensors as e4m3, and U8 tensors as e2m1 codes or
      e8m0 scales when its `integers` callback names them, since the file does
      not say, so Inkling-2-Mini's NVFP4 and MXFP8 experts load at their own
      size, mapped from the file like the u4 codes; `nn::save` writes them back as F8_E4M3 and U8, and `export_webgpu`
      writes them for the page to upload unchanged.
    - **u8 and u4 inputs:** `packed(shape, StorageType::U4, bytes)` makes an input
      that keeps 4-bit unsigned integers two to a byte, low nibble first as MLX
      packs them, and `StorageType::U8` one to a byte. C, LLVM, CUDA, Nerve and
      WGSL kernels widen each to its integer value as they load it, `nn::save`
      writes them as U8 bytes, and `export_webgpu` writes them for the page to
      upload unchanged. `nn::load(path, halves, floats, integers)` keeps an
      unsigned-integer tensor's bytes as u8 or u4 codes when `integers` asks,
      so MLX's U32 words load as u4 weights, mapped from the file like F16 and
      BF16 and given back to the OS once a GPU holds them, and `nn::dequantize(q, scales,
      biases, group)` computes MLX's affine dequantization in float32. A decode
      step reads the codes where it uses them, so 4-bit weights stream an eighth
      of float32's bytes plus their scales and biases, and `examples/webgpu/smollm.hpp`
      runs weights stored under MLX's names.
    - **`export_c`** writes a whole program as C source, a header and a weights
      file that any C99 compiler builds with no intellect header or library, for
      a C or C++ application to ship: inputs and results are named pointer
      arguments, and captured weights, state and a workspace are blocks the
      caller owns. `nn::step_program` turns an optimizer step into such a
      program, so a training step exports with its parameters and optimizer state
      as state. With the same libm and without fast-math, results match the CPU
      bit for bit; the source turns off fused multiply-adds itself. See
      [Export a program as C](c-export.md). ([#288](https://github.com/KrispWaffle/intellect/pull/288))
    - **`intellect bench --suite`** builds and checks every program in
      `benchmarks/suite/` on the CPU, CUDA, Nerve and WebGPU, records the run per
      machine and commit, prints each change with its noise band (the largest
      spread between runs at one commit), and rewrites a static stats page. The
      suite times GPT-2 and SmolLM2-360M decoding, a Stable Diffusion 1.5 UNet
      step on WebGPU, two training steps, three kernels and the transformer's
      compile, on seeded random weights in the real shapes. A history in a git
      work tree is pulled, committed and pushed by each run, and `bench --page`
      rewrites the page alone. ([#247](https://github.com/KrispWaffle/intellect/pull/247), [#265](https://github.com/KrispWaffle/intellect/pull/265))
    - **`place(tensor, device)`:** a `jit()` function runs each operation on
      the device of the tensors it reads, as llama.cpp's `--n-gpu-layers` does,
      so a model whose weights do not all fit in a GPU's memory runs some
      layers there and the rest on the CPU, with no change to the model's code.
      The function compiles one program for each run of operations on a device
      and hands values between them; resident state stays on the device that
      updates it. `smollm_chat.cpp --gpu-layers N` places SmolLM2's last N
      layers on the GPU, and `BEGIN:END` a range. See
      [one model on two devices](api.md#one-model-on-two-devices). ([#315](https://github.com/KrispWaffle/intellect/pull/315))
    - **Compile memory limit:** every native JIT compile, schedule search trials
      included, runs under `JitOptions::compile_memory_limit`, half the machine's
      memory and at most 16 GiB by default, counted over all the compiler's processes
      on Linux, macOS and Windows. A compile over it fails with an error that names
      the limit and the option that raises it. A compile that times out or exceeds the
      limit names the stage the compiler was working on when the compiler reports it,
      as GCC does. `intellect` applies the limit to its own compile of a C++ file too,
      and `--compile-memory-limit SIZE` sets it. ([#271](https://github.com/KrispWaffle/intellect/pull/271))
    - **Nerve stage timing:** `CompileOptions::nerve.stage_timing`, or
      `NerveOptions::stage_timing`, records each launch's GPU time from timestamps
      the launch descriptors write as they finish, in `timings().stage_ms` and in
      `nerve_timings()` for programs, as CUDA's `stage_timing` does. Off, Nerve
      runs exactly as before. ([#267](https://github.com/KrispWaffle/intellect/pull/267))
    - **GPU stages in `intellect profile`:** a CUDA or Nerve program with stage
      timing on reports each stage's GPU time in the profile's stage rows, which
      the viewer's Hotspots ranks under **Stages**, formerly **Native stages**.
      ([#268](https://github.com/KrispWaffle/intellect/pull/268))
    - `nn::load(path, nn::HalfFloats::Keep, nn::Float32s::RoundToBF16)` rounds a float32
      checkpoint to bf16 as it loads, and the GPT-2 programs take `--bf16`: GPT-2's
      logits stay within 0.72% of the largest one. ([#276](https://github.com/KrispWaffle/intellect/pull/276))
    - A `jit()` call takes f16 and bf16 inputs on C, CUDA, Nerve and WebGPU, with a plan
      for each input storage. ([#277](https://github.com/KrispWaffle/intellect/pull/277))
    - **f16 and bf16 inputs:** `tensor(shape, StorageType::BF16, bits)` makes an input
      that keeps 16-bit patterns, and C, LLVM, CUDA, Nerve and WGSL kernels widen each
      element exactly as they load it, so they read half the bytes and compute in
      float32. `nn::save` writes such tensors as F16 and BF16, and `export_webgpu` writes
      them with their bits for the page to upload unchanged. ([#249](https://github.com/KrispWaffle/intellect/pull/249), [#250](https://github.com/KrispWaffle/intellect/pull/250), [#256](https://github.com/KrispWaffle/intellect/pull/256))
    - **Compile search:** `BEAM=N` in the environment, or `set_compile_search()`,
      makes `Kernel::compile`, `jit()` functions, `Optimizer::compile` and
      `nn::compile_resident` search each kernel's schedules, a stage at a time, with a
      check of each selection against the requested kernel. `compile_search_tally()`
      counts the searches. ([#184](https://github.com/KrispWaffle/intellect/pull/184))
    - **Relay:** `intellect relay` lets a browser open the viewer of a run on another
      machine by typing a code. Programs send their traces to it through `VIZ_RELAY`.
      The relay keeps runs on disk, names, pins and deletes them, can ask for a key
      (`VIZ_RELAY_KEY`), takes uploads over HTTPS, bounds a live run's space with
      checkpoints, and tells a `--notify` URL when a run finishes, stops or stops being
      finite. ([#145](https://github.com/KrispWaffle/intellect/pull/145), [#156](https://github.com/KrispWaffle/intellect/pull/156), [#157](https://github.com/KrispWaffle/intellect/pull/157), [#158](https://github.com/KrispWaffle/intellect/pull/158), [#159](https://github.com/KrispWaffle/intellect/pull/159), [#166](https://github.com/KrispWaffle/intellect/pull/166))
    - **Viewer:** runs of any length, the run a trace came from, charts of steps per
      second, memory and GPU use, a comparison of two runs, value checks that name the
      first kernel with a non-finite output, a graph step as code, search over source
      and IR, the plans a schedule search measured, the planner's stages before fusion,
      a stage's loop nest after each transformation, lowering as a diff, each rule's
      pattern and each pass's time, and a program's passes. ([#144](https://github.com/KrispWaffle/intellect/pull/144), [#154](https://github.com/KrispWaffle/intellect/pull/154), [#155](https://github.com/KrispWaffle/intellect/pull/155), [#160](https://github.com/KrispWaffle/intellect/pull/160),
      [#161](https://github.com/KrispWaffle/intellect/pull/161), [#162](https://github.com/KrispWaffle/intellect/pull/162), [#163](https://github.com/KrispWaffle/intellect/pull/163), [#164](https://github.com/KrispWaffle/intellect/pull/164), [#165](https://github.com/KrispWaffle/intellect/pull/165), [#171](https://github.com/KrispWaffle/intellect/pull/171), [#172](https://github.com/KrispWaffle/intellect/pull/172), [#173](https://github.com/KrispWaffle/intellect/pull/173), [#174](https://github.com/KrispWaffle/intellect/pull/174), [#175](https://github.com/KrispWaffle/intellect/pull/175), [#176](https://github.com/KrispWaffle/intellect/pull/176))
    - `CudaJitKernel::compile_source` compiles a CUDA kernel you wrote yourself, from
      its source, entry name, shapes and launch size, and runs it on device buffers.
      ([#254](https://github.com/KrispWaffle/intellect/pull/254))
    - `NerveKernel::compile_source` runs a hand-written CUDA kernel on Nerve. NVRTC
      refuses an entry that does not take one float pointer per buffer, and the
      entry search skips comments and string literals. ([#261](https://github.com/KrispWaffle/intellect/pull/261))
    - `cuda_op()` runs a CUDA function you wrote yourself as an operation in a graph,
      over other tensors' values and feeding other operations, on CUDA and Nerve,
      with an optional gradient of your own. ([#262](https://github.com/KrispWaffle/intellect/pull/262))
    - `CompileOptions::cuda.compile_cache_directory` turns on the PTX cache for
      kernels and programs. ([#193](https://github.com/KrispWaffle/intellect/pull/193))
    - `intellect list devices` prints a table that fits the terminal, with GPU names
      and memory sizes. ([#186](https://github.com/KrispWaffle/intellect/pull/186))
    - A schedule search step in the viewer opens the source each plan generated, as a
      diff against the requested plan's, and says why the search rejected a plan. ([#258](https://github.com/KrispWaffle/intellect/pull/258))
    - The schedule search can move a CUDA scatter to the walk, which now takes a scatter
      along any axis. ([#280](https://github.com/KrispWaffle/intellect/pull/280), [#281](https://github.com/KrispWaffle/intellect/pull/281))
    - `vjp(output, parameters, cotangent)` differentiates an output of any shape
      against a cotangent of its shape. The gradients section of the API
      reference shows Hessian-vector products and per-example gradients, and the
      `nn` tests check every gradient rule at second order. ([#317](https://github.com/KrispWaffle/intellect/pull/317))
    - `custom_gradient(output, inputs, rule)` gives an expression its own
      gradient. It rejects an input the output does not read, and `gradients()`
      rejects a rule that returns the wrong count or shapes. `relu`, `clamp`,
      `cumsum`, `nn::conv2d` and `cuda_op()` use it. ([#318](https://github.com/KrispWaffle/intellect/pull/318))
    - `jvp(output, inputs, tangents)` is forward-mode differentiation, built by
      differentiating the vjp with respect to its cotangent. It throws, naming
      the node, where a gradient rule is not linear in its upstream gradient.
      ([#319](https://github.com/KrispWaffle/intellect/pull/319))

    ### Changed

    - `CudaJitOptions::reuse_scratch` and `CompileOptions::cuda.reuse_scratch`
      default to `true`, so a verified kernel's scratch bindings share memory when
      their lifetimes allow: the example transformer's logits kernel needs 0.31 MiB of
      scratch instead of 1.76 MiB. Program stages have no scratch and no longer ask
      for it. ([#295](https://github.com/KrispWaffle/intellect/pull/295))
    - `export_webgpu` stores a float32 input as float16 only when float16 holds every
      value bit for bit, so a page computes the logits a native run does. A page's
      float32 weights, such as GPT-2's, now download at full size. ([#275](https://github.com/KrispWaffle/intellect/pull/275))
    - `maximum` and `minimum` split the gradient on a tie and give a NaN's gradient to
      both operands, and `relu` passes the upstream gradient through a NaN input, as
      PyTorch does. ([#149](https://github.com/KrispWaffle/intellect/pull/149), [#190](https://github.com/KrispWaffle/intellect/pull/190), [#204](https://github.com/KrispWaffle/intellect/pull/204))
    - `nn::Adam` and `nn::AdamW` throw `std::invalid_argument` unless both betas are in
      `[0, 1)` and `eps` is finite and nonnegative. ([#149](https://github.com/KrispWaffle/intellect/pull/149))
    - `cumsum` is a log-step scan, so it rounds differently from a running sum, and
      every backend and schedule gives the same bits. ([#213](https://github.com/KrispWaffle/intellect/pull/213))
    - `gradcheck` defaults to `step = 0.003` and `tolerance = 0.002`. ([#199](https://github.com/KrispWaffle/intellect/pull/199))
    - `default_recipe` changes several CUDA and CPU rules after sweeps on a second
      machine. ([#185](https://github.com/KrispWaffle/intellect/pull/185))
    - A C stage function takes only the buffers it reads and the one it writes, as
      `float *restrict`. ([#150](https://github.com/KrispWaffle/intellect/pull/150))
    - A WGSL stage binds at most 8 storage buffers. `export_webgpu` keeps an input in
      float32 when float16 would move a value by more than 2^-11 of its largest value.
      intellect refuses a Dawn library whose `dawn-release.json` names another release.
      ([#201](https://github.com/KrispWaffle/intellect/pull/201), [#205](https://github.com/KrispWaffle/intellect/pull/205))
    - The CUDA test hooks are in every build; `INTELLECT_CUDA_TEST_HOOKS` is gone.
      ([#208](https://github.com/KrispWaffle/intellect/pull/208))
    - The CLI exits with 128 plus the signal number, 130 for SIGINT and 143 for
      SIGTERM, after it stops its child and removes its scratch files. Its cache entries
      and scratch directories are mode 0700. ([#227](https://github.com/KrispWaffle/intellect/pull/227))
    - A JIT module defines its kernel under the internal symbol `intellect_jit_kernel`.
      The generated source and `kernel_name` do not change, but JIT cache keys do, so
      old entries miss once. Generated C no longer declares ints that nothing reads,
      which also changes those kernels' keys. ([#228](https://github.com/KrispWaffle/intellect/pull/228), [#234](https://github.com/KrispWaffle/intellect/pull/234))
    - An assembly kernel's stack frame is capped at 512 KiB. A larger kernel fails at
      `generate` time. ([#228](https://github.com/KrispWaffle/intellect/pull/228))
    - GCC and Clang builds of intellect use `-Wall -Wextra`, and the tests register
      only when intellect is the top-level project. ([#223](https://github.com/KrispWaffle/intellect/pull/223))
    - `examples/basics/jit.cpp` and `program_kernel.cpp` are gone; `simple.cpp` and
      `execution.cpp` cover them. `mnist.cpp` fails when its test accuracy is below 90%.
      ([#226](https://github.com/KrispWaffle/intellect/pull/226))
    - A schedule search cached before this release is searched again once, so a CUDA
      scatter can reach the walk. ([#280](https://github.com/KrispWaffle/intellect/pull/280))

    ### Performance

    - With LLVM, a `jit()` function, an `Optimizer::compile` step and
      `nn::compile_resident` run as one program, as they do with C, instead of a
      kernel per output that recomputes what the outputs share. The example
      transformer's Adam step compiles in 0.32 s instead of 21 s and runs in
      0.165 ms instead of 1.87 ms on a Ryzen 7 7800X3D, and a first compile with
      the search on takes 15 s instead of 91 s; the MNIST step compiles in
      0.08 s instead of 0.5 s and runs in 1.8 ms instead of 4.7 ms. `kernels()` of
      an LLVM function now throws `std::logic_error`, as it does for C, and LLVM
      takes `resident` functions, resident training and in-place states.

    - Below its size threshold, a batched CUDA matmul with 32 or more output rows and
      columns whose right operand is a view, such as attention's per-head QK^T and PV
      over head views, tiles the views in place instead of copying them for a scalar
      matmul: 0.44 to 0.83 of main's time on an RTX 3060 Ti and 0.43 to 0.86 on an
      RTX 5070. ([#348](https://github.com/KrispWaffle/intellect/pull/348))

    - A CUDA matmul that reads a transposed left view in place takes the 32x32 tile
      where the 32x32 rule picks it, instead of the 16x16 tile: 0.58 to 0.90 of
      main's time on an RTX 3060 Ti and 0.71 to 0.94 on an RTX 5070 on the 32 shapes
      it changes. A right view read in place alone keeps the 16x16 tile. ([#347](https://github.com/KrispWaffle/intellect/pull/347))

    - A 2D CUDA matmul copies a transposed left operand and tiles the copy by its
      shape, no longer within card #107's timed extents: where the copy tiles and
      M is 64 or less with a copy of at most 2^21 elements, or K is 1,024 or more
      and N is M or more, below the size threshold too where 16 divides M, N and
      K. 0.49 to 0.97 of main's time on an RTX 3060 Ti and 0.47 to 0.98 on an RTX
      5070 on the 55 shapes it changes. ([#346](https://github.com/KrispWaffle/intellect/pull/346))

    - Below its size threshold, a 2D CUDA matmul of stored operands tiles where 16
      divides M, N and K, K is 128 or more and M x N is 16,384 or more: 0.39 to 0.87
      of its scalar time on an RTX 3060 Ti and 0.62 to 0.90 on an RTX 5070. ([#345](https://github.com/KrispWaffle/intellect/pull/345))

    - WebGPU fuses masked attention: `softmax(matmul(q, k) * c + mask)` or `/ c`,
      with a mask that broadcasts into the scores, runs as one stage that
      stores no scores, and so does an attention over projections with a bias,
      as GPT-2's and CLIP's are. On an RTX 5070, GPT-2's attention over 256
      positions takes 47 µs instead of 93, CLIP's 22 instead of 43 and
      SmolLM2-360M's over 512 recomputed positions 159 instead of 281; on an
      RTX 3060 Ti 292 instead of 435, 104 instead of 154 and 740 instead of
      1,393. A cached decode step's attention stays stored. SmolLM2's `--no-cache` graph masks
      with a copy of the causal rows per grouped query so it fuses too. See
      [attention](webgpu.md#attention).
    - A reduction reads the rows a gather picks straight from the table when it
      is the gather's only reader, as in `sum(gather(table, ids) * x, {2})`,
      instead of a stage storing the rows as float32 first. A mixture of
      experts' mat-vec over 8 of 128 NVFP4 matrices of `[2304, 2304]` takes
      0.91 ms on a Ryzen 7 7800X3D against 5.71 ms, and 0.159 ms on an RTX 5070
      against 0.733 ms; a stored gather, such as one with two readers, is
      unchanged. See [gathered rows](performance.md#gathered-rows).
    - C split sums vectorize at the full register width. clang's SLP vectorizer
      started at the pairwise additions that combine a sum's partial sums and
      ran the whole loop two floats wide; the JIT now compiles C with
      `-mllvm -slp-vectorize-hor=false`, and `intellect_e4m3` decodes without a
      branch, so 8 partial sums take a `ymm` and 16 a `zmm`. On a Ryzen 7
      7800X3D, one thread, row sums of 16 to 4,096 terms took 0.57 to 0.88 of
      their time, and SmolLM2-360M's CPU decode went from 52 to 54.5 tokens per
      second. Results keep their bits. See
      [the vectorizer and the partial sums](performance.md#the-vectorizer-and-the-partial-sums).
    - A resident `jit()` function updates a tensor in place when its new value
      is a `scatter` or `scatter_add` into it, as a decode step's key and value
      caches are: the tensor has one buffer instead of two, and the scatter
      writes only the rows its ids name. On a Ryzen 7 7800X3D a step that
      writes one row into each of 16 caches of `[8, 4096, 128]` takes 0.013 ms
      instead of 12.4 ms and holds 256 MiB less, and a decode of
      SmolLM2-360M's shape at context 512 runs at 59.9 tokens per second
      instead of 52.5. C and WebGPU programs do this by default. CUDA and
      Nerve programs do it when `FunctionOptions::in_place_states` asks: they
      then hold 256 MiB less of an RTX 5070's memory for those caches, but
      there a copy costs about a launch and leaves the cache where the
      attention reads it fastest, and the same decode ran at 312 tokens per
      second in place against 347. Results keep their bits. See
      [states updated in place](api.md#states-updated-in-place). ([#332](https://github.com/KrispWaffle/intellect/pull/332))
    - `nn::load` maps the checkpoint file on Linux and macOS instead of reading
      it, as llama.cpp does, and a CUDA, Nerve or WebGPU kernel or program that
      keeps its copy of a mapped tensor asks the OS to take the tensor's host
      pages back, unless the tensor was ever written. With SmolLM2-1.7B's bf16
      weights on an RTX 5070, a CUDA decode's process peaks at 0.74 GiB of host
      memory instead of 3.79 GiB, and one with 12 of 24 layers
      [placed](api.md#one-model-on-two-devices) on the GPU at 2.49 GiB instead of
      3.99 GiB, with tokens per second in the same range. A loaded tensor stays
      readable, and a float32 one writable: a write changes the process's copy,
      never the file. A file
      must not be truncated or overwritten in place while tensors loaded from
      it are alive, though `save` over it is safe. See
      [checkpoint files](api.md#checkpoint-files).
      ([#320](https://github.com/KrispWaffle/intellect/pull/320))
    - A schedule search compiles a batch's new C, LLVM and assembly plans at once,
      `ScheduleSearchOptions::compile_jobs` at a time (a quarter of the hardware
      threads, 1 to 4), then checks and times them one at a time as before: a first C
      search of the transformer example's compiles drops from 78 s to 48 to 50 s on a
      20-thread i7-12700. Each trial's compilers hold a quarter of
      `compile_memory_limit`, whatever the job count, and the schedule cache's key
      changes, so selections stored before are searched again. CUDA plans still
      compile one at a time.
      ([#291](https://github.com/KrispWaffle/intellect/pull/291))
    - A CUDA program, such as a training step or a `jit()` function, compiles its
      stages as one NVRTC translation unit and loads one module. A 305-stage Adam step
      compiles in 1.7 s instead of 6.2 s on an empty driver cache and in 0.15 s instead
      of 1.7 s on a warm one (RTX 3060 Ti). ([#294](https://github.com/KrispWaffle/intellect/pull/294))
    - A CUDA `jit()` function's shape specializations share one context and one
      device copy of each captured tensor. GPT-2 at a second prompt length adds 294 MiB
      instead of 734 MiB, or 871 MiB without a given context (RTX 3060 Ti). ([#293](https://github.com/KrispWaffle/intellect/pull/293))
    - C kernels' math functions vectorize, and a sum whose terms call one splits
      into 8 partial sums: on a Ryzen 7 7800X3D, one thread, softmax ran 1.88
      times as fast, log-softmax 1.58, gelu_tanh 1.22 and silu 3.26.
      ([#305](https://github.com/KrispWaffle/intellect/pull/305))
    - The CPU JIT compiles a C kernel or program as several files at once, at most
      one per CPU, split between kernels and before stage functions. On a Ryzen 7
      7800X3D a two-layer transformer's training step compiles in 683 ms, against
      3,532 ms in one file with clang and 2,315 ms with GCC, and its forward
      kernel in 140 ms, against 821 and 648 ms. Only a kernel whose source is what
      the renderer writes for its plan splits.
      ([#304](https://github.com/KrispWaffle/intellect/pull/304))
    - On x86-64 the CPU JIT compiles C with `-march=native -fno-unroll-loops`, and
      without AVX-512 with `-mtune=generic` as well, with the same bits. The
      transformer's training step runs in about 0.6 of the time on one thread on a
      Ryzen 7 7800X3D (AVX-512), and 0.77 on an Intel Core i7-12700 (AVX2) with
      clang 18, where C is tuned generically: Alder Lake's tuning ran its
      two-row matmuls up to 1.8 times as long. Against main's GCC JIT, the large
      2-D matmuls and the step run in 0.16 to 0.83 of main's time on both CPUs,
      the matmuls with main's bits. LLVM IR keeps the base instruction set, on which its matmuls run
      faster. The module cache key records the CPUID bits that change what
      `-march=native` generates, so a cache shared between machines never loads
      a module built for instructions the CPU lacks, and a hybrid CPU's core
      types share records. Where cores differ in those bits, C keeps the base
      instruction set.
      ([#304](https://github.com/KrispWaffle/intellect/pull/304))
    - Re-measured with clang, `Default` splits a C or LLVM sum or mean from 16
      terms instead of 32, into 8 partials or 16 from 128 terms; the 32 partials
      from 1,024 terms are gone. A matmul takes 4 lanes at any K from 4 outputs,
      and on x86-64 without AVX-512 a C matmul takes a second row of lanes only
      where one matrix of its right operand holds 65,536 elements or more:
      below 16,384 two rows ran 1.44 to 1.90 times as long on an i7-12700, and
      at 512^3 and 1024^3 in 0.73 and 0.64 of the time. The threads
      cut, the bf16 load, the store-or-recompute costs, the select arms and the
      compile memory limit stay. Sums and means of 16 to 31 terms and of 1,024 or
      more add in another order, so they can round differently; matmul lanes
      keep their bits.
      ([#304](https://github.com/KrispWaffle/intellect/pull/304))
    - On Linux x86-64 the CPU JIT loads the compiler's objects in memory instead of
      linking a shared library, so a cache miss skips the linker: the first `jit()` call
      of a layer norm and log-softmax drops from 66.7 to 58.0 ms with GCC and from 131.7
      to 109.4 ms with clang. `JitOptions::shared_library` links and loads a shared
      library as before, for gdb and profilers; Windows and macOS always do. ([#266](https://github.com/KrispWaffle/intellect/pull/266))
    - CUDA kernels check an input's `version` instead of comparing it with a host
      copy: a run over 1 GiB of float32 weights went from 38.9 to 3.0 ms on an
      RTX 5070, the time of its kernels, and holds 1 GiB less host memory. ([#270](https://github.com/KrispWaffle/intellect/pull/270))
    - A WebGPU upload waits for the queue whenever 64 MiB of writes are in flight, so
      Dawn no longer holds a staging copy of every input of a first run: the benchmark
      suite's Stable Diffusion step peaks at 3.9 GB of host memory instead of 10.3 GB.
      ([#289](https://github.com/KrispWaffle/intellect/pull/289))
    - A WebGPU page writes each tensor to its GPU buffer as the bytes arrive, so it
      loads weights larger than one `ArrayBuffer`, such as SmolLM2-1.7B's 3.4 GB.
      ([#275](https://github.com/KrispWaffle/intellect/pull/275))
    - WebGPU widens an f16 or bf16 element that a workgroup's invocations share once,
      into workgroup memory, and f16 without a branch, so Stable Diffusion's step runs
      as fast with its fp16 weights kept as with float32: 0.224 s on an RTX 5070,
      against 0.40 s before. `stable_diffusion.cpp` keeps them, and `--f32` widens
      them. ([#273](https://github.com/KrispWaffle/intellect/pull/273))
    - Under `Default`, WebGPU runs attention with heads up to 80 wide as one stage
      that stores no scores. ([#215](https://github.com/KrispWaffle/intellect/pull/215))
    - CPU programs plan storage by value lifetime, as CUDA programs do, and `jit()`
      frees its trace placeholders once the plan is built. ([#189](https://github.com/KrispWaffle/intellect/pull/189), [#210](https://github.com/KrispWaffle/intellect/pull/210))
    - Generated C for a 1,600-stage chain no longer grows with stages times buffers,
      and GCC vectorizes elementwise stages. ([#150](https://github.com/KrispWaffle/intellect/pull/150))
    - A value that one node reads twice counts as one consumer, so `transpose(d * d)`
      is one stage. ([#151](https://github.com/KrispWaffle/intellect/pull/151))
    - A WebGPU training step uploads only the arrays that changed. ([#179](https://github.com/KrispWaffle/intellect/pull/179))
    - `cumsum` takes about n log2 n additions per row instead of n^2. ([#213](https://github.com/KrispWaffle/intellect/pull/213))
    - With GCC 13 and 14, C matmuls whose lanes span a whole row run 3 to 8 times
      as fast: generated C turns GCC's loop vectorizer off, before GCC 15, in a stage
      whose lanes all read one value. ([#242](https://github.com/KrispWaffle/intellect/pull/242))
    - FMA contraction and CUDA tensor cores were measured and stay off; the records are
      in `benchmarks/`. ([#181](https://github.com/KrispWaffle/intellect/pull/181), [#214](https://github.com/KrispWaffle/intellect/pull/214))
    - Planning a WGSL stage that reads many buffers is quadratic instead of cubic: a
      400-input stage plans in 246 ms instead of 2,453 ms in a debug build. ([#231](https://github.com/KrispWaffle/intellect/pull/231))
    - `generate()` validates a plan twice instead of three times, and lowering
      fingerprints nodes instead of building strings. A tiled 1024³ CUDA
      `generate_cuda` takes 31 ms instead of 56 ms in a debug build. ([#234](https://github.com/KrispWaffle/intellect/pull/234))
    - A CUDA compile with default options checks its launches without rendering the
      source, so preparing a tiled 1024³ matmul takes about 2 ms instead of 31 ms.
      `run_into` skips the stream syncs it does not need. ([#232](https://github.com/KrispWaffle/intellect/pull/232))
    - Under the compile search, the schedule cache keeps the verdict of a multi-stage
      kernel's check, so a warm compile runs neither kernel, and a budget of 0 compiles
      nothing. A resident function finds `write_back` overlaps in linear time.
      ([#229](https://github.com/KrispWaffle/intellect/pull/229))
    - The CLI waits for a child process on a thread instead of polling every 5 ms, and
      the tracer stops recording past its 2,000-kernel limit. ([#227](https://github.com/KrispWaffle/intellect/pull/227), [#225](https://github.com/KrispWaffle/intellect/pull/225))
    - A 2D CUDA matmul whose left operand is a transposed view copies that operand and
      tiles the copy where the size threshold tiles it, with M up to 64, N up to 1,024
      and K up to 16,384: 0.44 to 0.93 of the time on an RTX 3060 Ti. The 32x32 tile
      needs 17 or more of its blocks. ([#246](https://github.com/KrispWaffle/intellect/pull/246))
    - One rule decides whether a plan stores a value its loops would evaluate more than
      once per element or evaluates it in each, from what evaluating it costs on the
      backend and how many times the loops read it. `max_pool2d`'s backward takes 4
      stages instead of `k * k + 4`, 1.05 to 13.9 times as fast on C, LLVM, CUDA and
      WebGPU and 0.84 to 0.92 on assembly; CUDA stores a value a
      reduction rereads that divides, and SmolLM2-1.7B decodes 126 instead of 98 tokens/s
      on an RTX 5070. ([#272](https://github.com/KrispWaffle/intellect/pull/272))
    - A CUDA scatter along the first axis of a tall table of rows of 1 to 8 elements, such as
      a small embedding's table gradient over a large vocabulary, walks the id positions with
      a thread per column of a group of rows: 0.02 to 0.67 of the time on an RTX 3060 Ti, bit
      for bit the same. ([#259](https://github.com/KrispWaffle/intellect/pull/259))
    - A scatter's select at each id position computes its sum only where it takes it, so
      the CUDA walk loads a position's value only where the id names its row: 0.55 and 0.68
      of the time on `[524288, 8]` with 1,024 ids on an RTX 3060 Ti and an RTX 5070, bit
      for bit the same. ([#279](https://github.com/KrispWaffle/intellect/pull/279))
    - The CUDA walk takes a scatter along any axis, with 4 to 4,096 ids and up to 2^23
      elements, wherever it won on both an RTX 3060 Ti and an RTX 5070: 490 timed shapes,
      at 0.01 to 0.90 of today's kernel's time, such as `[8, 50257]` along its second axis.
      ([#286](https://github.com/KrispWaffle/intellect/pull/286))

    ### Fixed

    - The schedule cache returned a search's selection to a search with another
      `beam` or `compile_timeout`, and under the compile search it kept a
      multi-stage kernel whose check compile timed out as `rejected`, so that
      kernel stayed unsearched after the machine was quiet again. The cache key
      now covers `beam` and the search's, native and CUDA compile timeouts, and a
      check whose kernel did not compile stores nothing.
      ([#364](https://github.com/KrispWaffle/intellect/pull/364))
    - Several threads asking for WebGPU adapters at once, through
      `webgpu_adapters()`, `webgpu_availability()` or a first compile, could
      crash the process in Dawn's Vulkan adapter discovery. Adapter requests
      now take turns. ([#358](https://github.com/KrispWaffle/intellect/pull/358))
    - A CUDA shared matmul tile with padded rows or columns and lanes along
      another loop axis computed wrong values: under `unroll(0,2)` on the
      batch of a 16x16 tile of `[4,17,17]`, which `schedule_moves` proposes,
      both lanes read the second batch's matrix and the second lane clamped
      to its first row. Each lane now reads its own matrix. Lanes that step a
      padded operand both along its padded axis and outside it are rejected
      when the plan is rendered, and a padded reduction tile now takes lanes
      outside its padded axis too. ([#361](https://github.com/KrispWaffle/intellect/pull/361))
    - A WebGPU min or max of 64 or more terms over trailing axes, which
      `Default` runs as a workgroup tree, could return `-0` where `Baseline` returns `+0`, or
      another NaN than the first: every invocation started from the first
      term, and the tree broke a tie toward the higher invocation instead of
      the later term. Each invocation now carries the step of its selection
      through the tree, so `Default` matches `Baseline` bit for bit. On an
      RTX 5070 a call costs the same at `[1, 64]`, `[256, 4096]` and
      `[1024, 1024]` and 0.8% to 2% more at `[1, 1048576]` in seven of eight
      pairs (8.8% in one). On an RTX 3060 Ti, a call with the fold's first
      form cost a few percent to about 10% more at the middle two shapes
      ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-29-wgsl-minmax-tree.md))
      (#214).
    - On an RTX 50 series GPU, a Nerve run whose kernel raised a warp error,
      such as a trap or a misaligned access, reported success with a wrong
      result, and the error reached the next run about 17 ms later. The
      channel now waits for the launches' own releases before a run
      completes, as libcuda's does, instead of for the GPU to go idle, and
      the run reports its own error. A one-launch run takes about 0.6 µs less
      on the RTX 3060 Ti and 0.7 to 0.9 µs more on the RTX 5070.
    - A Nerve error an SM raises, error 13, such as `__trap()`, a misaligned
      access, or a shared or local access out of range, names the warp error,
      the offset of the instruction that raised it in its stage's code and the
      address it accessed, from the SM error state RM keeps. Before, it named
      only the stage.
    - A Nerve error for an access to an unmapped address says it hit "the page
      at" the address the GPU reports, since the MMU records the 4 KiB page,
      not the address the kernel used.
    - `CudaJitKernel::availability()` reports a driver that rejects NVRTC's PTX as
      unavailable, naming both versions, so CUDA tests skip with 77 instead of failing
      every compile. A driver older than NVRTC is checked with one load, because some
      NVRTC releases write the previous release's PTX ISA. ([#292](https://github.com/KrispWaffle/intellect/pull/292))
    - The module cache's trim deletes the `<16 hex>.ptx-cache` files and `.tmp-`
      directories that the PTX cache wrote before it used the module cache. ([#292](https://github.com/KrispWaffle/intellect/pull/292))
    - `intellect --cache-dir DIR` could delete the user's files in `DIR`. ([#147](https://github.com/KrispWaffle/intellect/pull/147))
    - `intellect file.cpp` compiles the file before any header the CLI adds, so a
      macro defined before the first include takes effect. ([#195](https://github.com/KrispWaffle/intellect/pull/195))
    - `set_cpu_threads` is capped at the CPU count, and a forked child gets its own
      thread pool. ([#152](https://github.com/KrispWaffle/intellect/pull/152))
    - On ELF, a host's exported functions no longer take a JIT module's internal calls.
      ([#200](https://github.com/KrispWaffle/intellect/pull/200))
    - `Default` plans failed for some graphs: a CUDA convolution whose input draws
      random numbers, a stored value inside a fused epilogue, and a boundary that a
      fused epilogue reads. ([#180](https://github.com/KrispWaffle/intellect/pull/180), [#205](https://github.com/KrispWaffle/intellect/pull/205), [#216](https://github.com/KrispWaffle/intellect/pull/216))
    - The compile search searched a multi-stage kernel as one when its stages planned
      differently a second time. ([#209](https://github.com/KrispWaffle/intellect/pull/209))
    - `nn::load` bounds a safetensors header, and `nn::save` flushes before the rename.
      ([#191](https://github.com/KrispWaffle/intellect/pull/191))
    - A training step through `CompileOptions` can use the PTX cache, a damaged PTX
      cache entry compiles again, and only compared inputs over 256 KiB are pinned.
      ([#193](https://github.com/KrispWaffle/intellect/pull/193))
    - The exported WebGPU runtime rejects an input of the wrong length, keeps two
      kernels' scratch layouts apart, and reads compressed downloads whole. ([#201](https://github.com/KrispWaffle/intellect/pull/201))
    - The viewer shows the IR each backend renders, keeps a trace when no port is free,
      answers only `localhost`, and serves each client on its own thread. ([#192](https://github.com/KrispWaffle/intellect/pull/192))
    - `kernel_analysis` printed `schedule=scalar` for stages `Default` tiled or
      unrolled; it prints each stage's transformations. ([#218](https://github.com/KrispWaffle/intellect/pull/218))
    - `Default`, and sometimes `Baseline`, rejected their own plan when two stages read
      an `expand` of a stored value, as a layer norm's gradient does. ([#222](https://github.com/KrispWaffle/intellect/pull/222))
    - A padded CUDA nest made only of lanes crashed, and the IR verifier rejected a
      valid padded-lane plan and took exponential time on a DAG-shaped index.
      ([#228](https://github.com/KrispWaffle/intellect/pull/228))
    - Freeing a long chain of `relu`, `clamp` or `cumsum` nodes overflowed the stack.
      `nn::load` rejects a tensor name that is not valid UTF-8, as `nn::save` does.
      ([#219](https://github.com/KrispWaffle/intellect/pull/219))
    - `intellect file.cpp`: concurrent first builds of one file could delete each
      other's program, builds that no index selects escaped the cache size limit, a
      GCC `-flto` program ran as a kernel file, a retargeted header symlink kept a
      stale cache hit, `PATH` could gain the current directory, and an empty `export`
      passed. ([#221](https://github.com/KrispWaffle/intellect/pull/221))
    - Ctrl+C or SIGTERM between build steps killed the CLI without cleanup or was lost,
      `doctor` aborted on Ctrl+C, and a failed `--viz` command left its temporary
      directory. ([#227](https://github.com/KrispWaffle/intellect/pull/227))
    - The JIT module cache compiled again in every process a kernel whose source has
      `include` or `import` inside a word, such as `embedding_lookup`. ([#229](https://github.com/KrispWaffle/intellect/pull/229))
    - Relay pages lost each metric's kind, one busy answer or slow send ended live
      viewing, and `profile --viz` ignored `VIZ_CHECK`. The relay also gained request
      deadlines and draws its codes from `std::random_device`. ([#225](https://github.com/KrispWaffle/intellect/pull/225))
    - `export_webgpu` rejects one tensor under two runtime names, and a state that a
      page may set keeps its starting value. A failed browser load leaves no error
      scope on the device, and the example pages show the error and stay disabled.
      ([#224](https://github.com/KrispWaffle/intellect/pull/224))
    - A CUDA program's `timings().nvrtc_cache_hit` was always false. ([#232](https://github.com/KrispWaffle/intellect/pull/232))
    - The Benchmarks workflow's CPU capture failed on every run, and the A/A runner
      asked `cuda_bench` for policies it no longer has. ([#220](https://github.com/KrispWaffle/intellect/pull/220))
    - The AOT matmul kernel and the numeric corpus compiled without their strict float
      flags, and some tests wrote into the source tree. ([#223](https://github.com/KrispWaffle/intellect/pull/223))
    - The viewer showed no schedule search for a `Kernel::compile` kernel of several
      stages, and showed its plan from before the compile search. Each stage now has
      its search, and the kernel shows the plan that runs. ([#240](https://github.com/KrispWaffle/intellect/pull/240))
    - The viewer's Metrics tab scrolled sideways and cut off cards in a window narrower
      than its header, left holes in rows of training and system cards, and drew
      negative values on the axis of a metric at 0. ([#258](https://github.com/KrispWaffle/intellect/pull/258))
    - The IR verifier accepted a CPU scatter or CUDA walk stage whose descriptor dealt its
      copy over a block's threads, which would race on one another's elements. ([#278](https://github.com/KrispWaffle/intellect/pull/278))
    - The viewer left out a schedule search's batch that the budget ended, though the
      plans it had compiled or rejected counted as measured or rejected. It now lists
      them, untimed, under a batch marked as ended by the budget. ([#335](https://github.com/KrispWaffle/intellect/pull/335))
    - A child that another thread started while viz uploaded to a relay kept that
      connection open. On Linux and the BSDs viz's sockets are now close-on-exec from
      the moment they are created. On Windows, viz initializes COM before it opens a
      browser with `ShellExecuteW`, as Microsoft asks. ([#335](https://github.com/KrispWaffle/intellect/pull/335))
    - `validate_plan` rejects a `Group` of a reduction of one term on every backend.
      Before, a CUDA tree of a min or max over one term rendered with no tree:
      every block of a split stored the output, and the counter and partials it
      declared stayed unused. The value was right. WGSL threw only at render, and
      the schedule search proposed such trees.

    ### Testing and CI

    - Tests draw their random inputs in the order they are written, so a GCC
      build and a clang build test the same numbers; before, nine numeric corpus
      cases and twelve strict schedule cases drew different inputs in each. `webgpu.hardware` holds
      `conv2d_padded_bias`, whose sums the shader compiler fuses, to the
      rounding bound of its sums, so a clang build passes. ([#357](https://github.com/KrispWaffle/intellect/pull/357))
    - Exported pages run in headless Chromium on machines with a GPU. ([#211](https://github.com/KrispWaffle/intellect/pull/211))
    - `codegen.fuzz` draws convolutions, math functions and softmax, and its graph
      fuzzer compares bits. ([#199](https://github.com/KrispWaffle/intellect/pull/199), [#212](https://github.com/KrispWaffle/intellect/pull/212))
    - Checks fail when the path they check is skipped or built differently. ([#198](https://github.com/KrispWaffle/intellect/pull/198))
    - `tools.suite_policy` fails when `docs/testing.md` does not name a registered
      test. ([#218](https://github.com/KrispWaffle/intellect/pull/218))
    - The slow CUDA tests share one context, and the PyTorch optimizer tests run with
      `INTELLECT_TORCH_PYTHON`. ([#178](https://github.com/KrispWaffle/intellect/pull/178), [#183](https://github.com/KrispWaffle/intellect/pull/183))
    - CUDA tests and benchmark checks poison each output before its launches, and the
      execution, nn and PyTorch checks read results through poisoned buffers, so a
      kernel that writes nothing fails. ([#233](https://github.com/KrispWaffle/intellect/pull/233), [#226](https://github.com/KrispWaffle/intellect/pull/226))
    - Schedule, codegen and compile-search checks count coverage exactly, and the
      native search tests take times from a test clock, so load cannot fail them.
      ([#230](https://github.com/KrispWaffle/intellect/pull/230))
    - `webgpu.pages` opens the WebGPU example pages in headless Chromium with loads
      that fail. ([#224](https://github.com/KrispWaffle/intellect/pull/224))
    - CI uploads every test work directory, installs PyTorch in one job, and runs every
      runnable test on Windows. ([#223](https://github.com/KrispWaffle/intellect/pull/223))

??? release "0.4.0 - 2026-11-13"

    ### Breaking changes

    - `ScheduleMode::Default` is the default of `GenerateOptions`,
      `GraphCompileOptions` and `plan_stages`, so programs get the optimized plans
      without asking. Set `schedule = ScheduleMode::Baseline` for the 0.3.0 plans.
      ([#121](https://github.com/KrispWaffle/intellect/pull/121))
    - `ScheduleMode::Fast` is removed. `Default` reorders sums and means on CUDA, as it
      already did on C, LLVM and WebGPU: they may round differently from `Baseline`,
      everything else matches it bit for bit, and repeated calls agree bit for bit.
      `Baseline` is the only mode that keeps every bit. A long sum, or one whose terms
      cancel, can differ visibly: one sum of 1,048,575 terms differed by about 1,400
      ulps. ([#139](https://github.com/KrispWaffle/intellect/pull/139))
    - A stage's schedule is a list of loop transformations, `StageSchedule::transforms`.
      `ScheduleKind` keeps `Scalar`, `CudaTreeRow`, `CpuScatter` and `CudaScatter`. The
      kinds `CudaMatmul`, `CpuOutputBlock`, `CudaReduction`, `CudaTreeReduction`,
      `CudaRow`, `WgslTreeReduction`, `CpuSplitSum` and `CpuOutputLanes` are gone, with
      `StageSchedule`'s tile, `output_block`, `reduction_blocks` and `lane_axis` fields
      and the operand fields of `KernelLaunch`. Write an explicit plan with
      `unroll_flat`, `unroll_axis`, `group_sum`, `shared_tile`, `reduction_tile` or
      `tree_reduction_schedule`. ([#123](https://github.com/KrispWaffle/intellect/pull/123), [#133](https://github.com/KrispWaffle/intellect/pull/133), [#135](https://github.com/KrispWaffle/intellect/pull/135), [#139](https://github.com/KrispWaffle/intellect/pull/139), [#140](https://github.com/KrispWaffle/intellect/pull/140), [#142](https://github.com/KrispWaffle/intellect/pull/142))
    - `cuda_bench --schedule` no longer takes `scalar32-reduction` or
      `staged32-reduction`, and its `config.json` is schema 6. ([#139](https://github.com/KrispWaffle/intellect/pull/139), [#142](https://github.com/KrispWaffle/intellect/pull/142))
    - `nn::dropout` takes its seeds from `default_generator()`, so masks differ from
      0.3.0 for the same `manual_seed`. ([#132](https://github.com/KrispWaffle/intellect/pull/132))
    - Examples live in topic folders (`basics/`, `codegen/`, `training/`, `webgpu/`,
      `benchmarks/`) and run through the CLI, as in
      `intellect examples/basics/simple.cpp`. Only the benchmark workers are still
      CMake targets, and `examples/gpt2.cpp` is removed. ([#118](https://github.com/KrispWaffle/intellect/pull/118))

    ### Added

    - **Loop transformations:** a stage runs a nest of typed axes, which
      `loop_nest(stage)` returns, and its schedule records the transformations applied
      to it: `Split`, `Unroll`, `Group`, `Local`, `Share` and `Pad`. One lowering turns
      the nest into code for C, LLVM, CUDA and WebGPU, and a plan prints its schedule
      as `schedule=split(0,64)+unroll(0,8)`. They replace the handwritten CPU block,
      CUDA tile and CUDA reduction kernels. ([#123](https://github.com/KrispWaffle/intellect/pull/123), [#128](https://github.com/KrispWaffle/intellect/pull/128), [#134](https://github.com/KrispWaffle/intellect/pull/134), [#135](https://github.com/KrispWaffle/intellect/pull/135), [#136](https://github.com/KrispWaffle/intellect/pull/136), [#140](https://github.com/KrispWaffle/intellect/pull/140),
      [#142](https://github.com/KrispWaffle/intellect/pull/142))
    - **The default recipe:** `default_recipe` in `src/compiler/recipe.cpp` picks every
      transformation `Default` applies, as an ordered list of rules with each threshold
      beside the measurement that set it. ([#141](https://github.com/KrispWaffle/intellect/pull/141))
    - **Schedule search:** `search_schedule` measures a kernel's plan against other
      schedules on C, LLVM and CUDA and returns the fastest it found, within a time
      budget and with a cache on disk. It moves one transformation at a time, so it
      reaches plans no rule names. A `Baseline` kernel keeps every bit, and a `Default`
      kernel may come back with its sums reordered within a rounding bound. ([#122](https://github.com/KrispWaffle/intellect/pull/122),
      [#143](https://github.com/KrispWaffle/intellect/pull/143))
    - **WebGPU:** `FunctionOptions::resident` works on a WebGPU device, where a `jit()`
      function runs as one program and keeps its state on the GPU ([#129](https://github.com/KrispWaffle/intellect/pull/129)).
      `export_webgpu` takes state, so an exported page keeps it on the GPU too ([#131](https://github.com/KrispWaffle/intellect/pull/131)).
      `examples/webgpu/smollm_chat.cpp` chats with SmolLM2-Instruct in the terminal and
      the browser ([732c82d](https://github.com/KrispWaffle/intellect/commit/732c82d)) and decodes with a key and value cache ([#130](https://github.com/KrispWaffle/intellect/pull/130)).
    - **Checkpoints:** `nn::Generator` and `nn::Batches` have `state_dict()` and
      `load_state_dict()`. Saved with the model and optimizer, they let a resumed run
      continue its dropout masks and shuffles bit for bit. ([#132](https://github.com/KrispWaffle/intellect/pull/132))
    - **Examples:** an e-means training example under `examples/training/`. ([#118](https://github.com/KrispWaffle/intellect/pull/118))

    ### Changed

    - The CPU JIT compiles C with `-fno-math-errno`. Under clang, `pow(x, 0.5f)` then
      compiles to a square root: it is 1 ulp from glibc's `powf` on some inputs and
      gives `+NaN` where `powf` gave `-NaN`. Every JIT cache key changes. ([#117](https://github.com/KrispWaffle/intellect/pull/117))
    - C and LLVM matmuls follow one rule in place of the per-backend tables: lanes
      along a row wherever 8 divides N, else 4 lanes from K = 32. A 2D CUDA matmul
      tiles from `M * N * K` of 2^24, as a batched one does. ([#141](https://github.com/KrispWaffle/intellect/pull/141))
    - A `JitKernel` holds its scratch buffers from `compile` until it is destroyed,
      instead of only during a run. ([#125](https://github.com/KrispWaffle/intellect/pull/125))
    - WebGPU plans store an elementwise value that a reduction reads more than once per
      element; a Stable Diffusion step's scratch grows from 3.42 to 3.46 GB. ([#119](https://github.com/KrispWaffle/intellect/pull/119))

    ### Performance

    - Scatters and gather's table gradient no longer compare every id with every table
      element. An embedding gradient at `[8000, 64]` with 1024 ids went from 224.1 to
      0.088 ms in C, and at `[50257, 768]` from 118.3 to 0.419 ms on CUDA. ([#115](https://github.com/KrispWaffle/intellect/pull/115))
    - C and LLVM run batched and broadcast matmuls in output blocks: a
      `[1,1024,1024]` matmul went from 2388-2751 to 312-317 ms in C on one thread,
      and attention's `[12,512,64] x [12,64,512]` from 332 to 23-24 ms in LLVM. ([#116](https://github.com/KrispWaffle/intellect/pull/116))
    - With `-fno-math-errno` clang vectorizes loops that call `sqrt`:
      `m / (sqrt(v) + 1e-8)` over 2^20 elements went from 1.325 to 0.335 ms. GCC
      gains nothing measurable. ([#117](https://github.com/KrispWaffle/intellect/pull/117))
    - WebGPU computes matmuls and convolutions in output blocks of up to 8 by 4: a
      Stable Diffusion step went from 1.31 to 0.30 s and the VAE decode from 2.04 to
      0.37 s. ([#119](https://github.com/KrispWaffle/intellect/pull/119))
    - `JitKernel::run_into` allocates nothing per call: `a * b + c` on 16 elements went
      from 257 to 41 ns, and a `[4096, 4096]` softmax from 65.6 to 47.2 ms. ([#125](https://github.com/KrispWaffle/intellect/pull/125))
    - After the first reply, the key and value cache takes SmolLM2-1.7B from 3.1-3.3
      to 24-50 tokens/s per reply ([#130](https://github.com/KrispWaffle/intellect/pull/130)), and the SmolLM2-360M browser page from about 12 to
      52-103 ([#131](https://github.com/KrispWaffle/intellect/pull/131)).
    - CUDA `Default` folds sums and means as trees: one sum of 262,144 terms went from
      617 to 2.15 us, and 1,024 sums of 1,024 terms from 17.29 to 2.47 us. ([#139](https://github.com/KrispWaffle/intellect/pull/139))
    - CPU lanes replace the block kernels at a median 0.22 of their time on C and 0.63
      on LLVM ([#133](https://github.com/KrispWaffle/intellect/pull/133)). CUDA convolutions and other strided sums of products take
      output blocks, in 0.13 to 0.93 of the scalar stage's time ([#134](https://github.com/KrispWaffle/intellect/pull/134)).
    - The CUDA matmul tile written as transformations takes a median 0.85 of the
      handwritten 64x64 tile's time where `Default` picks it, and no shape is slower
      ([#137](https://github.com/KrispWaffle/intellect/pull/137), [#138](https://github.com/KrispWaffle/intellect/pull/138), [#140](https://github.com/KrispWaffle/intellect/pull/140)). The reduction tile takes 65,536 sums of 64 terms from 12.0
      to 7.7 us ([#142](https://github.com/KrispWaffle/intellect/pull/142)).
    - The CPU matmul rule is never slower than the tables it replaces on 440 measured
      shapes and faster on 151. ([#141](https://github.com/KrispWaffle/intellect/pull/141))
    - A search from a C `Baseline` 512^3 matmul finds a plan that runs in 8.2 ms
      instead of 204.5. ([#143](https://github.com/KrispWaffle/intellect/pull/143))

    ### Fixed

    - On CUDA, a reduction that fused a random draw (`stateless_uniform`,
      `nn::dropout`) could compile into an endless loop under NVRTC 13.3. Every mode
      stores the draw first. ([#113](https://github.com/KrispWaffle/intellect/pull/113))
    - `jit()` threw `program partition did not produce one ordinary stage` when one
      output was a constant and another gathered or scattered from a broadcast of an
      equal constant, as gradients with an unused parameter do. ([#114](https://github.com/KrispWaffle/intellect/pull/114))
    - A pointer from `kernels()` dangled after a call with new input shapes added a
      plan. It now stays valid while its plan is cached, as pointers from
      `cuda_graphs()` and `cuda_timings()` do. ([#126](https://github.com/KrispWaffle/intellect/pull/126))
    - CPU JIT compiles and `intellect file.cpp` failed in a host that ignores SIGCHLD
      or reaps every child. The compiler also inherits only the standard descriptors
      on glibc 2.34 and later. ([#127](https://github.com/KrispWaffle/intellect/pull/127))
    - A run resumed from a checkpoint replayed the dropout masks and shuffles of its
      first steps. ([#132](https://github.com/KrispWaffle/intellect/pull/132))
    - VIZ labelled WGSL source as CUDA and highlighted it as C. ([#120](https://github.com/KrispWaffle/intellect/pull/120))

    ### Testing and CI

    - `example.cpu_schedule_bench.corpus` checks the CPU benchmark's inventory against
      a real capture; nothing ran that check before, and the inventory had drifted by
      72 rows. ([#124](https://github.com/KrispWaffle/intellect/pull/124))
    - Example tests run each source through the CLI, as a user does. ([#118](https://github.com/KrispWaffle/intellect/pull/118))

??? release "0.3.0 - 2026-11-10"

    ### Breaking changes

    - `Tensor` member ops such as `t->sum()` are gone. Call the free functions, such
      as `sum(t)` and `matmul(a, b)`, which throw on a null operand. ([#95](https://github.com/KrispWaffle/intellect/pull/95))
    - `Tensor` owns ARRAY values in a private vector. The `data` and `strides` fields
      are gone, and `numel` is the method `numel()`. Use `values()`, `has_storage()`
      and `const_value` instead. ([#98](https://github.com/KrispWaffle/intellect/pull/98)) `numel()` and `contiguous_strides` return
      `std::int64_t`. ([#111](https://github.com/KrispWaffle/intellect/pull/111)) Copy assignment is deleted, and `store()`,
      `print_data()` and `elementwise_shape()` are removed. ([#79](https://github.com/KrispWaffle/intellect/pull/79))
    - A C `jit()` function runs as one program per input-shape specialization, as a
      CUDA one does. `FunctionOptions::reuse_outputs` is removed, `kernels()` throws
      (count `traces()` instead), and `intellect bench` rejects the function. ([#89](https://github.com/KrispWaffle/intellect/pull/89))
      A CUDA `Optimizer::compile` step also runs as one program and rejects tuning and
      `reuse_device_buffers = false`. ([#72](https://github.com/KrispWaffle/intellect/pull/72)) `jit()` rejects a captured tensor whose
      shape changed since the trace. ([#92](https://github.com/KrispWaffle/intellect/pull/92))
    - On C and LLVM, `Default` and `Fast` add sums and means of 32 or more terms over
      trailing axes in 8 partial sums, so they no longer round as `Baseline` does.
      ([#91](https://github.com/KrispWaffle/intellect/pull/91), [#104](https://github.com/KrispWaffle/intellect/pull/104))
    - `Baseline` fuses a single-consumer elementwise input into its reduction, as
      `Default` does. Results keep their bits, but plans have fewer stages; build an
      explicit plan for an unfused reference. ([#109](https://github.com/KrispWaffle/intellect/pull/109)) An explicit `CpuOutputBlock`
      on a reduction is rejected; use `CpuOutputLanes`. ([#110](https://github.com/KrispWaffle/intellect/pull/110))
    - `nn::dropout` draws its mask in the kernel, so masks differ from 0.2.0 for the
      same `manual_seed`. ([#66](https://github.com/KrispWaffle/intellect/pull/66))
    - `sparse_categorical_crossentropy` gives NaN for a row whose label is not a class
      index, where it added 0 before. ([#87](https://github.com/KrispWaffle/intellect/pull/87))
    - Program stages are named by what they compute, such as
      `kernel_stage_17_matmul_16x32`. Match a stage by its `kernel_stage_<k>` prefix.
      ([#96](https://github.com/KrispWaffle/intellect/pull/96))
    - Generated C no longer guards products with `volatile`. Compile `intellect emit`
      C with `-ffp-contract=off` to reproduce JIT bits. ([#78](https://github.com/KrispWaffle/intellect/pull/78))

    ### Added

    - **Operations:** `ones`, `full`, `arange`, `eye` and `nn::randn` ([#60](https://github.com/KrispWaffle/intellect/pull/60)); `pow`,
      `sin` and `cos` ([#61](https://github.com/KrispWaffle/intellect/pull/61)); `argmax`, `argmin` and `cumsum` ([#62](https://github.com/KrispWaffle/intellect/pull/62)); `scatter` and
      `scatter_add`, the inverses of `gather` ([#63](https://github.com/KrispWaffle/intellect/pull/63)); `slice`, `pad`, `concat`,
      `stack` and `split`, which fuse as views ([#64](https://github.com/KrispWaffle/intellect/pull/64)); and `stateless_uniform`,
      which every backend draws to the same bits ([#66](https://github.com/KrispWaffle/intellect/pull/66)). Shapes past `INT_MAX`
      elements are allowed when nothing stores them. ([#111](https://github.com/KrispWaffle/intellect/pull/111))
    - **Convolution and pooling:** `nn::conv2d` with stride, padding, dilation and
      groups, `nn::max_pool2d`, `nn::avg_pool2d` and `nn::Conv2d`, in PyTorch's NCHW
      layout ([#65](https://github.com/KrispWaffle/intellect/pull/65)). `nn::conv2d` is one window sum with its own gradient rule, one
      rounding order for every backend and schedule, and no size limit. ([#112](https://github.com/KrispWaffle/intellect/pull/112))
    - **Losses:** `mse_loss`, `l1_loss`, `huber_loss`,
      `binary_cross_entropy_with_logits`, `cross_entropy` with target probabilities
      and `nll_loss`, with `nn::Reduction`, `ignore_index` and `label_smoothing`.
      ([#87](https://github.com/KrispWaffle/intellect/pull/87))
    - **Training utilities:** `nn::Generator`, `kaiming_normal`, `xavier_uniform`,
      `xavier_normal`, the `nn::Batches` iterator, `nn::gradcheck` and
      `nn::parameter_count` ([#85](https://github.com/KrispWaffle/intellect/pull/85)). `nn::load` widens BOOL, integer, F16 and BF16
      safetensors to float32 ([#67](https://github.com/KrispWaffle/intellect/pull/67)).
    - **WebGPU:** `Backend::WGSL` generates WGSL with nothing installed, and
      `Device::webgpu(n)` runs a `Kernel` through Dawn, loaded at run time. `intellect
      list devices`, `doctor` and `--emit wgsl` support it. ([#81](https://github.com/KrispWaffle/intellect/pull/81)) `intellect export`
      writes a kernel and its runtime for the browser, with a GPT-2 chat example
      ([#82](https://github.com/KrispWaffle/intellect/pull/82)). `examples/stable_diffusion.cpp` runs Stable Diffusion 1.5 ([#83](https://github.com/KrispWaffle/intellect/pull/83)).
    - **Runtime:** `FunctionOptions::write_back` lets a `jit()` function update
      captured tensors, all or nothing, and `FunctionOptions::resident` keeps them in
      the program between calls. Training steps run through it. ([#92](https://github.com/KrispWaffle/intellect/pull/92))
      `set_cpu_threads` controls the new CPU worker pool ([#76](https://github.com/KrispWaffle/intellect/pull/76)). CPU JIT builds are
      cached on disk; `JitOptions::compile_cache_directory` moves or disables the
      cache ([#102](https://github.com/KrispWaffle/intellect/pull/102)).
    - **Tooling:** VIZ opens each program stage as its own entry and merges identical
      stages ([#100](https://github.com/KrispWaffle/intellect/pull/100)). `intellect profile` adds training `step` rows ([#72](https://github.com/KrispWaffle/intellect/pull/72)).
      `kernel_analysis --heads H` splits attention into heads ([#99](https://github.com/KrispWaffle/intellect/pull/99)).

    ### Changed

    - `Backend` is the backend enum's name, and `genType` is its alias. Rebuild
      objects compiled against the old header. ([#94](https://github.com/KrispWaffle/intellect/pull/94))
    - The graph optimizer only folds constants; the identity rewrites such as `x*1`
      are gone, with values unchanged ([#101](https://github.com/KrispWaffle/intellect/pull/101)). The docs no longer promise that
      rewrites are exact for NaN, infinities and signed zero ([#77](https://github.com/KrispWaffle/intellect/pull/77)).
    - `kaiming_uniform` on a shape of rank 3 or more uses convolution fans, and the
      examples' shuffles and loss curves differ from 0.2.0. ([#85](https://github.com/KrispWaffle/intellect/pull/85))
    - CUDA `Kernel::run` and `jit()` keep a host copy of their inputs to skip
      unchanged ones: 498 MB for GPT-2 small. ([#90](https://github.com/KrispWaffle/intellect/pull/90))

    ### Performance

    - C kernels run on several CPU threads: a 256 matmul went from 3.9 to 28.4
      GFLOP/s, and a transformer step from 43.5 to 7.7 ms. ([#76](https://github.com/KrispWaffle/intellect/pull/76))
    - CPU stages that read views loop once per dimension instead of dividing per
      element: a permute round trip of `[8,128,12x64]` went from 3453 to 172 us in C.
      ([#84](https://github.com/KrispWaffle/intellect/pull/84)) Windows, pads and shared slices get the same treatment ([#103](https://github.com/KrispWaffle/intellect/pull/103),
      [#105](https://github.com/KrispWaffle/intellect/pull/105), [#108](https://github.com/KrispWaffle/intellect/pull/108)).
    - Without `volatile`, a 1M-element `x*y+z` went from 0.125 to 0.070 ms in C.
      ([#78](https://github.com/KrispWaffle/intellect/pull/78)) Split sums take a `[1024,4096]` row sum from 1.736 to 0.342 ms ([#91](https://github.com/KrispWaffle/intellect/pull/91)),
      and output lanes take `sum(x * v, {0})` over `[1024,4096]` from 1.08 to
      0.128 ms ([#110](https://github.com/KrispWaffle/intellect/pull/110)).
    - `nn::conv2d` at x `[8,32,32,32]`, w `[64,32,3,3]` went from 15.22 to 2.206 ms
      on CPU against its first version ([#112](https://github.com/KrispWaffle/intellect/pull/112)). Under `Baseline` a window sum of
      that size went from 94.3 to 8.3 ms and 578 MiB to 2 MiB of scratch. ([#109](https://github.com/KrispWaffle/intellect/pull/109))
    - CUDA host training steps run as one program: the transformer step went from
      68.3 to 4.47 ms ([#72](https://github.com/KrispWaffle/intellect/pull/72)). C `jit()` outputs share work: two outputs of a
      256x256 matmul went from 2.50 to 1.37 ms ([#89](https://github.com/KrispWaffle/intellect/pull/89)).
    - Large CUDA matmuls use a 64x64 register tile: 2048^3 went from 6.38 to 2.02 ms
      ([#86](https://github.com/KrispWaffle/intellect/pull/86)). Batched matmuls tile too: 16-head attention at 1024 tokens went
      from 2.69 to 0.93 ms ([#99](https://github.com/KrispWaffle/intellect/pull/99)). Elementwise epilogues fuse into matmuls:
      `relu(x @ w + b)` at 256^3 went from 0.759 to 0.663 ms in C ([#106](https://github.com/KrispWaffle/intellect/pull/106)).
    - CUDA `Default` stages one-output sums: a loss at N=512 went from 1.658 to
      0.621 ms. ([#68](https://github.com/KrispWaffle/intellect/pull/68)) Cross-entropy sums rows first, and causal attention computes
      its mask in the kernel ([#75](https://github.com/KrispWaffle/intellect/pull/75)). `MultiheadAttention` slices its projection
      instead of gathering it: 2000 steps went from 53.2 to 46.5 s ([#69](https://github.com/KrispWaffle/intellect/pull/69)).
    - CUDA skips unchanged inputs: a repeated GPT-2 prompt uploads 0 bytes instead of
      497,776,132, at about 25 ms instead of 35 per call. ([#90](https://github.com/KrispWaffle/intellect/pull/90))
    - WebGPU builds each stage's pipeline from its own module: 549 stages went from
      68.7 s to 2.5 s. A Stable Diffusion step takes 1.31 s instead of 18 s, and GPT-2
      chat streams 29 tokens/s instead of 4.4. ([#83](https://github.com/KrispWaffle/intellect/pull/83))
    - A JIT cache hit takes the first `jit()` call from 118.7 ms to 1.72 ms. ([#102](https://github.com/KrispWaffle/intellect/pull/102))

    ### Fixed

    - Copy-assigning a `Tensor` freed its storage twice, and a null left operand of
      `+ - * /` or `matmul` crashed. Both are errors now. ([#79](https://github.com/KrispWaffle/intellect/pull/79))
    - Threads that build tensors no longer race on tensor ids. ([#85](https://github.com/KrispWaffle/intellect/pull/85))
    - `nn::RMSprop` saves and loads checkpoints, which threw in 0.2.0, and the loader
      Adam shares handles a dict that holds the optimizer's own arrays. ([#73](https://github.com/KrispWaffle/intellect/pull/73))

    ### Testing and CI

    - `cuda.hardware` shares one CUDA context and poisons device allocations: it went
      from 792 to 55.6 s. Two GPU tests share the device; `GPU_EXCLUSIVE` takes it
      whole. ([#107](https://github.com/KrispWaffle/intellect/pull/107))
    - The JIT cache took the debug suite from 202.8 to 91.4 s warm. ([#102](https://github.com/KrispWaffle/intellect/pull/102))
    - The `webgpu` tests join the codegen CI group ([#93](https://github.com/KrispWaffle/intellect/pull/93)). `nn.optimizer_exact`
      starts first, and near-limit ASan tests get 600 s ([#97](https://github.com/KrispWaffle/intellect/pull/97)).
    - Visual Studio builds in deep directories stay under the path limit. ([#80](https://github.com/KrispWaffle/intellect/pull/80))

??? release "0.2.0 - 2026-11-05"

    ### Breaking changes

    - A CUDA `jit()` function runs as one shared program per input-shape specialization.
      `kernels()` throws for it, tuning and `reuse_device_buffers = false` fail at
      construction, and `intellect bench` rejects CUDA `jit()` programs. Use the new
      `cuda_graphs()` and `cuda_timings()` to inspect it. ([#34](https://github.com/KrispWaffle/intellect/pull/34))
    - A custom optimizer's `before_update()` runs before the step reads any array, not
      after the loss and gradients. ([#50](https://github.com/KrispWaffle/intellect/pull/50))
    - The transformer example builds its model from modules and uses PyTorch's default
      initialization, so its loss curve differs from 0.1.0. ([#58](https://github.com/KrispWaffle/intellect/pull/58))

    ### Added

    - **Modules and checkpoints:** `nn::Module`, `nn::Linear` and `nn::Sequential` with
      PyTorch's parameter names. Modules and optimizers have `state_dict()` and
      `load_state_dict()`, and `nn::save` and `nn::load` read and write float32
      safetensors files. ([#50](https://github.com/KrispWaffle/intellect/pull/50)) A `Sequential` layer can be any unary callable. ([#55](https://github.com/KrispWaffle/intellect/pull/55))
    - **Layers:** `nn::Embedding`, `nn::LayerNorm`, `nn::RMSNorm` ([#56](https://github.com/KrispWaffle/intellect/pull/56)), `nn::Dropout`
      with `train()` and `eval()` modes and a fresh mask on every step ([#57](https://github.com/KrispWaffle/intellect/pull/57)), and
      `nn::MultiheadAttention` ([#58](https://github.com/KrispWaffle/intellect/pull/58)). Each is checked against PyTorch.
    - **Operations:** `gather` with a scatter-add gradient ([#36](https://github.com/KrispWaffle/intellect/pull/36)); `nn::softmax` and
      `nn::logsumexp` ([#42](https://github.com/KrispWaffle/intellect/pull/42)); `abs`, `tanh`, `clamp`, `nn::sigmoid`, `nn::silu` and
      `nn::gelu_tanh` ([#43](https://github.com/KrispWaffle/intellect/pull/43)); `nn::leaky_relu` and exact `nn::gelu` on a new `erf` op
      ([#55](https://github.com/KrispWaffle/intellect/pull/55)). The assembly backend rejects `tanh` and `erf`, as it rejects `exp`.
    - **Optimizers:** AdamW ([#39](https://github.com/KrispWaffle/intellect/pull/39)), SGD momentum, weight decay and Nesterov ([#40](https://github.com/KrispWaffle/intellect/pull/40)), and
      RMSprop ([#47](https://github.com/KrispWaffle/intellect/pull/47)). Every built-in optimizer works with resident training and
      checkpoints.
    - **Training:** global-norm gradient clipping through `Optimizer::max_grad_norm`
      ([#38](https://github.com/KrispWaffle/intellect/pull/38)), gradient accumulation through `Optimizer::accumulation_steps` ([#41](https://github.com/KrispWaffle/intellect/pull/41)), and
      per-parameter-group learning rates ([#51](https://github.com/KrispWaffle/intellect/pull/51)).
    - **Learning-rate schedules:** `nn::linear_lr`, `nn::cosine_annealing_lr` ([#37](https://github.com/KrispWaffle/intellect/pull/37)) and
      `nn::step_lr` ([#46](https://github.com/KrispWaffle/intellect/pull/46)), matching PyTorch's closed forms.

    ### Performance

    - A CPU host `TrainStep` runs as one program, so the forward pass runs once per
      step. One mnist epoch went from 23.8 s to 8.2 s. ([#50](https://github.com/KrispWaffle/intellect/pull/50))
    - `RESHAPE` and `PERMUTE` fuse into their consumers instead of getting their own copy
      stage ([#30](https://github.com/KrispWaffle/intellect/pull/30)), and matmuls read reshaped or transposed operands in place ([#33](https://github.com/KrispWaffle/intellect/pull/33)).
      A 2D CUDA matmul of at least 32x32 outputs that reads a transposed operand uses
      the tile, so attention no longer copies K^T. ([#54](https://github.com/KrispWaffle/intellect/pull/54))
    - On CUDA, a row reduction and its consumers run in one launch. Layer norm,
      softmax and the per-row part of cross-entropy drop from 4-6 launches to one;
      `Default` stays bitwise equal to `Baseline`. ([#53](https://github.com/KrispWaffle/intellect/pull/53))
    - CUDA `jit()` functions with several outputs share their work and transfers. ([#34](https://github.com/KrispWaffle/intellect/pull/34))

    ### Fixed

    - `nn::log_softmax` over an empty axis returns the empty input instead of
      throwing. ([#42](https://github.com/KrispWaffle/intellect/pull/42))
    - A renderer that does not handle an `Op` now fails to build or throws. Before, an
      unhandled op silently compiled to a division. ([#35](https://github.com/KrispWaffle/intellect/pull/35))

    ### Testing and CI

    - Tests fail when the path they check is skipped: output-checked tests check the
      exit code, kernels and benchmarks poison their outputs, and coverage counts
      compare against an independent inventory. ([#45](https://github.com/KrispWaffle/intellect/pull/45), [#49](https://github.com/KrispWaffle/intellect/pull/49), [#52](https://github.com/KrispWaffle/intellect/pull/52))
    - CI compiles each backend group's kernels in one compiler run, uses ccache and
      runs in two shards. ([#48](https://github.com/KrispWaffle/intellect/pull/48)) The CUDA workflow no longer repeats its schedule
      checks. ([#59](https://github.com/KrispWaffle/intellect/pull/59))

??? release "0.1.0 - 2026-11-02"

    First versioned release. Adds `intellect --version`.
