---
hide:
  - toc
---

# Changelog

Notable changes to intellect, newest release first. Versions follow
[Semantic Versioning](https://semver.org/); before 1.0, a minor release may change
the public API. Links in parentheses point to the pull requests.

Select a release to expand or collapse it. To record a release, raise `VERSION` in
the root `CMakeLists.txt` and add a `???+ release "<version> - <date>"` block above
the previous one, so it starts open. Then change the previous block's `???+` to
`???`, so it starts collapsed.

???+ release "0.2.0 - 2026-11-05"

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
