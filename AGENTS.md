# intellect

## Engineering defaults

- Prefer simple, explicit systems; avoid speculative abstractions and keep changes scoped to the request.
- Read relevant code, callers, and tests before editing; simplify at the source.
- Comments explain non-obvious constraints only.

## Domain contracts

- Inputs are contiguous arrays with shapes fixed at graph construction: float32, or narrow types (`f16`, `bf16`, `u8`, `u4`, `e2m1`, `e4m3`, `e8m0`) widened exactly to float32 on kernel load. All arithmetic is float32. A backend that cannot load a narrow input must refuse it at `generate()` and never widen on the host.
- Dynamic shapes, arbitrary strides, and multi-output kernels are unsupported.
- Preserve empty-tensor behavior, IEEE-754 NaN propagation, and signed-zero semantics (see `docs/operations.md` for op rules and `docs/performance.md` for scheduling rules).
- Source-only `generate()` must work without a runtime compiler, LLVM libraries, CUDA toolkit, Dawn, or GPU. Explicit CUDA, Nerve, or WebGPU requests must never silently fall back to CPU.

## Verification

- Run `python3 scripts/verify.py` (selects CTest labels from changed paths, builds, and takes the shared-machine locks) or `python3 scripts/verify.py --full` for the full suite.
- For semantic or numerical changes, validate generated execution against host references (including NaN, ±inf, ±0, overflow, and empty-tensor edge cases) and add regression tests in the owning suite rather than checking only emitted text.
- Treat flaky tests as bugs; do not add sleeps or retries. Update affected docs/examples when changing a public contract.
