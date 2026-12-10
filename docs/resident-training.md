# Resident training programs

`nn::compile_resident` compiles the loss and the optimizer's assignments as a
resident [`jit()` function](api.md#updating-captured-tensors): the function
returns the loss and each parameter's and optimizer buffer's new value, and the
program keeps those buffers between calls. The session adds the optimizer's
step count and accumulation state, which must match the buffers. Shared
expressions are lowered and optimized together, so an intermediate used by
several outputs can be computed once. CPU/C supplies the same execution
contract for validation; CUDA keeps these buffers on the device.

CPU stages compile together in one C translation unit and one compiler process.
CUDA reuses intermediate storage after its last consumer; loss and both copies
of optimizer state keep dedicated buffers. Planning retains shape and binding
metadata for intermediate arrays without allocating unused host arrays.

This is an explicit opt-in API. `Optimizer::compile()` continues to return a
host-updating `TrainStep`, and `Tensor::values()` continues to expose host data.
On CPU/C and CUDA that step runs the same program and writes every updated
target back to the host on each call.
Existing single-output kernel source and binding metadata keep their meanings.

```cpp
#include "intellect.hpp"

auto x = tensor({2, 2}, {1, 2, 3, 4});
auto w = tensor({2, 1}, {0.25f, -0.5f});
auto target = tensor({2, 1}, {1, 2});
auto error = matmul(x, w) - target;
auto loss = mean(error * error);
nn::Adam optimizer({w}, 0.001f);

CompileOptions options = Device::cuda(0); // Device::cpu() also works.
auto train = nn::compile_resident(optimizer, loss, options);
for (int step = 0; step < 100; ++step) {
  // Change the existing batch arrays here; each call reads their current values.
  float before_update = train();
}
train.download_state(); // Publish parameters and optimizer state to the host.
auto trained_weights = w->values();
```

Construction uploads the current host checkpoint. Each call reads fresh batch
inputs, refills and uploads every input with a `resample` function (see
[training](api.md#gradients-and-training)), and returns the loss from before
the update. Every assignment reads the old state and writes alternate buffers.
Only a successful step publishes all new parameter and optimizer values
together. A failed step does not publish a partial update or advance Adam's
step counter.

## Host checkpoints

Host parameters remain at their last checkpoint while the session trains.
Reading `w->values()` does not trigger a transfer, and editing it does not change
the resident parameter until `upload_state()` is called.

| operation | behavior |
|---|---|
| `download_state()` | Reads all current parameters and optimizer arrays, then publishes them together and records the matching optimizer step count. |
| `upload_state()` | Discards unexported resident updates, uploads the current host arrays, and restores the optimizer metadata from the last host checkpoint. |
| session destruction | Performs no readback. Discards unexported updates and restores optimizer metadata matching the last host checkpoint. |

Call `download_state()` before destroying a session if its recent work should be
kept. For Adam, a checkpoint includes moment arrays and step/correction metadata,
not just model parameters. Editing parameter values before `upload_state()` uses
the existing checkpoint's moment arrays and step count; it does not create a new
optimizer or reset its history.

To save a session to files, call `download_state()`, then save the model's and
the optimizer's `state_dict()`. To resume from files, destroy the session, load
both dicts, then compile a new session. The optimizer's `load_state_dict()`
throws `std::logic_error` while a session owns its state. See
[optimizer state](api.md#optimizer-state).

All state readbacks are staged before host arrays are modified. If an upload
fails, retry `upload_state()` successfully before running another step. This
explicit recovery rule prevents execution with a partly refreshed state.

A live session exclusively owns its optimizer's execution state. Other host or
resident steps using that state reject execution while the session is alive.
The optimizer object itself may be destroyed: compiled sessions from the
built-in `SGD`, `Adam`, `AdamW` and `RMSprop` retain their state. Calls on one session or shared
optimizer state are not concurrent.

Inputs are identified by exact Tensor identity. Reusing a parameter Tensor in
the loss reads its resident value; any other Tensor remains a separate host
input. Shapes and the expression structure are fixed at compile time; change
values in existing batch arrays, or compile a new session for a new graph or
shape.

## Supported configurations

Resident training supports exact built-in `nn::SGD`, `nn::Adam`, `nn::AdamW` and
`nn::RMSprop` instances, CPU/C, CUDA and [Nerve](nerve.md#run-a-program), and
both schedule modes.
`Default` is the default. Set the schedule explicitly on either `Optimizer::compile` or
`nn::compile_resident`:

```cpp
CompileOptions options = Device::cuda();
options.graph.emplace();
options.graph->schedule = ScheduleMode::Baseline;
auto train = nn::compile_resident(optimizer, loss, options);
```

`Default` uses eligible fusion, tiled matmuls and CUDA
[tree reductions](cuda.md#tree-reductions) and
[row groups](performance.md#cuda-row-groups), and on the CPU
[splits sums](performance.md#cpu-split-sums) of 32
or more terms over trailing axes. The trees, row groups and split sums add
sums and means in another order than `Baseline`, which can change losses,
gradients, optimizer state and the training trajectory; repeated runs agree
bit for bit. Use `Baseline` for the unreassociated order. Requested outputs
and values shared by several outputs remain materialized, so scheduling does
not duplicate the shared forward computation.

Custom optimizer subclasses and the assembly backend are rejected
explicitly. `Optimizer::compile` accepts custom
subclasses and the assembly backend.

CUDA resident execution requires persistent buffers. Multi-launch programs
capture the complete stage sequence as a CUDA graph by default when
`options.cuda.graphs` is unset and `stage_timing` is false; the two buffer
parities have separate cached graphs. Batch data refreshes do not change buffer
addresses. Set `options.cuda.graphs = false` to force direct launches, or
`options.cuda.stage_timing = true` for individual launch timings in direct mode
(which falls back from unset `graphs`, while explicit `graphs = true` with
`stage_timing` is rejected). Set `options.cuda.timing = true` when reading
`cuda_timings().execution_ms`. Timing options have their usual
CUDA meaning, including host launch gaps between recorded stage events.

```cpp
CompileOptions options = Device::cuda();
auto train = nn::compile_resident(optimizer, loss, options);
float loss_before_update = train();
const auto &activity = train.cuda_graphs();
```

`train.info()` reports the program's stage and value counts, its outputs (the
loss and one new value per state target) and the logical size of one copy of
the state targets. The size excludes alternate buffers, intermediates and
scratch. `cuda_timings()` and `cuda_graphs()` report CUDA diagnostics and
throw for a CPU or Nerve session. `nerve_timings()` reports a Nerve session's
[stage times](nerve.md#time-each-stage) and throws on other devices. The
returned references belong to the session.

Returning a scalar loss requires synchronization and a small readback on every
step. Batch inputs, the learning rates and Adam's correction scalars are refreshed
as needed. Setting `optimizer.lr` or `optimizer.lrs()[g]` changes the next step
without recompiling or recapturing CUDA graphs; learning rates are independent of
host checkpoints.
Parameters, gradients and moment arrays do not round-trip through the host
between steps. Programs can contain several kernels because dependent global
reductions and matrix operations require execution boundaries. Sharing the
forward computation does not imply a single CUDA kernel.

CUDA uploads a captured non-state array only when its `version` moved since
its last upload ([unchanged inputs](cuda.md#unchanged-inputs)), so an edit
through `values()` is observed, and an unchanged array costs neither a transfer
nor a host comparison. The learning rates and Adam's bias corrections move
only when their values change. The whole upload batch ends in one wait.
Explicit `upload_state()` always refreshes all state targets together,
including after a buffer swap.

Floating-point operation and reduction order remain part of the selected
schedule's correctness contract. Only sums and means under `Default`
reassociate, as CPU split sums, CUDA trees and CUDA row groups; no mode
enables fast math or FMA contraction. Performance
depends on the amount of shared work and transfer overhead. Measure warmed
complete calls in the target environment, and include explicit checkpoint
costs when the application needs a checkpoint every step.

## Optimizers and PyTorch

Each optimizer feature runs the same way under `Optimizer::compile` and
`compile_resident`, on CPU/C and CUDA, and its state survives host checkpoints.
`nn.optimizer_exact` checks this bit for bit against host formulas, and
`nn.pytorch_optimizers` against float32 `torch.optim`; see
[the test coverage](testing.md#coverage).

| intellect | PyTorch reference |
|---|---|
| `nn::SGD(params, lr, momentum, weight_decay, nesterov)` | `torch.optim.SGD(params, lr, momentum, dampening=0, weight_decay, nesterov)` |
| `nn::Adam(params, lr, {b1, b2}, eps)` | `torch.optim.Adam(params, lr, betas=(b1, b2), eps=eps)` |
| `linear_lr`, `cosine_annealing_lr` assigned to `lr` | `LinearLR` then `CosineAnnealingLR` through `SequentialLR` |
| `step_lr(lr, step, step_size, gamma)` assigned to `lr` | `StepLR(optim, step_size, gamma)` |
| `optimizer.max_grad_norm = m` | `clip_grad_norm_(params, m)` after `backward()` |
| `nn::AdamW(params, lr, {b1, b2}, eps, wd)` | `torch.optim.AdamW(params, lr, betas=(b1, b2), eps=eps, weight_decay=wd)` |
| `optimizer.accumulation_steps = k` | `k` calls of `backward()`, then `step()` and `zero_grad()` |
| `nn::RMSprop(params, lr, alpha, eps, wd, momentum, centered)` | `torch.optim.RMSprop(params, lr, alpha, eps, wd, momentum, centered)` |
| `nn::SGD({g0, g1}, {lr0, lr1}, ...)`, each `lrs()[g]` scheduled from its own rate | `torch.optim.SGD([{"params": g0, "lr": lr0}, {"params": g1, "lr": lr1}], ...)` with one scheduler |

The schedule helpers use the closed forms in double. PyTorch steps its
schedulers with a recursive form that is equal in exact arithmetic.

Clipping follows PyTorch's formula choices. The epsilon 1e-6 is added to the
norm, not to its square, and the coefficient is clamped to at most 1 and then
always applied. intellect sums every squared gradient element and takes one
square root; PyTorch takes the norm of the per-parameter norms, which is equal
in exact arithmetic. Resident steps and C, LLVM and CUDA host steps compute the
norm inside the program. Assembly host steps compute it in one kernel
after the gradient kernels, so the update kernels share it.

AdamW places the decay as PyTorch does: `p *= 1 - lr * weight_decay` before the
moment-based step, not added to the gradient and not scaled by the bias
corrections, and skips it when `weight_decay` is 0. intellect computes
`1 - lr * weight_decay` in float32 on the device because `lr` is a step input;
PyTorch computes it in double.

SGD uses PyTorch's coupled weight decay and its Nesterov form, `d + momentum * b`
with the updated buffer. PyTorch creates the buffer as a copy of the first
step's direction; intellect starts it at zero, which gives the same first
buffer because `0 * momentum + d = d`, except that a `-0` element becomes `+0`. The momentum buffers are state
targets, so host checkpoints save and restore them with the parameters.

RMSprop follows PyTorch's `addcmul` and `addcdiv` orders, `((1 - alpha) * d) * d`
and `(lr * d) / s`. PyTorch computes the weight decay, the centered average
(`lerp_`) and the momentum step with FMA, which strict paths do not use, so
intellect evaluates them in SGD's and Adam's orders. Its buffers start at zero,
as PyTorch's do. Because RMSprop divides each gradient by its own running
scale, a small difference in a gradient becomes a difference in a step near 1,
so RMSprop cases use more of the bar than SGD and Adam.

Gradient accumulation keeps one gradient sum per parameter as a state target
and the microstep count as checkpoint metadata, like Adam's step count. A
checkpoint taken between updates resumes the partial sum. One compiled step
serves every call: a scalar input selects whether the call updates, and calls
that only accumulate select the old value of every optimizer target, so the
update arithmetic still runs and is discarded. The sum is the earlier sum plus
this call's gradient, in that order, as PyTorch accumulates into `.grad`.

[Back to the API guide](api.md)
