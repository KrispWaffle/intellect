# Nerve PC sampling without root

Card #135 asks whether `intellect profile` could sample program counters while a
Nerve kernel runs, the way tinygrad does through NVIDIA's kernel module. This is
the card's third step. It answers three questions with data, then decides.

1. Does PC sampling work without root? `RmProfilingAdminOnly: 1` is set in
   `/proc/driver/nvidia/params`, and no sudo is available.
2. What does it cost, if it works?
3. Can samples be mapped back to a Nerve stage?

The answer to question 1 depends on the GPU and the driver branch, so it is given
per machine. The Ampere answer was measured on an Intel Core i7-12700 with an
NVIDIA GeForce RTX 3060 Ti (sm_86), driver 575.57.08, Linux 6.8 and GCC 13.3,
against a release build of `intellect_core` at this worktree's head. The probe
ran as uid 1000 with no capabilities (`CapEff: 0000000000000000`). The Blackwell
answer was measured the same way on an NVIDIA GeForce RTX 5070 (GB205), driver
595.99.02, against a release build of `main`'s Nerve, also as uid 1000 with no
capabilities.

## The experiment

tinygrad samples PCs by allocating a `MAXWELL_PROFILER_DEVICE` object (class
0xb2cc) on the subdevice, targeting its channel group, and then driving the
object's `NVB0CC` controls (`runtime/ops_nv.py`, `_prof_init`,
`_prof_setup_pc_sampling` and `_prof_readback`). Every step after the allocation
needs that object.

`pc_sampling_probe.cpp` opens one `NerveContext` and reaches Nerve's own handles
(its client, subdevice, channel group, compute channel and debugger) with
`#define private public` over the two Nerve headers. It changes nothing under
`src/`. It asks the kernel module for each object, control and register access
PC sampling needs, and prints the driver's status for each.

If the allocation succeeds, the probe keeps the object and walks tinygrad's
bring-up in order, printing each status.

1. `POWER_REQUEST_FEATURES`, turning off ELCG, BLCG, ELPG, idle slowdown and VAT
   as tinygrad does.
2. `ALLOC_PMA_STREAM` on a 4 MiB buffer from Nerve's `allocate_pinned` and a
   4 KiB bytes-available buffer from Nerve's `allocate_notifier`. These are the
   kinds of memory object tinygrad allocates for `pma_buf` (host memory under an
   OS descriptor, noncontiguous, cached) and `pma_bytes` (uncached system memory
   of the notifier type, which tinygrad also marks read-only for the user).
3. `RESERVE_HWPM_LEGACY` with `ctxsw` 0.
4. `RESERVE_PM_AREA_PC_SAMPLER`.
5. `BIND_PM_RESOURCES`.
6. `PMA_STREAM_UPDATE_GET_PUT` with `bUpdateAvailableBytes` 1 and `bWait` 0.
7. `RESERVE_HES` of type CWD. This is the unit the Blackwell exception below
   exists for. It is not PC sampling, and the verdict ignores it.

It then releases whatever succeeded in reverse order, frees the object and the
two buffers. The register reads use tinygrad's Ampere offsets on sm_86 and its
Blackwell offsets on sm_120. Its last line is the verdict. "PC sampler reserved, streamed and
bound without root on this GPU" means steps 2, 4 and 5 all succeeded. Otherwise the line names the
object or the steps the driver refused, with their statuses.

| File | Holds |
|---|---|
| `pc_sampling_probe.cpp` | the probe |
| `run.sh` | compiles it against `build/release/libintellect_core.a` and runs it under both locks |
| `probe-rtx3060ti.txt` | the probe's output on the RTX 3060 Ti, the Ampere evidence below |
| `probe-rtx5070.txt` | the probe's output on the RTX 5070, the Blackwell evidence below |
| `layouts.c`, `layouts.txt` | the struct sizes, offsets and command numbers the probe asserts |

`layouts.c` prints byte-identical output from NVIDIA's headers at 575.57.08 and
at 595.99.02, so one set of structs serves both branches. The probe needs no
CUDA library. It links only Nerve's objects from the archive, which call the
kernel module directly (`ldd` on it lists libstdc++, libgcc, libc and libm).

Rebuild and rerun on this machine:

```sh
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON \
  -DCUDA_cuda_driver_LIBRARY=/usr/lib/x86_64-linux-gnu/libcuda.so
flock -s /tmp/intellect-quiet.lock cmake --build --preset release \
  --target intellect_core --parallel 4
benchmarks/2026-11-19-nerve-pc-sampling/run.sh
```

`run.sh` holds `/tmp/intellect-quiet.lock` shared and `/tmp/intellect-gpu.lock`
while the probe touches the GPU. Set `OGKM` to an open-gpu-kernel-modules
checkout to regenerate `layouts.txt` from its headers.

## Question 1 on Ampere (RTX 3060 Ti, driver 575)

No. Measured. The kernel module refuses the profiler object to a non-admin user, so
the bring-up never starts. Every profiler class is refused the same way, and the
one control that would reserve the PC sampler is unavailable on every object a
normal user can hold. The verdict line reads "PC sampler not reachable: the
kernel module refused MAXWELL_PROFILER_DEVICE (0x1b
NV_ERR_INSUFFICIENT_PERMISSIONS)".

| Request | Status |
|---|---|
| `MAXWELL_PROFILER_DEVICE` (0xb2cc) on the subdevice, target = channel group | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `MAXWELL_PROFILER_DEVICE` on the subdevice, no target | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `MAXWELL_PROFILER_CONTEXT` (0xb1cc) on the channel group | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `MAXWELL_PROFILER_CONTEXT` on the compute channel | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `GF100_PROFILER` (0x90cc) on the subdevice | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `GF100_PROFILER` on the channel group | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `RESERVE_PM_AREA_PC_SAMPLER` on the subdevice, channel group or debugger | `0x56 NV_ERR_NOT_SUPPORTED` |

The allocation on a wrong parent (the device) returns `0x36
NV_ERR_INVALID_OBJECT_PARENT`, which confirms the probe reaches the kernel
module's checks. The subdevice is the right parent, and it is refused on
permission. `RESERVE_PM_AREA_PC_SAMPLER` belongs to the profiler object's class,
so every other object reports `NOT_SUPPORTED`.

The 575.57.08 source explains the `0x1b` exactly. In
`src/nvidia/src/kernel/gpu/hwpm/profiler_v2/kern_profiler_v2.c`,
`profilerDevConstruct_IMPL` (line 296) returns
`NV_ERR_INSUFFICIENT_PERMISSIONS` when `profilerBaseQueryCapabilities_IMPL`
(line 329) permits nothing. That function permits profiling for root, or through
`_isNonAdminProfilingPermitted` (line 29), which needs either
`osCheckAccess(RS_ACCESS_PERFMON)` or a GPU whose profiling is not privileged.
`RS_ACCESS_PERFMON` is Linux `CAP_PERFMON` (`kernel-open/nvidia/os-interface.c`),
and root here means `CAP_SYS_ADMIN`. The probe has neither. Profiling is
privileged because `RmProfilingAdminOnly` is 1
(`src/nvidia/src/kernel/gpu/gpu_register_access_map.c`). The one remaining
exception is `PDB_PROP_KHWPM_HES_CWD_SUPPORTED` (line 365), which the generated
`g_kern_hwpm_nvoc.c` sets only for Blackwell chips, so it does not reach sm_86.
`GF100_PROFILER` is stricter still, with no `CAP_PERFMON` exception.

The only switch that clears the restriction is the module option
`NVreg_RestrictProfilingToAdminUsers=0`, which sets `RmProfilingAdminOnly` to 0
(`kernel-open/nvidia/nv-reg.h`). It takes effect only when root reloads the
NVIDIA kernel module, and no sudo is available here.

## Question 1 on Blackwell (RTX 5070, driver 595)

No. Measured. The kernel module grants a normal user the profiler object, as
the source below predicts, but the GPU's firmware then refuses the controls PC
sampling needs. The verdict line reads "PC sampler not reachable".

| Request, in the probe's order | Status |
|---|---|
| `MAXWELL_PROFILER_DEVICE` on the subdevice, target = channel group | `0x00 NV_OK` |
| `POWER_REQUEST_FEATURES` | `0x00 NV_OK` |
| `ALLOC_PMA_STREAM` | `0x1f NV_ERR_INVALID_ARGUMENT` |
| `RESERVE_HWPM_LEGACY` | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `RESERVE_PM_AREA_PC_SAMPLER` | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `BIND_PM_RESOURCES` | `0x00 NV_OK` |
| `PMA_STREAM_UPDATE_GET_PUT` | `0x3f NV_ERR_INVALID_REQUEST` |
| `RESERVE_HES` type CWD (not PC sampling) | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |
| `MAXWELL_PROFILER_CONTEXT` on the channel group or the compute channel | `0x00 NV_OK` |
| `GF100_PROFILER` on the subdevice or the channel group | `0x1b NV_ERR_INSUFFICIENT_PERMISSIONS` |

- The PC sampler reservation is refused for permission, which settles the
  question: tinygrad's path needs it, and no other object takes it. The legacy
  performance-monitor reservation and even the `HES_CWD` reservation, the unit
  the allocation exception exists for, are refused the same way.
- `ALLOC_PMA_STREAM` fails with an invalid argument, not a permission error.
  That may be the probe's buffers rather than the firmware's gate (a guess:
  the probe gives a pinned host buffer, and the firmware may want another
  kind of memory). It does not change the answer, because the stream
  is useless without the sampler reservation.
- `BIND_PM_RESOURCES` succeeds with nothing reserved, so it binds nothing.
  `PMA_STREAM_UPDATE_GET_PUT` returns `NV_ERR_INVALID_REQUEST` because no
  stream exists.
- The register reads through Nerve's debugger work as on Ampere, except the
  SM sampler register, which reads `0xbadf1002`. NVIDIA GPUs return values of
  the form `0xbadf....` for a register read that fails, so that register is
  closed to this user too (inferred from the pattern).

The source explains what the run shows, as follows.

The allocation. `profilerDevConstruct_IMPL` (line 360 of 595's
`kern_profiler_v2.c`) refuses only when `profilerBaseQueryCapabilities_IMPL`
(line 393) permits nothing. The 595 gate splits 575's single check into
`_isDevProfilingPermitted` (line 64), `_isContextProfilingPermitted` (line 97)
and a new `_isDevTracingPermitted` (line 32). All three need root, `CAP_PERFMON`
or unprivileged profiling, so all three are false for a normal user under
`RmProfilingAdminOnly: 1`. But line 444 permits the allocation anyway when the
GPU has `PDB_PROP_KHWPM_HES_CWD_SUPPORTED` and is not virtual. 595's generated
`g_kern_hwpm_nvoc.c` sets that property for GB100, GB102, GB10B, GB110, GB112,
GB202, GB203, GB205, GB206, GB207, GB20B and GB20C. The RTX 5070 is GB205.

The permissions. The allocation then sends the gate's results to the firmware
with `NVB0CC_CTRL_CMD_INTERNAL_PERMISSIONS_INIT` (lines 569 to 582). For a
normal user, `bDevProfilingPermitted`, `bCtxProfilingPermitted`,
`bDevTracePermitted` and `bAdminProfilingPermitted` are false.
`bVideoMemoryProfilingPermitted`, `bSysMemoryProfilingPermitted` and
`bAsyncCeProfilingPermitted` are true, because `_isMemoryProfilingPermitted`
(line 130) returns true on a GPU that is not partitioned with MIG.

The controls. The open module does not stop a normal user at any bring-up step.
In 595's generated `g_profiler_v2_nvoc.c`, every control the probe sends carries
the non-privileged flag (0x8) and none carries the privileged flag (0x4). The
power, PC sampler, HES and `PMA_STREAM_UPDATE_GET_PUT` controls carry
route-to-physical (0x40), so the firmware executes them directly.
`RESERVE_HWPM_LEGACY`, `ALLOC_PMA_STREAM` and `BIND_PM_RESOURCES` run a handler
in `kern_profiler_v2_ctrl.c` that forwards to the firmware's internal control of
the same name, and that file contains no permission check. Each step therefore
reaches the firmware, which honors the forwarded permissions: the run above
shows it refusing every reservation.

## Why not program the sampler through the debugger

The one profiling-adjacent access a normal user does hold here is register reads
through Nerve's existing `GT200_DEBUGGER`. `DEBUG_EXEC_REG_OPS` returned
`NV_OK` and read all seven registers, including the PMA and SM registers tinygrad
programs for sampling (all zero, since sampling is not set up). The subdevice's
`GPU_EXEC_REG_OPS` read the same registers, with `NV_PMC_BOOT_0` refused
(`regStatus 0x04`) by the user access map. Single register reads at ioctl
latency are not a sample stream, so this is not a PC sampler.

The item does not try to program the PMA through raw register writes to get
around the refusal. `RmProfilingAdminOnly` is NVIDIA's mitigation for
performance-counter side channels (CVE-2018-6260), and working around it would
defeat a security control the machine's owner chose. NVIDIA's CUPTI release
notes installed with CUDA 12.9
(`/usr/local/cuda-12.9/extras/CUPTI/doc/html/release-notes/release-notes.html`,
Known Issues) state the purpose: "A security vulnerability issue required
profiling tools to disable features using GPU performance counters for non-root
or non-admin users when using a Windows 419.17 or Linux 418.43 or later driver."

## Questions 2 and 3

**Question 2. Not measured, on either GPU.** There is nothing to time: on
Ampere the object is refused, and on Blackwell the PC sampler reservation is.
Inferred from tinygrad's path, the setup would cost
the allocation, a PMA buffer (tinygrad defaults to 512 MB, this probe uses
4 MiB) and a register program of a few dozen writes. Each run would cost one
`PMA_STREAM_UPDATE_GET_PUT` readback and the decode of its records.

**Question 3. Inferred yes, untested.** Nerve loads each stage's code at
`control.address + k.text_offset` in the channel's GPU virtual address space
(`src/backends/nerve/jit.cpp:280`), and a PC sample carries a program counter in
that same space. A sample would map to a stage by a range lookup over the loaded
stages. No sample has been produced, so this is unconfirmed.

## Decision

**Ampere.** Close the item. Do not build PC sampling into `intellect profile`
for this machine. The kernel module refuses the profiler object to a non-admin
user while `RmProfilingAdminOnly` is 1, this machine sets it, and no sudo is
available to clear it. A profiler built on this path would refuse to start for
the user who owns this machine. The register reads that do work are not PC
sampling.

**Blackwell.** Close it too. The RTX 5070 grants the profiler object to a
normal user, but its firmware refuses the PC sampler reservation, with the
same `RmProfilingAdminOnly` setting. PC sampling stays out of `intellect
profile` on both GPUs. A machine whose owner clears the setting, or runs the
profiler as root, can start from this probe.

## Run it on another machine

From the repository root:

```sh
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON
cmake --build --preset release --target intellect_core --parallel 4
benchmarks/2026-11-19-nerve-pc-sampling/run.sh
```

If CMake turns CUDA off because it found a stub `libcuda.so`, add
`-DCUDA_cuda_driver_LIBRARY=<path to the driver's libcuda.so>` to the first
command. Run it as the normal user, not with sudo. `run.sh` writes `probe.txt`;
its last line is the verdict. The probe releases the power request and every
reservation it takes and frees the object before it exits.
