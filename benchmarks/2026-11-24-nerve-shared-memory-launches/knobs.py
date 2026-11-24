"""Writes a copy of src/backends/nerve/jit.cpp or device.cpp whose launch
layout, Ampere (QMD v3) descriptor fields and page sizes come from the
environment, for variants.cpp and bench.cpp to link ahead of
libintellect_core.a. Unset variables keep Nerve's; each field value given is
libcuda's for its graph links.

    python3 knobs.py <jit.cpp or device.cpp> <out.cpp>

NERVE_QMD_BYTES         bytes from a descriptor to its constant buffer 0 (Nerve: 256)
NERVE_STRIDE            least bytes from one launch's descriptor to the next (Nerve: 768 here)
NERVE_BLOCKS_GAP        bytes left between the loaded code and the first descriptor (Nerve: 0)
NERVE_PCAS              REQUIRE_SCHEDULING_PCAS: 1
NERVE_TEXTURE           INVALIDATE_TEXTURE_HEADER, _SAMPLER and _DATA_CACHE: 1
NERVE_PREFETCH_TYPE     PROGRAM_PREFETCH_TYPE: 1 is PREFTECH_POST
NERVE_PREFETCH_EXTRA    256-byte blocks of code prefetched beyond Nerve's count
NERVE_PREFETCH_NONE     1 prefetches no code, for diagnosis
NERVE_LOCAL_EXTRA       bytes added to SHADER_LOCAL_MEMORY_HIGH_SIZE: 1024
NERVE_CB0_SIZE          CONSTANT_BUFFER_SIZE of constant buffer 0 in bytes: 6400
NERVE_INTERIOR_RELEASE  the finished-stage release on interior launches: 0
NERVE_PREFETCH_NEXT     1: a launch that starts another prefetches that launch's code after it starts
                        (PREFTECH_POST over the next launch's code), as libcuda's graph links do
NERVE_LINK_MEMBAR       CWD_MEMBAR_TYPE of a launch that starts the next, for diagnosis only: 0 none
NERVE_DATA_INVALIDATE   INVALIDATE_SHADER_DATA_CACHE, for diagnosis only: 0
NERVE_EXTRA_CBUFS       1 binds constant buffers 1, 5 and 7 with libcuda's sizes (2,304, 6,400 and 65,536
                        bytes) over the loaded image, and CONSTANT_BUFFER_PREFETCH_POST on 5
NERVE_SELF_COPY         SELF_COPY_ON_COMPLETION: 1
NERVE_HUGE_FROM         device.cpp: GPU memory of at least this many bytes gets 2 MiB pages (Nerve: 8 MiB)
NERVE_DEBUGGER          device.cpp: 0 attaches no GT200_DEBUGGER to the compute channel
NERVE_SUBCONTEXT_SYNC   device.cpp: 1 makes the context share a synchronous subcontext
NERVE_REG_419E84        device.cpp: 1 sends libcuda's firmware write of bit 0 of register 0x419e84 when
                        the compute object is bound (SET_MME_SHADOW_SCRATCH 0..2 = 0, 1, 1, then
                        SET_FALCON04 = 0x419e84)
NERVE_REG_17E2AC        device.cpp: 1 sends libcuda's write of 3 to bits 16-20 of register 0x17e2ac
                        the same way (scratch 0, 0x30000, 0x1f0000)
"""
import sys

source = open(sys.argv[1]).read()


def env(name, default):
    return f'(std::getenv("{name}") ? std::atoi(std::getenv("{name}")) : {default})'


def when(name, statement):
    return f'      if (std::getenv("{name}")) {statement}\n'


jit_edits = [
    ("#include <algorithm>\n", "#include <algorithm>\n#include <cstdlib>\n"),
    ("    const std::uint64_t qmd_bytes = round_up(format.words * 4, 256);\n",
     f"    const std::uint64_t qmd_bytes = round_up(std::max<std::uint64_t>(format.words * 4, {env('NERVE_QMD_BYTES', 0)}), 256);\n"),
    ("    stride = 0;\n", f"    stride = {env('NERVE_STRIDE', 0)};\n"),
    ("    blocks_at = cubin.image.size();\n", f"    blocks_at = round_up(cubin.image.size(), 256) + {env('NERVE_BLOCKS_GAP', 0)};\n"),
    ("  const std::uint32_t once_every_sm_sees_its_writes = qmd::CWD_MEMBAR_TYPE_L1_MEMBAR;",
     f"  const std::uint32_t once_every_sm_sees_its_writes = {env('NERVE_LINK_MEMBAR', 'qmd::CWD_MEMBAR_TYPE_L1_MEMBAR')};"),
    ("      if (i + 1 < active.size()) {\n        start_next(q.data(), format, descriptor_address + stride);\n"
     "        write_when_finished(",
     when("NERVE_PCAS", f"set(q.data(), qmd::Field{{140, 140}}, {env('NERVE_PCAS', 0)});") +
     when("NERVE_TEXTURE", f"for (unsigned bit : {{186u, 187u, 188u}}) set(q.data(), qmd::Field{{bit, bit}}, {env('NERVE_TEXTURE', 0)});") +
     when("NERVE_PREFETCH_TYPE", f"set(q.data(), qmd::Field{{1651, 1650}}, {env('NERVE_PREFETCH_TYPE', 0)});") +
     when("NERVE_PREFETCH_EXTRA",
          f"set(q.data(), format.program_prefetch_size, std::min<std::uint64_t>((k.text_bytes >> 8) + {env('NERVE_PREFETCH_EXTRA', 0)}, 0x1ff));") +
     when("NERVE_PREFETCH_NONE", "set(q.data(), format.program_prefetch_size, 0);") +
     when("NERVE_LOCAL_EXTRA", f"set(q.data(), format.shader_local_memory_high_size, state->stack_bytes + {env('NERVE_LOCAL_EXTRA', 0)});") +
     when("NERVE_EXTRA_CBUFS",
          "{ constant_buffer(1, control.address, 2304); constant_buffer(5, control.address, 6400); "
          "constant_buffer(7, control.address, 65536); set(q.data(), qmd::Field{1073 + 5 * 64, 1073 + 5 * 64}, 1); }") +
     when("NERVE_DATA_INVALIDATE", f"set(q.data(), qmd::Field{{189, 189}}, {env('NERVE_DATA_INVALIDATE', 1)});") +
     when("NERVE_PREFETCH_NEXT",
          "if (i + 1 < active.size()) { const CubinKernel &n = cubin.kernels.at(active[i + 1]->entry_name); "
          "set(q.data(), format.program_prefetch_addr, control.address + n.text_offset); "
          "set(q.data(), format.program_prefetch_size, std::min<std::uint64_t>((n.text_bytes + 255) >> 8, 0x1ff)); "
          "set(q.data(), qmd::Field{1651, 1650}, 1); }") +
     when("NERVE_SELF_COPY", f"set(q.data(), qmd::Field{{158, 158}}, {env('NERVE_SELF_COPY', 0)});") +
     when("NERVE_CB0_SIZE", f"set(q.data(), format.constant_buffer_size.at(0), {env('NERVE_CB0_SIZE', 0)});") +
     "      if (i + 1 < active.size()) {\n        start_next(q.data(), format, descriptor_address + stride);\n"
     f"        if ({env('NERVE_INTERIOR_RELEASE', 1)}) write_when_finished("),
]
huge_from = env("NERVE_HUGE_FROM", "4 * huge_page")
device_edits = [
    ("#include <algorithm>\n", "#include <algorithm>\n#include <cstdlib>\n"),
    ("  const std::uint64_t alignment = m.bytes >= 4 * huge_page ? huge_page : page;\n",
     f"  const std::uint64_t alignment = m.bytes >= std::uint64_t{huge_from} ? huge_page : page;\n"),
    ("  const bool huge = bytes >= 4 * huge_page;\n", f"  const bool huge = bytes >= std::uint64_t{huge_from};\n"),
    ("  debugger = rm_alloc(device, GT200_DEBUGGER, &attach, \"attaching a debugger\");\n",
     f"  if ({env('NERVE_DEBUGGER', 1)}) debugger = rm_alloc(device, GT200_DEBUGGER, &attach, \"attaching a debugger\");\n"),
    ("  compute.bound = true;\n",
     "  if (!compute.bound) {\n"
     "    Commands r;\n"
     f"    if ({env('NERVE_REG_419E84', 0)}) r.add(SUBCHANNEL_COMPUTE, 0x3400, {{0, 1, 1}}), r.add(SUBCHANNEL_COMPUTE, 0x510, {{0x419e84}});\n"
     f"    if ({env('NERVE_REG_17E2AC', 0)}) r.add(SUBCHANNEL_COMPUTE, 0x3400, {{0, 0x30000, 0x1f0000}}), r.add(SUBCHANNEL_COMPUTE, 0x510, {{0x17e2ac}});\n"
     "    if (r.count) queue(r, configuring, {}), drain();\n"
     "  }\n"
     "  compute.bound = true;\n"),
    ("  share_params.flags = NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;\n",
     f"  share_params.flags = {env('NERVE_SUBCONTEXT_SYNC', 0)} ? 0u : NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;\n"),
]
edits = device_edits if sys.argv[1].endswith("device.cpp") else jit_edits
for old, new in edits:
    if old not in source:
        sys.exit(f"knobs.py: {sys.argv[1]} no longer contains: {old.strip()}")
    source = source.replace(old, new, 1)
open(sys.argv[2], "w").write(source)
