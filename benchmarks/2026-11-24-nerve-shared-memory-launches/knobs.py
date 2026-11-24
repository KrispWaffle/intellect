"""Writes a copy of src/backends/nerve/jit.cpp as of main b8f85e1a, or of
device.cpp, whose launch layout, Ampere (QMD v3) descriptor fields and context
setup come from the environment, for variants.cpp to link ahead of
libintellect_core.a. Unset variables keep Nerve's settings; a value given
below is libcuda's, from its traces.

    python3 knobs.py <jit.cpp or device.cpp> <out.cpp>

jit.cpp, each launch:
NERVE_PREFETCH_CB_NEXT  1: a launch that starts another binds that launch's constant buffer 0 as its
                        constant buffer 5 with CONSTANT_BUFFER_PREFETCH_POST (the fix)
NERVE_PCAS              REQUIRE_SCHEDULING_PCAS: 1
NERVE_TEXTURE           INVALIDATE_TEXTURE_HEADER, _SAMPLER and _DATA_CACHE: 1
NERVE_PREFETCH_TYPE     PROGRAM_PREFETCH_TYPE: 1 (PREFTECH_POST)
NERVE_PREFETCH_EXTRA    256-byte blocks of code prefetched beyond Nerve's count: 8
NERVE_PREFETCH_NEXT     1: a launch that starts another prefetches that launch's code instead of its own,
                        with PREFTECH_POST (and NERVE_PREFETCH_EXTRA more blocks)
NERVE_PREFETCH_NONE     1: no code prefetch
NERVE_CB0_SIZE          CONSTANT_BUFFER_SIZE of constant buffer 0 in bytes: 6400
NERVE_EXTRA_CBUFS       1: constant buffers 1, 5 and 7 bound with libcuda's sizes (2,304, 6,400 and
                        65,536 bytes) over the loaded code, and CONSTANT_BUFFER_PREFETCH_POST on 5
NERVE_INTERIOR_RELEASE  the finished-stage release on interior launches: 0
NERVE_LINK_MEMBAR       CWD_MEMBAR_TYPE of a launch that starts the next: 0 (diagnosis only)
NERVE_DATA_INVALIDATE   INVALIDATE_SHADER_DATA_CACHE: 0 (diagnosis only; results go wrong)
jit.cpp, layout:
NERVE_QMD_BYTES         bytes from a descriptor to its constant buffer 0 (Nerve: 256)
NERVE_STRIDE            least bytes from one launch's descriptor to the next (Nerve: 768 here)
NERVE_BLOCKS_GAP        bytes between the loaded code and the first descriptor (Nerve: 0)
NERVE_CODE_SEPARATE     1: the code goes into memory of its own, which the host does not map, through
                        the copy engine
device.cpp:
NERVE_HUGE_FROM         GPU memory of at least this many bytes gets 2 MiB pages (Nerve: 8 MiB)
NERVE_DEBUGGER          0: no GT200_DEBUGGER on the compute channel
NERVE_SUBCONTEXT_SYNC   1: a synchronous subcontext instead of an asynchronous one
NERVE_PREEMPTION        compute preemption mode (NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE): 2 (CILP)
NERVE_TIMESLICE         channel group timeslice in us (NVA06C_CTRL_CMD_SET_TIMESLICE): 2048
NERVE_EXCEPTION_MASK    the debugger's exception mask (NV83DE_CTRL_CMD_DEBUG_SET_EXCEPTION_MASK): 0x3a
NERVE_REG_419E84        1: libcuda's write of bit 0 of register 0x419e84 through the context firmware
                        (SET_MME_SHADOW_SCRATCH 0 to 2 = 0, 1, 1, then SET_FALCON04 = 0x419e84)
NERVE_REG_17E2AC        1: libcuda's write of 3 to bits 16-20 of register 0x17e2ac the same way
NERVE_SW_METHOD07       1: SET_RESERVED_SW_METHOD07 = 1
NERVE_TRAP_HANDLER      1: SET_TRAP_HANDLER_A/B at the stack memory (diagnosis only: no exception may
                        happen)
"""
import sys

source = open(sys.argv[1]).read()


def env(name, default):
    return f'(std::getenv("{name}") ? std::atoi(std::getenv("{name}")) : {default})'


def when(name, statement):
    return f'      if (std::getenv("{name}")) {statement}\n'


def post(slot):
    return f"set(q.data(), qmd::Field{{{1073 + 64 * slot}, {1073 + 64 * slot}}}, 1);"


jit_edits = [
    ("#include <algorithm>\n", "#include <algorithm>\n#include <cstdlib>\n"),
    ("    const std::uint64_t qmd_bytes = round_up(format.words * 4, 256);\n",
     f"    const std::uint64_t qmd_bytes = round_up(std::max<std::uint64_t>(format.words * 4, {env('NERVE_QMD_BYTES', 0)}), 256);\n"),
    ("    cubin.relocate(control.host, control.address);\n",
     "    cubin.relocate(control.host, control.address);\n"
     "    std::uint64_t code_base = control.address;\n"
     "    if (std::getenv(\"NERVE_CODE_SEPARATE\")) {\n"
     "      owned.push_back(state->allocate(cubin.image.size()));\n"
     "      code_base = owned.back().address;\n"
     "      std::vector<std::uint8_t> image = cubin.image;\n"
     "      cubin.relocate(image.data(), code_base);\n"
     "      state->upload(code_base, image.data(), image.size());\n"
     "    }\n"),
    ("code = control.address + k.text_offset;", "code = code_base + k.text_offset;"),
    ("for (const CubinConstants &c : *list) constant_buffer(c.index, control.address + c.offset, c.bytes);",
     "for (const CubinConstants &c : *list) constant_buffer(c.index, code_base + c.offset, c.bytes);"),
    ("    stride = 0;\n", f"    stride = {env('NERVE_STRIDE', 0)};\n"),
    ("    blocks_at = cubin.image.size();\n", f"    blocks_at = round_up(cubin.image.size(), 256) + {env('NERVE_BLOCKS_GAP', 0)};\n"),
    ("  const std::uint32_t once_every_sm_sees_its_writes = qmd::CWD_MEMBAR_TYPE_L1_MEMBAR;",
     f"  const std::uint32_t once_every_sm_sees_its_writes = {env('NERVE_LINK_MEMBAR', 'qmd::CWD_MEMBAR_TYPE_L1_MEMBAR')};"),
    ("      if (i + 1 < active.size()) {\n        start_next(q.data(), format, descriptor_address + stride);\n"
     "        write_when_finished(",
     when("NERVE_PCAS", "set(q.data(), qmd::Field{140, 140}, 1);") +
     when("NERVE_TEXTURE", "for (unsigned bit : {186u, 187u, 188u}) set(q.data(), qmd::Field{bit, bit}, 1);") +
     when("NERVE_PREFETCH_TYPE", "set(q.data(), qmd::Field{1651, 1650}, 1);") +
     when("NERVE_PREFETCH_EXTRA",
          f"set(q.data(), format.program_prefetch_size, std::min<std::uint64_t>((k.text_bytes >> 8) + {env('NERVE_PREFETCH_EXTRA', 0)}, 0x1ff));") +
     when("NERVE_PREFETCH_NONE", "set(q.data(), format.program_prefetch_size, 0);") +
     when("NERVE_EXTRA_CBUFS",
          "{ constant_buffer(1, control.address, 2304); constant_buffer(5, control.address, 6400); "
          f"constant_buffer(7, control.address, 65536); {post(5)} }}") +
     when("NERVE_DATA_INVALIDATE", "set(q.data(), qmd::Field{189, 189}, 0);") +
     when("NERVE_PREFETCH_NEXT",
          "if (i + 1 < active.size()) { const CubinKernel &n = cubin.kernels.at(active[i + 1]->entry_name); "
          "set(q.data(), format.program_prefetch_addr, code_base + n.text_offset); "
          f"set(q.data(), format.program_prefetch_size, std::min<std::uint64_t>(((n.text_bytes + 255) >> 8) + {env('NERVE_PREFETCH_EXTRA', 0)}, 0x1ff)); "
          "set(q.data(), qmd::Field{1651, 1650}, 1); }") +
     when("NERVE_PREFETCH_CB_NEXT",
          "if (i + 1 < active.size()) { const CubinKernel &n = cubin.kernels.at(active[i + 1]->entry_name); "
          f"constant_buffer(5, descriptor_address + stride + qmd_bytes, n.constant0.size()); {post(5)} }}") +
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
     "    if (std::getenv(\"NERVE_REG_419E84\")) r.add(SUBCHANNEL_COMPUTE, 0x3400, {0, 1, 1}), r.add(SUBCHANNEL_COMPUTE, 0x510, {0x419e84});\n"
     "    if (std::getenv(\"NERVE_REG_17E2AC\")) r.add(SUBCHANNEL_COMPUTE, 0x3400, {0, 0x30000, 0x1f0000}), r.add(SUBCHANNEL_COMPUTE, 0x510, {0x17e2ac});\n"
     "    if (std::getenv(\"NERVE_SW_METHOD07\")) r.add(SUBCHANNEL_COMPUTE, 0x23c, {1});\n"
     "    if (std::getenv(\"NERVE_TRAP_HANDLER\")) r.add(SUBCHANNEL_COMPUTE, 0x25f8, {high(grown.address), low(grown.address)});\n"
     "    if (r.count) queue(r, configuring, {}), drain();\n"
     "  }\n"
     "  compute.bound = true;\n"),
    ("  NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule{};\n",
     "  if (std::getenv(\"NERVE_EXCEPTION_MASK\")) {\n"
     "    std::uint32_t mask = std::strtoul(std::getenv(\"NERVE_EXCEPTION_MASK\"), nullptr, 0);\n"
     "    rm_control(debugger, 0x83de0309, mask, \"setting the exception mask\");\n"
     "  }\n"
     "  if (std::getenv(\"NERVE_PREEMPTION\")) {\n"
     "    struct { std::uint32_t flags, channel, gfxp, cilp, route[4]; } mode{1, group, 0, std::uint32_t(std::atoi(std::getenv(\"NERVE_PREEMPTION\"))), {}};\n"
     "    rm_control(subdevice, 0x20801210, mode, \"setting the preemption mode\");\n"
     "  }\n"
     "  if (std::getenv(\"NERVE_TIMESLICE\")) {\n"
     "    std::uint64_t us = std::strtoull(std::getenv(\"NERVE_TIMESLICE\"), nullptr, 0);\n"
     "    rm_control(group, 0xa06c0103, us, \"setting the timeslice\");\n"
     "  }\n"
     "  NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule{};\n"),
    ("  share_params.flags = NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;\n",
     f"  share_params.flags = {env('NERVE_SUBCONTEXT_SYNC', 0)} ? 0u : NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;\n"),
]
edits = device_edits if sys.argv[1].endswith("device.cpp") else jit_edits
for old, new in edits:
    if old not in source:
        sys.exit(f"knobs.py: {sys.argv[1]} no longer contains: {old.strip()}")
    source = source.replace(old, new, 1)
open(sys.argv[2], "w").write(source)
