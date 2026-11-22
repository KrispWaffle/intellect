"""Writes a copy of src/backends/nerve/jit.cpp whose descriptor settings come
from the environment, for stress.cpp and bench.cpp to link ahead of
libintellect_core.a. Unset variables keep Nerve's settings.

    python3 knobs.py <jit.cpp> <out.cpp>

NERVE_LINK_MEMBAR      CWD_MEMBAR_TYPE of a launch that starts the next: 0 none, 3 L1_MEMBAR
NERVE_DATA_INVALIDATE  INVALIDATE_SHADER_DATA_CACHE on every launch: 0 or 1
NERVE_TASK_CHASING     the format's starts_next settings (CWD_MEMBAR_TASK_CHASING_ENABLE on Blackwell): 0 or 1
NERVE_EXTRA_SHARED     bytes added to every block's shared memory: 1024 on Blackwell counts the driver's reservation twice again
"""
import sys

source = open(sys.argv[1]).read()


def env(name, default):
    return f'(std::getenv("{name}") ? std::atoi(std::getenv("{name}")) : {default})'


edits = [
    ("#include <algorithm>\n", "#include <algorithm>\n#include <cstdlib>\n"),
    ("  const std::uint32_t once_every_sm_sees_its_writes = qmd::CWD_MEMBAR_TYPE_L1_MEMBAR;",
     f"  const std::uint32_t once_every_sm_sees_its_writes = {env('NERVE_LINK_MEMBAR', 'qmd::CWD_MEMBAR_TYPE_L1_MEMBAR')};"),
    ("      for (const qmd::Setting &s : format.fixed) set(q.data(), s.field, s.value);\n",
     "      for (const qmd::Setting &s : format.fixed) set(q.data(), s.field, s.value);\n"
     "      set(q.data(), &format == &qmd::version3 ? qmd::v3::INVALIDATE_SHADER_DATA_CACHE : qmd::v5::INVALIDATE_SHADER_DATA_CACHE,\n"
     f"          {env('NERVE_DATA_INVALIDATE', 1)});\n"),
    ("      const std::uint64_t shared = round_up(std::uint64_t(shared_reserved_bytes) + k.static_shared_bytes + launch.shared_bytes, 128);\n",
     "      const std::uint64_t shared = round_up(std::uint64_t(shared_reserved_bytes) + k.static_shared_bytes + launch.shared_bytes +\n"
     f"                                            {env('NERVE_EXTRA_SHARED', 0)}, 128);\n"),
    ("  for (const qmd::Setting &s : format.starts_next) set(descriptor, s.field, s.value);\n",
     f"  if ({env('NERVE_TASK_CHASING', 1)})\n"
     "    for (const qmd::Setting &s : format.starts_next) set(descriptor, s.field, s.value);\n"),
]
for old, new in edits:
    if old not in source:
        sys.exit(f"knobs.py: {sys.argv[1]} no longer contains: {old.strip()}")
    source = source.replace(old, new, 1)
open(sys.argv[2], "w").write(source)
