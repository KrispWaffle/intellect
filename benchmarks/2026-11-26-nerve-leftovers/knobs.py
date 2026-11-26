"""Write a copy of src/backends/nerve with one change for a measurement.

usage: knobs.py ROOT OUT KNOB

  no-finished-stages  drop the finished-stages word: the reset each submission
                      starts with and the release each launch descriptor but
                      the last makes
  program-queued      an untimed program call returns once its launches are
                      queued, and the download of its results waits for them
  download-no-drain   a download waits for nothing queued before it: wrong in
                      general, and measures what per-buffer waits could save
Fails unless every change it makes applies exactly once.
"""
import shutil
import sys
from pathlib import Path

KNOBS = {
    "no-finished-stages": [
        ("device.cpp",
         "  c.add(SUBCHANNEL_HOST, NVC56F_SEM_ADDR_LO, {low(stages_word), high(stages_word), 0, 0, NVC56F_SEM_EXECUTE_RELEASE});\n",
         ""),
        ("jit.cpp",
         "        write_when_finished(q.data(), format.release0, state->finished_stages_signal(), static_cast<std::uint32_t>(i + 1),\n"
         "                            qmd::RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD);\n",
         ""),
        ("jit.cpp",
         "    write_when_finished(q.data(), format.release0, k.state->finished_stages_signal(), static_cast<std::uint32_t>(offset + i + 1),\n"
         "                        qmd::RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD);\n",
         ""),
    ],
    "program-queued": [
        ("program.cpp",
         "  if (!p.chain.empty()) ProgramAccess::run(p.stages[p.chain.front()], p.work);\n  p.device->drain();\n",
         "  if (!p.chain.empty()) ProgramAccess::run(p.stages[p.chain.front()], p.work);\n  if (p.timed) p.device->drain();\n"),
    ],
    "download-no-drain": [
        ("device.cpp",
         "void Gpu::download(void *data, std::uint64_t address, std::uint64_t bytes) {\n  drain();\n",
         "void Gpu::download(void *data, std::uint64_t address, std::uint64_t bytes) {\n"),
    ],
}


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in KNOBS:
        raise SystemExit(__doc__)
    root, out, knob = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    source = root / "src/backends/nerve"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(source, out)
    for name, old, new in KNOBS[knob]:
        path = out / name
        text = path.read_text()
        if text.count(old) != 1:
            raise SystemExit(f"{knob}: {name} has {text.count(old)} copies of the text it changes")
        path.write_text(text.replace(old, new))


if __name__ == "__main__":
    main()
