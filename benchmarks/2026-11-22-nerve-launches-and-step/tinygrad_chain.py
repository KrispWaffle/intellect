"""Runs a chain that `bench dump` wrote on a tinygrad device, through
tinygrad's runtime and NVRTC, with bench.cpp's rounds.

    python -I tinygrad_chain.py <dump dir> <NV|CUDA>

"launch by launch" calls each program the way tinygrad's runtime does, one
submission per launch on NV. On NV, "one queue" puts every launch of a call in
one hardware queue, as tinygrad's graph does. Prints "SKIP:" and exits 0 when
tinygrad cannot open the device.

On NV each launch takes its arguments, and its descriptor, from a 16 MiB arena
that tinygrad reuses from the start once it is full, whether or not the GPU
has run what it held. "queued" therefore waits whenever the calls since the
last wait could fill half of it: every 40 or so calls of a 64-launch chain.
"""
import sys
import time
from pathlib import Path

from tinygrad import Device, dtypes
from tinygrad.device import Buffer, TinyELF

ROUNDS, CALLS, WARMUP = 7, 2000, 200
MODES = ("waits", "queued")
NAN = b"\xff\xff\xff\x7f"


def main():
    out_dir, name = Path(sys.argv[1]), sys.argv[2]
    try:
        dev = Device[name]
    except Exception as e:
        print(f"SKIP: tinygrad {name} does not open this GPU: {type(e).__name__}: {e}")
        return
    source = (out_dir / "kernel.cu").read_text()
    launches = [(e, int(g), int(b)) for e, g, b in
                (line.split() for line in (out_dir / "launches.txt").read_text().splitlines())]
    bindings = [(role, int(n)) for role, n in
                (line.split() for line in (out_dir / "bindings.txt").read_text().splitlines())]
    expected = (out_dir / "expected.bin").read_bytes()

    signature = tuple((f"p{i}", i, dtypes.float32, (n,)) for i, (_, n) in enumerate(bindings))
    lib = dev.renderer.compiler.compile(source)
    programs = [dev.runtime(TinyELF(lib, entry, dev.renderer.target, signature)) for entry, _, _ in launches]

    def read(buffer):
        dev.synchronize()
        view = memoryview(bytearray(buffer.nbytes))
        dev.allocator._copyout(view, buffer._buf)
        return view

    def write(buffer, data):
        dev.allocator._copyin(buffer._buf, memoryview(bytearray(data)))
        dev.synchronize()

    class Series:
        """One path and mode, with buffers of its own."""

        def __init__(self, path):
            self.buffers = []
            for i, (role, n) in enumerate(bindings):
                initial = (out_dir / f"input{i}.bin").read_bytes() if role == "input" else None
                self.buffers.append(Buffer(name, n, dtypes.float32, initial_value=initial).ensure_allocated())
            self.counter, self.output = self.buffers[1], self.buffers[-1]
            raw = [b._buf for b in self.buffers]
            if path == "launch by launch":
                def call():
                    for p, (_, grid, block) in zip(programs, launches):
                        p(*raw, global_size=(grid, 1, 1), local_size=(block, 1, 1))
            else:
                # Each call takes fresh arguments, as a program call does: a
                # launch's descriptor lives with them, and an earlier call may
                # still be queued.
                def call():
                    q = dev.hw_compute_queue_t().wait(dev.timeline_signal, dev.timeline_value - 1).memory_barrier()
                    for p, (_, grid, block) in zip(programs, launches):
                        q.exec(p, p.fill_kernargs(tuple(raw)), (grid, 1, 1), (block, 1, 1))
                    q.signal(dev.timeline_signal, dev.next_timeline()).submit(dev)
            self.call = call

        def start(self):
            write(self.output, NAN * bindings[-1][1])
            write(self.counter, bytes(4))

        def check(self, label, calls):
            if read(self.output).tobytes() != expected:
                sys.exit(f"FAILED: tinygrad {name} {label}: the result differs from the host's")
            counted = read(self.counter).cast("f")[0]
            if counted != calls:
                sys.exit(f"FAILED: tinygrad {name} {label}: the GPU counted {counted:.0f} of {calls} calls")

    arena = getattr(dev, "kernargs_offset_allocator", None)
    calls_per_wait = max(1, arena.size // (2 * sum(p.kernargs_alloc_size for p in programs))) if arena else None

    def run(s, calls, wait_each):
        for k in range(calls):
            s.call()
            if wait_each or (calls_per_wait and (k + 1) % calls_per_wait == 0):
                dev.synchronize()
        dev.synchronize()

    paths = ["launch by launch"] + (["one queue"] if name == "NV" else [])
    series = {(path, mode): Series(path) for path in paths for mode in MODES}
    for (path, mode), s in series.items():
        s.start()
        s.call()
        s.check(f"{path}, {mode}, one call", 1)
        s.start()
        run(s, WARMUP, False)
        s.check(f"{path}, {mode}, warm-up", WARMUP)

    us = {key: [] for key in series}
    for r in range(ROUNDS):
        for (path, mode), s in series.items():
            s.start()
            start = time.perf_counter()
            run(s, CALLS, mode == "waits")
            us[path, mode].append((time.perf_counter() - start) / CALLS * 1e6)
            s.check(f"{path}, {mode}, round {r}", CALLS)

    print(f"{len(launches)} launches per call: every round of every path matched the host bit for bit from a "
          f"poisoned output, and the GPU counted every call")
    for (path, mode), times in us.items():
        v = sorted(times)
        label = f"tinygrad {name} {path}, {mode}"
        print(f"{label:<34} median {v[len(v) // 2]:8.2f} us  (min {v[0]:.2f}, max {v[-1]:.2f}; {len(v)} rounds)")


if __name__ == "__main__":
    main()
