"""Compiles sweep.py's random stage loops of maxima, minima, relus and
arithmetic with NVRTC, as CUDA kernels in the CUDA renderer's spelling, each
in its own process, and prints the slowest compiles and the largest peak
resident memory.

    python3 nvrtc_sweep.py /usr/local/cuda/lib64/libnvrtc.so --programs 3000 --seed 3
    python3 nvrtc_sweep.py LIBNVRTC --file kernel.cu   # one CUDA source file
"""
import argparse
import concurrent.futures
import ctypes
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-11-18-gcc13-vrp"))
import sweep  # noqa: E402

OPTIONS = ["--gpu-architecture=compute_86", "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"]


def cuda_source(seed, index):
    c = sweep.program(seed, index, sweep.MAIN, "")
    c = c.replace("float fabsf(float);\n", "")
    c = c.replace("void f(float *restrict in, float *restrict w, float *restrict o, int begin, int end)",
                  'extern "C" __global__ void f(const float *__restrict__ in, const float *__restrict__ w, '
                  "float *__restrict__ o, int begin, int end)")
    return c


def compile_one(library, source):
    nvrtc = ctypes.CDLL(library)
    program = ctypes.c_void_p()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"k.cu", 0, None, None):
        raise SystemExit("nvrtcCreateProgram failed")
    options = (ctypes.c_char_p * len(OPTIONS))(*[o.encode() for o in OPTIONS])
    start = time.perf_counter()
    status = nvrtc.nvrtcCompileProgram(program, len(OPTIONS), options)
    seconds = time.perf_counter() - start
    size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size))
    return {"status": status, "seconds": seconds, "ptx_bytes": size.value,
            "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def baseline(library):
    ctypes.CDLL(library)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run_child(library, source):
    out = subprocess.run([sys.executable, "-I", __file__, library, "--child"], input=source, text=True,
                         capture_output=True, timeout=600)
    if out.returncode:
        return {"status": "crashed", "returncode": out.returncode, "stderr": out.stderr[-500:]}
    return json.loads(out.stdout)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("library")
    p.add_argument("--programs", type=int, default=3000)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--file")
    p.add_argument("--child", action="store_true")
    args = p.parse_args()
    if args.child:
        print(json.dumps(compile_one(args.library, sys.stdin.read())))
        return
    print(f"process with libnvrtc loaded and nothing compiled: {baseline(args.library)} KB peak resident")
    if args.file:
        jobs = [(args.file, Path(args.file).read_text())]
    else:
        jobs = [(f"p{i:04d}", cuda_source(args.seed, i)) for i in range(args.programs)]
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda job: run_child(args.library, job[1]), jobs))
    failed = [name for (name, _), r in zip(jobs, results) if r["status"] != 0]
    print(f"{len(jobs)} compiled, {len(failed)} failed {' '.join(failed[:10])}")
    ok = [(name, r) for (name, _), r in zip(jobs, results) if r["status"] == 0]
    for key, unit in (("seconds", "s"), ("max_rss_kb", "KB")):
        worst = sorted(ok, key=lambda item: item[1][key])[-3:]
        print(f"largest {key}: " + ", ".join(f"{name} {r[key]:.3f} {unit}" if key == "seconds"
                                              else f"{name} {r[key]} {unit}" for name, r in worst))


if __name__ == "__main__":
    main()
