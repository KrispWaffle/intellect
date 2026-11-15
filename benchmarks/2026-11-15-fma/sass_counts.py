"""Counts a CUDA kernel's FP, shared-memory and barrier instructions, as
written and with every __fadd_rn of a __fmul_rn product fused into __fmaf_rn
(fma_sweep.cpp's rewrite). NVRTC compiles with the runtime's options and
ptxas for sm_120. CUDA names the toolkit, default /usr/local/cuda.

    python3 sass_counts.py tile.cu
"""
import ctypes
import os
import re
import subprocess
import sys
import tempfile

CUDA = os.environ.get("CUDA", "/usr/local/cuda")
OPTIONS = ["--gpu-architecture=compute_120", "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"]
nvrtc = ctypes.CDLL(f"{CUDA}/lib64/libnvrtc.so")


def ptx(source):
    program = ctypes.c_void_p()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"k.cu", 0, None, None):
        raise SystemExit("nvrtcCreateProgram failed")
    options = (ctypes.c_char_p * len(OPTIONS))(*[o.encode() for o in OPTIONS])
    failed = nvrtc.nvrtcCompileProgram(program, len(OPTIONS), options)
    size = ctypes.c_size_t()
    if failed:
        nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(program, log)
        raise SystemExit(log.value.decode())
    nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size))
    text = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetPTX(program, text)
    return text.value.decode()


def fuse(source):
    products = dict((m[0], m[1:]) for m in re.findall(r"float (v\d+) = __fmul_rn\(([^(),]+), ([^(),]+)\);", source))

    def add(m):
        a, b = m.group(1), m.group(2)
        for product, other in ((b, a), (a, b)):
            if product in products:
                return f"__fmaf_rn({products[product][0]}, {products[product][1]}, {other})"
        return m.group(0)

    return re.sub(r"__fadd_rn\(([^(),]+), ([^(),]+)\)", add, source)


def counts(source):
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/k.ptx", "w") as f:
            f.write(ptx(source))
        subprocess.run([f"{CUDA}/bin/ptxas", "-arch=sm_120", "-O3", f"{tmp}/k.ptx", "-o", f"{tmp}/k.cubin"], check=True)
        sass = subprocess.run([f"{CUDA}/bin/cuobjdump", "-sass", f"{tmp}/k.cubin"],
                              capture_output=True, text=True, check=True).stdout
    found = {}
    for op in re.findall(r"^\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9]*(?:\.[A-Z0-9]+)*)", sass, re.M):
        if op.split(".")[0] in ("FFMA", "FMUL", "FADD", "LDS", "LDG", "STS", "BAR"):
            found[op] = found.get(op, 0) + 1
    return " ".join(f"{k} {v}" for k, v in sorted(found.items()))


source = open(sys.argv[1]).read()
print("today:", counts(source))
print("fma:  ", counts(fuse(source)))
