"""Counts the SASS instructions of tc_sweep.cpp's dumped sources, compiled as
the runtime compiles them: NVRTC with its options, then ptxas for the GPU's
architecture. ARCH defaults to 86 (RTX 3060 Ti); CUDA names the toolkit.

    intellect tc_sweep.cpp --case 1024 --samples 1 --dump DIR
    python3 sass_counts.py DIR/1024-today.cu DIR/1024-tf32.cu DIR/1024-half.cu
"""
import ctypes
import os
import re
import subprocess
import sys
import tempfile

CUDA = os.environ.get("CUDA", "/usr/local/cuda")
ARCH = os.environ.get("ARCH", "86")
OPTIONS = [f"--gpu-architecture=compute_{ARCH}", "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"]
nvrtc = ctypes.CDLL(f"{CUDA}/lib64/libnvrtc.so")
KINDS = ("HMMA", "FFMA", "FMUL", "FADD", "F2FP", "LDS", "LDG", "STS", "STG", "BAR")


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


def counts(path):
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/k.ptx", "w") as f:
            f.write(ptx(open(path).read()))
        subprocess.run([f"{CUDA}/bin/ptxas", f"-arch=sm_{ARCH}", "-O3", f"{tmp}/k.ptx", "-o", f"{tmp}/k.cubin"],
                       check=True)
        sass = subprocess.run([f"{CUDA}/bin/cuobjdump", "-sass", f"{tmp}/k.cubin"],
                              capture_output=True, text=True, check=True).stdout
    ops = re.findall(r"^\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9]*(?:\.[A-Z0-9]+)*)", sass, re.M)
    found = {}
    for op in ops:
        if op.split(".")[0] in KINDS:
            found[op] = found.get(op, 0) + 1
    return " ".join(f"{k} {v}" for k, v in sorted(found.items())) + f" (all {len(ops)})"


for path in sys.argv[1:]:
    print(f"{os.path.basename(path)}: {counts(path)}")
