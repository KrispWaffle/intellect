"""Compile a kept CPU JIT program split into translation units, all at once.

  python3 split_compile.py LABEL PROGRAM_C COMPILER PARTS ROUNDS [EXTRA_FLAG...]

Splits a program at kernel boundaries (a #define block after an #undef
block), or a C kernel at its stage functions with the kernel's prelude in
each file, into PARTS contiguous files of about equal size, starts one compiler
per file with the JIT's flags plus EXTRA_FLAGs, and prints
label,compiler,flags,parts,round,wall_ms,cpu_ms, where cpu_ms is the user and
system time of every compiler together. Round 0 warms the page cache and is
not printed.
Every round links the objects into one shared library, so a split that
drops or duplicates a symbol fails.
"""
import os
import re
import resource
import subprocess
import sys
import tempfile
import time

FLAGS = ["-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-math-errno", "-fPIC"]


def kernels(text):
    ends = [m.end() for m in re.finditer(r"(?:^#undef [^\n]*\n)+\n", text, re.M)]
    return [text[a:b] for a, b in zip([0] + ends, ends + [len(text)]) if a < b]


def stages(text):
    """A C kernel's prelude, its stage functions, then its kernel function,
    with a prototype of every stage ahead of the kernel function."""
    lines = text.splitlines(keepends=True)
    starts = [i for i, l in enumerate(lines) if l.startswith("void ") and l.rstrip().endswith("{")]
    begin = []
    for i in starts:
        while i and lines[i - 1].startswith(("#if", "#elif", "#endif", "__attribute__")):
            i -= 1
        begin.append(i)
    prelude = "".join(lines[:begin[0]])
    pieces = ["".join(lines[a:b]) for a, b in zip(begin[:-1], begin[1:])]
    prototypes = "".join(lines[i].rstrip()[:-1].rstrip() + ";\n" for i in starts[:-1])
    pieces.append(prototypes + "".join(lines[begin[-1]:]))
    return prelude, pieces


def split(blocks, parts):
    total = sum(len(b) for b in blocks)
    out, current, size = [], [], 0
    for b in blocks:
        current.append(b)
        size += len(b)
        if size >= total * (len(out) + 1) / parts and len(out) < parts - 1:
            out.append("".join(current))
            current = []
    if current:
        out.append("".join(current))
    return out


def children_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (r.ru_utime + r.ru_stime) * 1000


def main():
    label, source, compiler = sys.argv[1:4]
    parts, rounds = int(sys.argv[4]), int(sys.argv[5])
    extra = sys.argv[6:]
    text = open(source).read()
    if parts == 1:
        files = [text]
    elif "#undef" in text:
        files = split(kernels(text), parts)
        assert "".join(files) == text, "the split must keep every byte"
    else:
        prelude, pieces = stages(text)
        files = [prelude + part for part in split(pieces, parts)]
    with tempfile.TemporaryDirectory() as work:
        names = []
        for i, part in enumerate(files):
            names.append(os.path.join(work, f"part{i}.c"))
            open(names[-1], "w").write(part)
        for r in range(rounds + 1):
            objects = [n[:-2] + ".o" for n in names]
            for o in objects:
                if os.path.exists(o):
                    os.remove(o)
            cpu = children_cpu()
            start = time.perf_counter()
            procs = [subprocess.Popen([compiler, *FLAGS, *extra, "-c", n, "-o", o])
                     for n, o in zip(names, objects)]
            codes = [p.wait() for p in procs]
            wall = (time.perf_counter() - start) * 1000
            cpu = children_cpu() - cpu
            if any(codes):
                sys.exit(f"a compiler failed: {codes}")
            subprocess.run([compiler, "-shared", *objects, "-o", os.path.join(work, "m.so"), "-lm"],
                           check=True)
            if r:
                print(f"{label},{os.path.basename(compiler)},{' '.join(extra)},{len(files)},{r},{wall:.1f},{cpu:.1f}",
                      flush=True)


main()
