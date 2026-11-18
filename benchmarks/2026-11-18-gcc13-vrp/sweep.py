"""Prints, per variant in VARIANTS, how many of --programs random C stage
loops of maxima, minima, relus and arithmetic fail to compile.

    python3 sweep.py /usr/bin/gcc --programs 3000 --seed 3
"""
import argparse
import concurrent.futures
import random
import resource
import subprocess
import tempfile
from pathlib import Path

MAIN = lambda a, b, op: f"({a} {op} {b} || {a} != {a}) ? {a} : {b}"
VARIANTS = {
    "main": (MAIN, ""),
    "no-tree-vrp": (MAIN, '__attribute__((optimize("no-tree-vrp")))\n'),
    "nan-first": (lambda a, b, op: f"({a} != {a} || {a} {op} {b}) ? {a} : {b}", ""),
}
JIT_FLAGS = ["-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-math-errno", "-fPIC", "-c"]


def program(seed, index, spell, attribute):
    rng = random.Random(seed * 100003 + index)
    values = ["x0", "x1"] + (["v"] if rng.random() < 0.5 else [])
    lines = []
    for t in range(rng.randint(2, 7)):
        kind = rng.choice(["max", "min", "max", "min", "relu", "sub", "add", "mul", "abs"])
        a = rng.choice(values[-2:])
        if rng.random() < 0.25:
            b = rng.choice(["0.0f", "1.0f", "-1.0f"])
        else:
            b = rng.choice(values[-3:] if rng.random() < 0.6 else values)
        if kind in ("max", "min"):
            e = spell(a, b, ">" if kind == "max" else "<")
        elif kind == "relu":
            e = spell(a, "0.0f", ">")
        elif kind == "abs":
            e = f"fabsf({a})"
        else:
            e = f"{a} {dict(sub='-', add='+', mul='*')[kind]} {b}"
        lines.append(f"    float t{t} = {e};")
        values.append(f"t{t}")
    return ("float fabsf(float);\n" + attribute +
            "void f(float *restrict in, float *restrict w, float *restrict o, int begin, int end) {\n"
            "  for (int i = begin; i < end; i++) {\n"
            "    float x0 = in[0];\n    float x1 = in[1];\n    float v = w[i];\n"
            + "\n".join(lines) + f"\n    o[i] = {values[-1]} - x1;\n  }}\n}}\n")


def limit_memory():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def compiles(compiler, path, seconds):
    try:
        r = subprocess.run([compiler, *JIT_FLAGS, str(path), "-o", "/dev/null"], capture_output=True,
                           timeout=seconds, preexec_fn=limit_memory)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("compiler")
    p.add_argument("--programs", type=int, default=3000)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--timeout", type=float, default=20)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        jobs = []
        for index in range(args.programs):
            for name, (spell, attribute) in VARIANTS.items():
                path = Path(work) / f"p{index:04d}.{name}.c"
                path.write_text(program(args.seed, index, spell, attribute))
                jobs.append((name, path))
        failed = {name: [] for name in VARIANTS}
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            results = pool.map(lambda job: compiles(args.compiler, job[1], args.timeout), jobs)
            for (name, path), ok in zip(jobs, results):
                if not ok:
                    failed[name].append(path.name)
    for name, files in failed.items():
        print(f"{name}: {len(files)} of {args.programs} failed {' '.join(files[:10])}")


if __name__ == "__main__":
    main()
