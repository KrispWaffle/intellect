"""Counts the C stage functions whose text is the same at two sizes.

    python3 compare.py DUMP_DIR > stages.md

DUMP_DIR is what dump_sources.cpp wrote. Each workload's first size is
compared with each other size, kernel by kernel in compile order and stage by
stage. A stage matches at one of three levels:

  raw      byte-identical, the kernel name included
  named    identical once the kernel name, which program stages build from
           their output shape, is replaced by one placeholder
  numbered identical once local variables (tmp, idx, acc, start, i, lo, hi and t, each with its IOp id) are also renumbered
           in order of first use

A module matches when every stage and every kernel's prelude does: the cache
keys a whole module, and a CPU program compiles as one. A stage that differs
even when numbered is classified by the first line that differs.
"""
import collections
import pathlib
import re
import sys

STAGE = re.compile(r"^void (\w+)_stage_(\d+)\(", re.M)
LOCAL = re.compile(r"\b(tmp|idx|acc|start|i|lo|hi|t)(\d+)\b")


def kernels(directory):
    out = []
    for path in sorted(directory.glob("*.c")):
        text = path.read_text()
        first, _, body = text.partition("\n")
        out.append((first.removeprefix("// kernel "), body))
    return out


def split(name, body):
    """Prelude, stage functions in order, and the entry function."""
    starts = [m for m in STAGE.finditer(body) if m.group(1) == name]
    entry = body.find("\nvoid " + name + "(")
    if not starts or entry < 0:
        return body, [], ""
    stages = []
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else entry + 1
        stages.append(body[m.start():end])
    return body[: starts[0].start()], stages, body[entry + 1 :]


def named(text, name):
    return re.sub(r"\b" + re.escape(name) + r"(?=_stage_|\b)", "K", text)


def numbered(text):
    seen = {}

    def rename(m):
        return seen.setdefault(m.group(0), m.group(1) + "#" + str(len(seen)))

    return LOCAL.sub(rename, text)


def kind(a, b):
    """What the first differing line of two numbered stages holds."""
    la, lb = a.splitlines(), b.splitlines()
    if len(la) != len(lb):
        return "structure: different statements"
    for x, y in zip(la, lb):
        if x == y:
            continue
        tx, ty = re.findall(r"[\w.]+|\S", x), re.findall(r"[\w.]+|\S", y)
        if len(tx) != len(ty):
            return "structure: different statements"
        if "main_end" in x or "tail_" in x:
            return "whole: tail split constant"
        if x.lstrip().startswith("for ("):
            return "loop bound: extent in a for"
        if x.lstrip().startswith("if ("):
            return "guard: extent in a condition"
        if any(re.fullmatch(r"[\d.]+e?[-+]?\d*f", t) for t, u in zip(tx, ty) if t != u):
            return "folded: float constant from a size"
        if re.match(r"\s*int ", x):
            return "index: stride or divisor in index arithmetic"
        return "other: " + x.strip()[:60]
    return "identical"


def main():
    root = pathlib.Path(sys.argv[1])
    runs = collections.defaultdict(dict)
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "cache"):
        workload, _, size = d.name.rpartition("-")
        runs[workload][int(size)] = kernels(d)
    kinds = collections.defaultdict(collections.Counter)
    print("| Workload | Sizes | Kernels | Stages | Raw | Named | Numbered | Stage bytes, numbered | Module, numbered |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for workload, by_size in runs.items():
        sizes = sorted(by_size)
        base = sizes[0]
        for other in sizes[1:]:
            a, b = by_size[base], by_size[other]
            if len(a) != len(b):
                print(f"| {workload} | {base}, {other} | {len(a)} vs {len(b)} | | | | | | differs |")
                continue
            count = collections.Counter()
            for (na, ba), (nb, bb) in zip(a, b):
                pa, sa, _ = split(na, ba)
                pb, sb, _ = split(nb, bb)
                if len(sa) != len(sb):
                    count["stages"] += max(len(sa), len(sb))
                    if other == sizes[1]:
                        kinds[workload]["structure: different stage count"] += 1
                    continue
                kernel_same = numbered(named(pa, na)) == numbered(named(pb, nb))
                for x, y in zip(sa, sb):
                    count["stages"] += 1
                    count["bytes"] += len(x)
                    count["raw"] += x == y
                    nx, ny = named(x, na), named(y, nb)
                    count["named"] += nx == ny
                    mx, my = numbered(nx), numbered(ny)
                    count["numbered"] += mx == my
                    count["same bytes"] += len(x) if mx == my else 0
                    kernel_same &= mx == my
                    if mx != my and other == sizes[1]:
                        kinds[workload][kind(mx, my)] += 1
                count["kernels"] += kernel_same
            module = "matches" if count["kernels"] == len(a) else "differs"
            print(f"| {workload} | {base}, {other} | {len(a)} | {count['stages']} | {count['raw']} | "
                  f"{count['named']} | {count['numbered']} | {100 * count['same bytes'] / count['bytes']:.0f}% | {module} |")
    print()
    every = sorted({k for c in kinds.values() for k in c})
    print("What differs first in each stage that differs when numbered, at the first two sizes:")
    print()
    print("| What differs | " + " | ".join(kinds) + " |")
    print("|---|" + "---:|" * len(kinds))
    for k in every:
        print(f"| {k} | " + " | ".join(str(c[k]) for c in kinds.values()) + " |")

main()
