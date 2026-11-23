"""Summarizes compile_memory.cpp's clang log per kernel.

For each kernel: the clang processes that compiled a .c file, the largest
peak of one (what the per-compiler limit sees), the sum of every peak (an
upper bound on what they held together), the largest sum over processes
running at one instant (still an upper bound: peaks need not coincide, and
shared pages count once per process), the wall time from the first start to
the last end, the slowest file, and nonzero exits.
    python3 summarize.py clang.log [LIMIT_GIB]
"""
import sys

GIB = 1 << 20  # KiB per GiB


def main():
    rows = []
    with open(sys.argv[1]) as log:
        for line in log:
            f = line.split()
            if len(f) < 7:
                continue
            start, end, peak, secs = float(f[0]), float(f[1]), int(f[2]), float(f[3])
            rows.append((f[5], start, end, peak, secs, f[4], f[6:]))
    if not rows:
        sys.exit("summarize: no clang process compiled a .c file")
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else None
    print("kernel  files  max_file_GiB  sum_GiB  max_concurrent_GiB  wall_s  slowest_file_s  failed")
    worst = 0.0
    for kernel in dict.fromkeys(r[0] for r in rows):
        mine = [r for r in rows if r[0] == kernel]
        concurrent = max(sum(o[3] for o in mine if o[1] <= r[1] < o[2]) for r in mine)
        failed = sum(r[5] != "0" for r in mine)
        largest = max(r[3] for r in mine) / GIB
        worst = max(worst, largest)
        print(f"{kernel}  {len(mine)}  {largest:.3f}  {sum(r[3] for r in mine) / GIB:.3f}  "
              f"{concurrent / GIB:.3f}  {max(r[2] for r in mine) - min(r[1] for r in mine):.1f}  "
              f"{max(r[4] for r in mine):.1f}  {failed}")
    if limit:
        print(f"largest file {worst:.3f} GiB is {worst / limit:.2f} of the {limit:g} GiB limit")


main()
