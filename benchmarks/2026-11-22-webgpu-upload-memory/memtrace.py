#!/usr/bin/env python3
"""Run a command and sample the memory of its whole process tree.

Usage: memtrace.py OUT.tsv -- COMMAND...
Writes one row per 50 ms sample: seconds, then the summed VmRSS, RssAnon,
RssFile and RssShmem in MB of every live descendant, and the largest VmHWM
seen, and the machine's used memory (MemTotal - MemAvailable) minus its
value at start. Prints the peak of each column at the end.
"""
import os, subprocess, sys, time

out_path = sys.argv[1]
cmd = sys.argv[sys.argv.index("--") + 1:]


def children(pid):
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            return [int(c) for c in f.read().split()]
    except OSError:
        return []


def tree(root):
    pids, todo = [], [root]
    while todo:
        p = todo.pop()
        pids.append(p)
        todo.extend(children(p))
    return pids


def status(pid):
    fields = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmHWM"):
                    fields[k] = int(v.split()[0]) / 1024
    except OSError:
        pass
    return fields


def used_mb():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, _, v = line.partition(":")
            info[k] = int(v.split()[0]) / 1024
    return info["MemTotal"] - info["MemAvailable"]


base_used = used_mb()
start = time.monotonic()
proc = subprocess.Popen(cmd)
keys = ("VmRSS", "RssAnon", "RssFile", "RssShmem")
peak = dict.fromkeys(keys + ("VmHWM", "SysUsedDelta"), 0.0)
with open(out_path, "w") as out:
    out.write("t\t" + "\t".join(keys) + "\tVmHWM\tSysUsedDelta\n")
    while proc.poll() is None:
        sums = dict.fromkeys(keys, 0.0)
        hwm = 0.0
        for pid in tree(proc.pid):
            s = status(pid)
            for k in keys:
                sums[k] += s.get(k, 0.0)
            hwm = max(hwm, s.get("VmHWM", 0.0))
        for k in keys:
            peak[k] = max(peak[k], sums[k])
        peak["VmHWM"] = max(peak["VmHWM"], hwm)
        sys_delta = used_mb() - base_used
        peak["SysUsedDelta"] = max(peak["SysUsedDelta"], sys_delta)
        out.write(f"{time.monotonic() - start:.2f}\t" + "\t".join(f"{sums[k]:.0f}" for k in keys) + f"\t{hwm:.0f}\t{sys_delta:.0f}\n")
        out.flush()
        time.sleep(0.05)
print("exit", proc.returncode, "seconds", round(time.monotonic() - start, 1),
      " ".join(f"peak_{k}={v:.0f}MB" for k, v in peak.items()), flush=True)
sys.exit(proc.returncode)
