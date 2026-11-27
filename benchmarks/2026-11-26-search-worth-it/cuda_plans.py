"""Whether two builds plan a CUDA program's stages alike.

Each trace is `VIZ=1 VIZ_PATH=<file>` of `worth_it <workload> cuda off` from one
build, with empty caches. Prints, for each workload, the stage count of both
and how many stages differ in summary, schedule, chunk, transformations or reason.
    python3 cuda_plans.py DIR mnist transformer gpt2
reads DIR/<workload>-main.json and DIR/<workload>-top.json.
"""
import json
import sys


def stages(path):
    with open(path) as f:
        trace = json.load(f)
    found = []
    for kernel in trace["kernels"]:
        for step in kernel["steps"]:
            if step.get("kind") == "schedule":
                found += [(s.get("summary"), s.get("schedule"), s.get("chunk"), json.dumps(s.get("transforms")), s.get("reason"))
                          for s in step["stages"]]
    if not found:
        raise SystemExit(f"{path} holds no scheduled stages")
    return found


def main():
    directory, workloads = sys.argv[1], sys.argv[2:]
    if not workloads:
        raise SystemExit("usage: cuda_plans.py DIR WORKLOAD...")
    differing = 0
    for workload in workloads:
        a = stages(f"{directory}/{workload}-main.json")
        b = stages(f"{directory}/{workload}-top.json")
        changed = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
        differing += changed
        print(f"{workload}: {len(a)} and {len(b)} stages, {changed} differ")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
