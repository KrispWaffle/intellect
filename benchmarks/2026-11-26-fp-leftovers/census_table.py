"""Sum the CENSUS lines of each program's log into one table.

Usage: python3 census_table.py LOG_DIR
Each cell is firings/elements summed over the graphs the program optimized.
"""
import collections, pathlib, sys

KEYS = ["mul_zero", "sub_self", "add_pos_zero", "add_neg_zero", "mul_const_mul_const",
        "exp_sub_log", "div_const_other", "div_const_pow2", "div_broadcast_divisor",
        "div_elementwise", "reduce_minmax(in-elems)", "elementwise_minmax"]
rows = []
for log in sorted(pathlib.Path(sys.argv[1]).glob("*.log")):
    total = collections.defaultdict(lambda: [0, 0])
    graphs = 0
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith("CENSUS"):
            continue
        graphs += 1
        for item in line.split()[1:]:
            key, value = item.split("=")
            count, elems = value.split("/")
            total[key][0] += int(count)
            total[key][1] += int(elems)
    rows.append((log.stem, graphs, total))
print("| program | graphs | " + " | ".join(KEYS) + " |")
print("|---|---:|" + "---:|" * len(KEYS))
for name, graphs, total in rows:
    cells = [f"{total[k][0]}/{total[k][1]}" if total[k][0] else "0" for k in KEYS]
    print(f"| {name} | {graphs} | " + " | ".join(cells) + " |")
