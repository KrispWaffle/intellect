"""#304 against main, per case and thread count, from run_passes.sh's CSVs.

    python3 compare.py [DIR]

For each side, the median of each pass and their mean; the ratio of the means
(head over main, below 1 is faster); "slower" where #304's faster pass is
slower than main's slower pass, beyond the spread between passes. `bits`
says whether the two commits' hashes agree.
"""
import csv
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
rows = {}
for side in ("main", "head"):
    for threads in ("16", "1"):
        for p in ("1", "2"):
            for r in csv.DictReader(open(root / f"{side}-cpu{threads}-pass{p}.csv")):
                rows.setdefault((r["case"], threads, side), []).append(r)
print("| case | threads | main ms (passes) | #304 ms (passes) | #304 / main | slower | bits | other cpus |")
print("|---|---:|---:|---:|---:|---|---|---:|")
for case in dict.fromkeys(k[0] for k in rows):
    for threads in ("16", "1"):
        main, head = rows[(case, threads, "main")], rows[(case, threads, "head")]
        m = [float(r["median_ms"]) for r in main]
        h = [float(r["median_ms"]) for r in head]
        hashes = {r["hash"] for r in main} | {r["hash"] for r in head}
        other = max(float(r["other_cpus"]) for r in main + head)
        print(f"| {case} | {threads} | {statistics.mean(m):.4g} ({'/'.join(f'{x:.4g}' for x in m)}) | "
              f"{statistics.mean(h):.4g} ({'/'.join(f'{x:.4g}' for x in h)}) | "
              f"{statistics.mean(h) / statistics.mean(m):.2f} | {'yes' if min(h) > max(m) else 'no'} | "
              f"{'same' if len(hashes) == 1 else 'differ'} | {other:.1f} |")
