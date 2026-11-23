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
CASES = ("matmul 256^3", "matmul 512^3", "matmul 1024^3", "relu(x @ w + b) 512x1024x1024", "transformer step")
rows = {}
for side in ("main", "head"):
    for threads in ("16", "1"):
        for p in ("1", "2"):
            path = root / f"{side}-cpu{threads}-pass{p}.csv"
            found = list(csv.DictReader(open(path)))
            if sorted(r["case"] for r in found) != sorted(CASES):
                sys.exit(f"{path}: cases {[r['case'] for r in found]}, not one row of each of {list(CASES)}")
            for r in found:
                if r["threads"] != threads:
                    sys.exit(f"{path}: {r['case']} ran on {r['threads']} threads, not {threads}")
                rows.setdefault((r["case"], threads, side), []).append(r)
print("| case | threads | main ms (passes) | #304 ms (passes) | #304 / main | slower | bits | other cpus |")
print("|---|---:|---:|---:|---:|---|---|---:|")
for case in CASES:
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
