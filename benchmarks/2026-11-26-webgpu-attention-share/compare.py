"""compare.py DIR: per attention of attention.cpp, the GPU time of a call
(the sum of its stages' median times) in each variant and pass that kernels.sh
wrote to DIR, in microseconds."""
import collections, csv, glob, os, re, sys
table = collections.defaultdict(dict)
for path in sorted(glob.glob(os.path.join(sys.argv[1], '*.csv'))):
    variant = os.path.basename(path)[:-4]
    for r in csv.reader(open(path)):
        name = re.sub(r'_stage_\d+$', '', r[0])
        table[name][variant] = table[name].get(variant, 0.0) + float(r[7])
variants = sorted({v for row in table.values() for v in row})
print(f"{'attention':18s}" + ''.join(f"{v:>11s}" for v in variants))
for name, row in table.items():
    print(f"{name:18s}" + ''.join(f"{row.get(v, float('nan')):11.1f}" for v in variants))
