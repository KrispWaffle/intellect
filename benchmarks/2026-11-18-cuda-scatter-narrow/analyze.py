"""Summarizes narrow_sweep.cpp passes: python3 analyze.py pass1.csv pass2.csv

For each shape: the kernel Default selects, each kernel's time (the slower of
the passes), and the selected kernel's time over that of main's rule, which
takes cuda_scatter for rows of 8 or more, or of 2 to 7 with width x ids of 256
or more, and the scalar stage otherwise.
"""
import csv
import sys
from collections import defaultdict

times = defaultdict(lambda: defaultdict(list))
selected = {}
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        key = (int(r['rows']), int(r['width']), int(r['ids']))
        times[key][r['kernel']].append(float(r['ms']))
        selected[key] = r['selected']

worst = max(max(v) / min(v) for t in times.values() for v in t.values())
print(f'{len(times)} shapes, {len(sys.argv) - 1} passes, largest pass-to-pass ratio {worst:.3f}')
print()
print('| Table, ids | Selected | scalar us | cuda_scatter us | cuda_walk us | Selected / main |')
print('|---|---|---:|---:|---:|---:|')
chosen, missed, beaten = [], [], []
for (rows, width, ids), t in sorted(times.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
    ms = {k: max(v) for k, v in t.items()}
    main = 'cuda_scatter' if width >= 8 or (width >= 2 and width * ids >= 256) else 'scalar'
    pick = selected[(rows, width, ids)]
    ratio = ms[pick] / ms[main]
    walk = f'{ms["cuda_walk"] * 1000:.1f}' if 'cuda_walk' in ms else 'n/a'
    print(f'| {rows}x{width}, {ids} | {pick} | {ms["scalar"] * 1000:.1f} | {ms["cuda_scatter"] * 1000:.1f} '
          f'| {walk} | {ratio:.2f} |')
    if pick == 'cuda_walk':
        chosen.append(ratio)
    elif 'cuda_walk' in ms and ms['cuda_walk'] < 0.9 * ms[main]:
        missed.append(f'{rows}x{width}, {ids}: walk {ms["cuda_walk"] / ms[main]:.2f} of {main}')
    if pick == 'cuda_walk' and ratio > 1:
        beaten.append(f'{rows}x{width}, {ids}: {ratio:.2f}')
print()
if chosen:
    chosen.sort()
    print(f'Shapes the walk takes: {len(chosen)}; its time over main\'s kernel: median '
          f'{chosen[len(chosen) // 2]:.2f}, range {chosen[0]:.2f} to {chosen[-1]:.2f}')
print('Walk selected and slower than main\'s kernel:', '; '.join(beaten) or 'none')
print('Walk under 0.9 of main\'s kernel but not selected:', '; '.join(missed) or 'none')
