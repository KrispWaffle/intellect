#!/usr/bin/env python3
"""analyze.py: tables from the two passes of strict_sums.cpp, row_groups.cpp and
tree_lanes.cpp.

Times are the mean of the two passes' medians, in microseconds. "agree" is the
largest relative gap between the passes over the columns shown.
"""
import csv, math, sys
from pathlib import Path

here = Path(__file__).parent
def passes(name):
    return [list(csv.DictReader(open(here / f'{name}-pass{p}.csv'))) for p in (1, 2)]

def num(row, key):
    return float(row[key])

def strict():
    one, two = passes('strict-sums')
    assert len(one) == len(two)
    cols = ['scalar256', 'scalar32', 'tile32', 'staged4096', 'tree', 'tree32', 'tree64', 'tree256', 'tree1024']
    worst = 0
    print('| Group | Sum | Outputs | Terms | Default today | Replacement | scalar256 | scalar32 | tile32 | '
          'staged4096 | tree (Fast) | tree32 | tree64 | tree256 | tree1024 | Layout / replacement |')
    print('|---|---|---:|---:|---|---|' + '---:|' * 10)
    rows = []
    for a, b in zip(one, two):
        assert (a['shape'], a['axes'], a['op']) == (b['shape'], b['axes'], b['op'])
        t = {}
        for c in cols:
            x, y = num(a, c + '_ms'), num(b, c + '_ms')
            t[c] = (x + y) / 2 * 1000
            if not math.isnan(x):
                worst = max(worst, abs(x - y) / min(x, y))
        plan = a['default_plan']
        today = ('staged4096' if 'staged' in plan else 'scalar32' if '32-thread' in plan else 'scalar256')
        fast = 'tree' if 'tree sum' in a['fast_plan'] else 'scalar256'
        ratio = t[today] / t[fast]
        cell = lambda c: 'n/a' if math.isnan(t[c]) else f'{t[c]:.2f}'
        name = f"{a['op']} [{a['shape'].replace('x', ',')}] axes {a['axes'].replace('x', ',')}"
        print(f"| {a['group']} | {name} | {a['outputs']} | {a['terms']} | {today} | {fast} | "
              + ' | '.join(cell(c) for c in cols) + f' | {ratio:.2f} |')
        rows.append((a, t, today, fast, ratio))
    print(f'\npasses agree within {worst * 100:.1f}% (largest gap over all cells)')
    slower = [(a, t, today, fast, r) for a, t, today, fast, r in rows if r < 0.95 and today != fast]
    print(f'\nreplacement slower than the layout by more than 5%: {len(slower)} of {len(rows)}')
    for a, t, today, fast, r in slower:
        print(f"  {a['op']} {a['shape']} axes {a['axes']}: {today} {t[today]:.2f} us, {fast} {t[fast]:.2f} us, "
              f"scalar32 {t['scalar32']:.2f}, tree32 {t['tree32']:.2f}, tree64 {t['tree64']:.2f}")
    print('\nlargest tree difference from the strict sum, as a share of the rounding bound: '
          f"{max(max(num(a, 'tree_max_of_bound'), num(b, 'tree_max_of_bound')) for a, b in zip(one, two)):.3f}")

def rows():
    one, two = passes('row-groups')
    worst = 0
    print('\n| Case | Baseline | Default (CudaRow) | Default with CudaTreeRow | Fast | Tree rows / CudaRow | '
          'Largest difference | Of output scale |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for a, b in zip(one, two):
        t = []
        for c in ('baseline', 'default', 'tree_rows', 'fast'):
            x, y = num(a, c + '_ms'), num(b, c + '_ms')
            t.append((x + y) / 2 * 1000)
            worst = max(worst, abs(x - y) / min(x, y))
        name = f"{a['case']} N={a['size']}" + (f" heads={a['heads']}" if a['heads'] != '1' else '')
        print(f"| {name} | {t[0]:.2f} | {t[1]:.2f} | {t[2]:.2f} | {t[3]:.2f} | {t[2] / t[1]:.2f} | "
              f"{max(num(a, 'fast_max_diff'), num(b, 'fast_max_diff')):.1e} | "
              f"{max(num(a, 'fast_diff_of_scale'), num(b, 'fast_diff_of_scale')):.1e} |")
    print(f'\npasses agree within {worst * 100:.1f}%')

def lanes():
    one, two = passes('tree-lanes')
    cols = ['scalar256', 'scalar32', 'tree', 'tree32', 'tree64', 'tree128', 'tree256', 'tree512', 'tree1024']
    worst = 0
    print('\n| Axis | Op | Outputs | Terms | ' + ' | '.join(cols) + ' | Fastest |')
    print('|---|---|---:|---:|' + '---:|' * len(cols) + '---|')
    for a, b in zip(one, two):
        t = {}
        for c in cols:
            x, y = num(a, c + '_ms'), num(b, c + '_ms')
            t[c] = (x + y) / 2 * 1000
            if not math.isnan(x):
                worst = max(worst, abs(x - y) / min(x, y))
        best = min((v, c) for c, v in t.items() if not math.isnan(v))[1]
        print(f"| {a['group']} | {a['op']} | {a['outputs']} | {a['terms']} | "
              + ' | '.join('n/a' if math.isnan(t[c]) else f'{t[c]:.2f}' for c in cols) + f' | {best} |')
    print(f'\npasses agree within {worst * 100:.1f}%')

strict()
rows()
lanes()
