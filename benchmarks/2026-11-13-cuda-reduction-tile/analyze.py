#!/usr/bin/env python3
"""analyze.py: tables from the two passes of reduction_tile.cpp.

Times are the mean of the two passes' medians, in microseconds. A ratio is the
recipe's time over the handwritten tile's; the recipe is r64x32, what
reduction_tile(stage) returns. "Today's fastest" is the fastest of the
variants that exist without the recipe: scalar256, local32, tile32 and tree.
"""
import csv, math, statistics
from pathlib import Path

here = Path(__file__).parent
RECIPE, TILE = 'r64x32', 'tile32'
TODAY = ('scalar256', 'local32', 'tile32', 'tree')
VARIANTS = ('r32x32', 'r64x32', 'r128x32', 'r256x32', 'r64x16', 'r64x64')


def load():
    one, two = (list(csv.DictReader(open(here / f'tile-pass{p}.csv'))) for p in (1, 2))
    assert len(one) == len(two), 'the passes have different rows'
    cols = [c[:-3] for c in one[0] if c.endswith('_ms')]
    rows, worst = [], (0, '')
    for a, b in zip(one, two):
        key = (a['group'], a['op'], a['shape'], a['axes'])
        assert key == (b['group'], b['op'], b['shape'], b['axes'])
        t = {}
        for c in cols:
            x, y = float(a[c + '_ms']), float(b[c + '_ms'])
            assert math.isnan(x) == math.isnan(y), f'{key} {c}: legal in one pass only'
            t[c] = (x + y) / 2 * 1000
            if not math.isnan(x):
                worst = max(worst, (abs(x - y) / min(x, y), f"{c} {a['op']} {a['shape']}"))
        rows.append({'group': a['group'], 'op': a['op'], 'shape': a['shape'], 'axes': a['axes'],
                     'outputs': int(a['outputs']), 'terms': int(a['terms']), 't': t,
                     'plan': a['default_plan'],
                     'bound': max(float(a['tree_max_of_bound']), float(b['tree_max_of_bound']))})
    return rows, worst


def fastest_today(row):
    return min((c for c in TODAY if not math.isnan(row['t'][c])), key=lambda c: row['t'][c])


def summary(label, rows, variant=RECIPE):
    ratios = [r['t'][variant] / r['t'][TILE] for r in rows]
    if not ratios:
        return f'| {label} | 0 | | | |'
    slower = sum(x > 1.03 for x in ratios)
    return (f'| {label} | {len(ratios)} | {statistics.median(ratios):.2f} | '
            f'{min(ratios):.2f} to {max(ratios):.2f} | {slower} |')


def main():
    rows, worst = load()
    cell = lambda x: 'n/a' if math.isnan(x) else f'{x:.2f}'
    print('| Group | Reduction | Outputs | Terms | scalar256 | local32 | tile32 | recipe | tree | '
          "recipe / tile32 | Today's fastest |")
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for r in rows:
        t = r['t']
        name = f"{r['op']} [{r['shape'].replace('x', ',')}] axes {r['axes'].replace('x', ',')}"
        print(f"| {r['group']} | {name} | {r['outputs']} | {r['terms']} | "
              + ' | '.join(cell(t[c]) for c in ('scalar256', 'local32', TILE, RECIPE, 'tree'))
              + f" | {t[RECIPE] / t[TILE]:.2f} | {fastest_today(r)} |")
    print(f'\npasses agree within {worst[0] * 100:.1f}% (largest gap over all cells: {worst[1]})')

    led = [r for r in rows if fastest_today(r) == TILE]
    print('\n| Shapes | Count | Median | Range | More than 3% slower |')
    print('|---|---:|---:|---|---:|')
    print(summary('all', rows))
    print(summary("where the handwritten tile is today's fastest", led))
    for group in dict.fromkeys(r['group'] for r in rows):
        print(summary(group, [r for r in rows if r['group'] == group]))
    for op in dict.fromkeys(r['op'] for r in rows):
        print(summary(op, [r for r in rows if r['op'] == op]))
    print(summary('output count 64 does not divide', [r for r in rows if r['outputs'] % 64]))

    print("\nrecipe more than 3% slower than the handwritten tile:")
    for r in sorted(rows, key=lambda r: -r['t'][RECIPE] / r['t'][TILE]):
        ratio = r['t'][RECIPE] / r['t'][TILE]
        if ratio <= 1.03:
            break
        best = fastest_today(r)
        print(f"  {r['op']} {r['shape']} axes {r['axes']}: recipe {r['t'][RECIPE]:.2f}, tile32 "
              f"{r['t'][TILE]:.2f}, ratio {ratio:.2f}; today's fastest {best} {r['t'][best]:.2f}")

    print("\nwhere the handwritten tile is today's fastest:")
    for r in led:
        t = r['t']
        others = min(t[c] for c in TODAY if c != TILE and not math.isnan(t[c]))
        print(f"  {r['op']} {r['shape']} axes {r['axes']}: tile32 {t[TILE]:.2f}, recipe {t[RECIPE]:.2f} "
              f"({t[RECIPE] / t[TILE]:.2f}), next {others:.2f}")

    print('\n| Block and chunk against tile32 | Count | Median | Range | More than 3% slower |')
    print('|---|---:|---:|---|---:|')
    for v in VARIANTS:
        print(summary(v, rows, v))
        print(summary(v + ", where the handwritten tile is today's fastest", led, v))

    wins = sum(min(TODAY + (RECIPE,), key=lambda c: r['t'][c] if not math.isnan(r['t'][c]) else math.inf)
               == RECIPE for r in rows)
    print(f"\nthe recipe is the fastest of scalar256, local32, tile32, tree and itself on {wins} of {len(rows)}")
    by_default = [r for r in rows if not math.isnan(r['t']['tree'])]
    ahead = [r for r in by_default if r['t'][RECIPE] < 0.97 * r['t']['tree']]
    print(f"Default plans a tree on {len(by_default)}; the recipe is more than 3% faster than it on {len(ahead)}:")
    for r in ahead:
        print(f"  {r['op']} {r['shape']} axes {r['axes']}: recipe {r['t'][RECIPE]:.2f}, tree {r['t']['tree']:.2f} "
              f"({r['t'][RECIPE] / r['t']['tree']:.2f})")
    print(f"\nlargest tree difference from the strict sum, as a share of its rounding bound: "
          f"{max(r['bound'] for r in rows):.3f}")


if __name__ == '__main__':
    main()
