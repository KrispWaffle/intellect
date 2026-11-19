"""Usage: python3 analyze.py GPU_DIR... (each holding pass1.csv and pass2.csv),
e.g. python3 analyze.py rtx3060ti rtx5070. Exits 1 unless each pass holds one
row per kernel for every shape of README.md's list and no other."""
import csv
import glob
import os
import sys
from collections import Counter, defaultdict

KERNELS = ('scalar', 'cuda_scatter', 'cuda_walk')
PASSES = ('pass1.csv', 'pass2.csv')


def shape_list():
    """README.md's Shapes section, as (S, R, D, axis, ids) with S = 1 on axis 0."""
    shapes = set()
    for d in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
        rows = [2 ** k for k in range(13, 24) if 2 ** k * d <= 2 ** 23] + [32000, 50257, 128256, 151936]
        shapes |= {(1, r, d, 0, ids) for r in rows for ids in (4, 8, 16, 64, 256, 1024, 2048, 4096)}
    for s in (2, 8, 32, 128):
        for d in (1, 2, 4, 8, 16):
            rows = [4 ** k for k in range(5, 12) if s * 4 ** k * d <= 2 ** 23]
            shapes |= {(s, r, d, 1, ids) for r in rows for ids in (16, 256, 1024)}
    shapes |= {(b, v, 1, 1, ids) for b in (8, 64) for v in (32000, 50257) for ids in (16, 256, 1024)}
    if len(shapes) != 1270:
        sys.exit(f'the shape list has {len(shapes)} shapes, README.md says 1,270')
    return shapes


SHAPES = shape_list()


def main_kernel(width, ids):
    return 'cuda_scatter' if width >= 8 or (width >= 2 and width * ids >= 256) else 'scalar'


def label(shape):
    s, r, d, axis, ids = shape
    table = f'{r}x{d}' if axis == 0 else f'{s}x{r}x{d}'
    return f'{table} axis {axis}, {ids}'


def load(directory):
    paths = sorted(glob.glob(os.path.join(directory, 'pass*.csv')))
    if [os.path.basename(p) for p in paths] != list(PASSES):
        sys.exit(f'{directory}: holds {", ".join(os.path.basename(p) for p in paths) or "no pass*.csv"}, '
                 f'not {", ".join(PASSES)}')
    times = defaultdict(lambda: defaultdict(list))
    selected = {}
    for path in paths:
        rows = Counter()
        for r in csv.DictReader(open(path)):
            shape = tuple(int(r[k]) for k in ('S', 'R', 'D', 'axis', 'ids'))
            rows[shape, r['kernel']] += 1
            times[shape][r['kernel']].append(float(r['ms']))
            selected[shape] = r['selected']
        wrong = [f'{label(s)} {k}: {rows[s, k]} rows' for s in sorted(SHAPES) for k in KERNELS if rows[s, k] != 1]
        wrong += [f'{label(s)} {k}: not in the list' for s, k in rows if s not in SHAPES or k not in KERNELS]
        if wrong:
            sys.exit(f'{path}: {len(wrong)} rows wrong: ' + '; '.join(wrong[:10]))
    for shape, t in times.items():
        pick, main = selected[shape], main_kernel(shape[2], shape[4])
        if pick != main and not (pick == 'cuda_walk' and shape[3] == 0):
            sys.exit(f'{directory}: Default picks {pick} for {label(shape)}, main picks {main}')
    return len(paths), times, selected


def order(shape):
    s, r, d, axis, ids = shape
    return axis, s, d, ids, r


gpus = {}
for directory in sys.argv[1:]:
    passes, times, selected = load(directory)
    name = os.path.basename(os.path.normpath(directory))
    ratios = {}
    spreads = []
    print(f'## {name}')
    print()
    print('| Shape, ids | Default | scalar us | cuda_scatter us | cuda_walk us | spread | winner | walk / today |')
    print('|---|---|---:|---:|---:|---:|---|---:|')
    for shape in sorted(times, key=order):
        t = times[shape]
        ms = {k: max(v) for k, v in t.items()}
        spread = max(max(v) / min(v) for v in t.values()) - 1
        spreads.append(spread)
        winner = min(KERNELS, key=lambda k: ms[k])
        ratio = ms['cuda_walk'] / ms[main_kernel(shape[2], shape[4])]
        ratios[shape] = ratio
        print(f'| {label(shape)} | {selected[shape]} | '
              + ' | '.join(f'{ms[k] * 1000:.1f}' for k in KERNELS)
              + f' | {spread * 100:.1f}% | {winner} | {ratio:.2f} |')
    print()
    within = sum(s <= 0.05 for s in spreads)
    print(f'{len(times)} shapes, {passes} passes; largest pass-to-pass spread {max(spreads) * 100:.1f}%, '
          f'{within} of {len(spreads)} shapes within 5%')
    taken = [ratios[s] for s in times if selected[s] == 'cuda_walk']
    slower = [f'{label(s)}: {ratios[s]:.2f}' for s in sorted(times, key=order)
              if selected[s] == 'cuda_walk' and ratios[s] > 1]
    print(f'Default takes the walk on {len(taken)} shapes; slower there than today\'s kernel: '
          + ('; '.join(slower) or 'none'))
    under = [s for s in sorted(times, key=order) if ratios[s] < 0.9]
    print(f'Walk under 0.9 of today\'s kernel on {len(under)} shapes:')
    for s in under:
        print(f'  {label(s)}: {ratios[s]:.2f}{" (rule)" if selected[s] == "cuda_walk" else ""}')
    print()
    gpus[name] = (ratios, selected)

names = list(gpus)
common = set.intersection(*(set(r) for r, _ in gpus.values()))
wins = [s for s in sorted(common, key=order) if all(gpus[n][0][s] < 0.9 for n in names)]
print(f'## Walk under 0.9 of today\'s kernel on every GPU ({", ".join(names)}): {len(wins)} shapes')
print()
print('| Shape, ids | Default | ' + ' | '.join(f'{n} walk / today' for n in names) + ' |')
print('|---|---|' + '---:|' * len(names))
for s in wins:
    pick = gpus[names[0]][1][s]
    print(f'| {label(s)} | {pick} | ' + ' | '.join(f'{gpus[n][0][s]:.2f}' for n in names) + ' |')
