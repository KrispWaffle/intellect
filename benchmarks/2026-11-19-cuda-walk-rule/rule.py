import csv
import os
import subprocess
import sys

PASSES = ('pass1.csv', 'pass2.csv')
MIN_THREADS = 1733
WIN_RATIO = 0.9
IDS = {'one slice': (4, 8, 16, 64, 256, 1024, 2048, 4096), 'slices': (16, 256, 1024)}
WIDTHS = {'one slice': (1, 2, 3, 4, 5, 6, 7, 8, 12, 16), 'slices': (1, 2, 4, 8, 16)}


def kind_of(slices):
    return 'one slice' if slices == 1 else 'slices'


def main_kernel(width, ids):
    return 'cuda_scatter' if width >= 8 or (width >= 2 and width * ids >= 256) else 'scalar'


def threads(rows, width):
    groups = max(1, min(4096 // width, rows))
    while rows % groups:
        groups -= 1
    return groups * width


analyze = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analyze.py')
if subprocess.run([sys.executable, analyze, *sys.argv[1:]], stdout=subprocess.DEVNULL).returncode:
    sys.exit('analyze.py rejected the passes')

ratios = {}
for gpu in sys.argv[1:]:
    for name in PASSES:
        times = {}
        for r in csv.DictReader(open(os.path.join(gpu, name))):
            times[(int(r['S']), int(r['R']), int(r['D']), int(r['ids']), r['kernel'])] = float(r['ms'])
        for (s, rows, width, ids, kernel), ms in times.items():
            if kernel == 'cuda_walk':
                ratios.setdefault((s, rows, width, ids), []).append(ms / times[(s, rows, width, ids, main_kernel(width, ids))])
passes = len(sys.argv[1:]) * len(PASSES)
assert all(len(r) == passes for r in ratios.values())

taken = 0
for kind in ('one slice', 'slices'):
    print(f'{kind}: ids {", ".join(map(str, IDS[kind]))}')
    for width in WIDTHS[kind]:
        mins = []
        for ids in IDS[kind]:
            wins = {}
            for (s, rows, d, n), r in ratios.items():
                if kind_of(s) == kind and d == width and n == ids and threads(rows, d) >= MIN_THREADS:
                    wins[rows] = wins.get(rows, True) and max(r) < WIN_RATIO
            smallest = None
            for rows in sorted(wins, reverse=True):
                if not wins[rows]:
                    break
                smallest = rows
            mins.append(smallest)
            taken += sum(1 for (s, rows, d, n) in ratios if kind_of(s) == kind and d == width and n == ids
                         and smallest is not None and rows >= smallest and threads(rows, d) >= MIN_THREADS)
        print(f'  width {width:2d}: ' + ', '.join('never' if m is None else str(m) for m in mins))
print(f'{taken} of {len(ratios)} timed shapes take the walk; '
      f'{sum(1 for r in ratios.values() if max(r) < WIN_RATIO)} won')
