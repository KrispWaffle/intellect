"""analyze.py DIR...: for each sitting directory, the summary's wall times;
from its samples, how often both runs had tests going, how many tests held a
GPU slot, and how often the GPU lock was held exclusively (in the whole mode,
by the measured runs themselves); and from its CTest logs, the test time
CTest reports in all, which leaves out GPU lock waits under the patch."""
import re
import sys
from collections import Counter
from pathlib import Path


def counts(row):
    return [int(word.split('=')[1]) for word in row if '=' in word]


for directory in map(Path, sys.argv[1:]):
    print(f'== {directory.name}')
    print((directory / 'summary').read_text().rstrip())
    rows = [counts(line.split()) for line in (directory / 'samples').read_text().splitlines()]
    both = sum(row[0] > 0 and row[2] > 0 for row in rows)
    slots = Counter(row[1] + row[3] for row in rows)
    print(f'samples {len(rows)}, 2 s apart; both runs had tests going in {both}; '
          f'tests holding a GPU slot: {dict(sorted(slots.items()))}', end='')
    if all(len(row) > 4 for row in rows):
        print(f'; the GPU lock was held exclusively in {sum(row[4] for row in rows)}', end='')
    print()
    for log in sorted(directory.glob('*.log')):
        seconds = sum(float(s) for s in re.findall(r'^ *\d+/\d+ Test +#\d+: .* ([\d.]+) sec$',
                                                     log.read_text(errors='replace'), re.M))
        print(f'{log.name}: CTest test time {seconds:.0f} s')
