"""Usage: python3 analyze.py OUT

Reads OUT/warm.csv and the timed passes OUT/pass1.csv and OUT/pass2.csv
written by run_passes.sh. Exits 1 unless each holds one row per kernel of
KERNELS.md in each of the texts A, N and B, with a median on every timed row
and none on warm.csv's. Exits 1 if any output bits differ between texts,
passes or ../../2026-11-19-where-select's C rows, or if a text's source hash
is not the one that directory recorded for it: A main's (rtx5070/A1.csv), B
the first rule's (rtx5070/B1.csv), N the narrowed rule's (narrowed.csv). A
kernel whose N text differs from the recorded one was planned differently
since, so its A and B are listed rather than checked.

A text "moved" against A as in the original: the ratio of the slower pass's
medians differs from 1 by more than the larger of 3% and either text's
pass-to-pass spread."""
import csv
import os
import re
import sys
from collections import Counter, defaultdict

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
original = os.path.join(here, '..', '..', '2026-11-19-where-select')
expected = {}
for line in open(os.path.join(here, 'KERNELS.md')):
    m = re.match(r'\| `(\w+)` \|.*\| (arm|control)[^|]*\|$', line.strip())
    if m:
        expected[m[1]] = m[2]
TEXTS = ('A', 'N', 'B')
CSVS = ('warm', 'pass1', 'pass2')
RECORDED = {'A': 'rtx5070/A1.csv', 'B': 'rtx5070/B1.csv', 'N': 'narrowed.csv'}

recorded_source, recorded_bits = {}, defaultdict(set)
for text, name in RECORDED.items():
    for r in csv.DictReader(open(os.path.join(original, name))):
        if r['backend'] == 'C':
            recorded_source[(r['kernel'], text)] = r['source_hash']
            recorded_bits[r['kernel']].add(r['output_hash'])

wrong = []
source, bits, rewrites = defaultdict(set), defaultdict(set), {}
ms = defaultdict(list)
for name in CSVS:
    path = os.path.join(out, name + '.csv')
    if not os.path.exists(path):
        wrong.append(f'{path} is missing')
        continue
    timed = name != 'warm'
    rows = list(csv.DictReader(open(path)))
    count = Counter((r['kernel'], r['text']) for r in rows)
    wrong += [f'{name} has {count[(k, t)]} rows of {k} in text {t}'
              for k in expected for t in TEXTS if count[(k, t)] != 1]
    wrong += [f'{name} has a row of {k} in text {t}, not in KERNELS.md in A, N or B'
              for k, t in count if k not in expected or t not in TEXTS]
    wrong += [f'{name}: {r["kernel"]} in text {r["text"]} ' + ('has a median' if r['median_ms'] else 'lacks a median')
              for r in rows if bool(r['median_ms']) != timed]
    for r in rows:
        key = (r['kernel'], r['text'])
        source[key].add(r['source_hash'])
        bits[r['kernel']].add(r['output_hash'])
        rewrites[key] = int(r['rewrites'])
        if r['median_ms']:
            ms[key].append(float(r['median_ms']))
if wrong:
    sys.exit('Inventory: ' + '; '.join(wrong))

failures, replanned = [], []
for kernel in expected:
    if len(bits[kernel] | recorded_bits[kernel]) != 1:
        failures.append(f'{kernel}: output bits differ: {sorted(bits[kernel])}, recorded {sorted(recorded_bits[kernel])}')
    if source[(kernel, 'N')] != {recorded_source.get((kernel, 'N'))}:
        replanned.append(kernel)
        continue
    for text in TEXTS:
        hashes = source[(kernel, text)]
        if hashes != {recorded_source.get((kernel, text))}:
            failures.append(f'{kernel} text {text}: source hash {sorted(hashes)}, '
                            f'recorded {recorded_source.get((kernel, text))}')


def compare(kernel, text):
    a, b = ms[(kernel, 'A')], ms[(kernel, text)]
    ratio = max(b) / max(a)
    noise = max(0.03, max(a) / min(a) - 1, max(b) / min(b) - 1)
    return ratio, noise, abs(ratio - 1) > noise


print('| Kernel | Expected | Arms moved, A / B | N = A | B = N | A ms | N ms | B ms | N/A | B/A | Noise | Moved |')
print('|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|')
movers = []
for kernel in expected:
    same_na = source[(kernel, 'N')] == source[(kernel, 'A')]
    same_bn = source[(kernel, 'B')] == source[(kernel, 'N')]
    cells = []
    moved = []
    noises = []
    for text in ('N', 'B'):
        ratio, noise, m = compare(kernel, text)
        cells.append(f'{ratio:.3f}')
        noises.append(noise)
        if m:
            moved.append(text)
            movers.append(f'{kernel}: {text}/A {ratio:.3f} ({"slower" if ratio > 1 else "faster"}), '
                          f'noise {noise * 100:.1f}%' + (' (same text as A)' if source[(kernel, text)] == source[(kernel, 'A')] else ''))
    times = [' / '.join(f'{x:.4f}' for x in ms[(kernel, t)]) for t in TEXTS]
    print(f'| {kernel} | {expected[kernel]} | {rewrites[(kernel, "A")]} / {rewrites[(kernel, "B")]} '
          f'| {"yes" if same_na else "no"} | {"yes" if same_bn else "no"} | {" | ".join(times)} '
          f'| {" | ".join(cells)} | {max(noises) * 100:.1f}% | {", ".join(moved) or "no"} |')
print()
print('N differs from A on:', ', '.join(k for k in expected if source[(k, 'N')] != source[(k, 'A')]) or 'none')
print('Planned differently since 2026-11-19, so A and B are not checked against a recorded text:',
      ', '.join(replanned) or 'none')
print('B differs from N on:', ', '.join(k for k in expected if source[(k, 'B')] != source[(k, 'N')]) or 'none')
print()
print('Moved against A by more than max(3%, the larger pass-to-pass spread):')
for m in movers:
    print('  ' + m)
if not movers:
    print('  none')
print()
print('Failures (bits that differ, source hashes that are not the recorded ones):', '; '.join(failures) or 'none')
sys.exit(1 if failures else 0)
