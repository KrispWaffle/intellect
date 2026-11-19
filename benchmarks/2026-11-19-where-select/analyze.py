"""Usage: python3 analyze.py OUT

Reads OUT/warm-{A,B}.csv and the timed passes OUT/A1.csv, OUT/A2.csv,
OUT/B1.csv and OUT/B2.csv written by run_passes.sh. Exits 1 unless those are
exactly the CSVs and each holds one row per kernel of KERNELS.md on C, LLVM,
CUDA and Nerve, with a median on every timed C, LLVM and CUDA row and none on
Nerve's. Exits 1 if any output bits differ, or a side printed two source
hashes for one kernel."""
import csv
import glob
import os
import re
import sys
from collections import Counter, defaultdict

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
expected = {}
for line in open(os.path.join(here, 'KERNELS.md')):
    m = re.match(r'\| `(\w+)` \|.*\| (arm|control)[^|]*\|$', line.strip())
    if m:
        expected[m[1]] = m[2]
CSVS = ('A1', 'A2', 'B1', 'B2', 'warm-A', 'warm-B')
BACKENDS = ('C', 'LLVM', 'CUDA', 'Nerve')

source: dict[tuple[str, str, str], set[str]] = defaultdict(set)
bits: dict[tuple[str, str], set[str]] = defaultdict(set)
side_bits: dict[tuple[str, str, str], str] = {}
ms: dict[tuple[str, str, str], list[float]] = defaultdict(list)
order = []
passes = {'A': [], 'B': []}
paths = sorted(glob.glob(os.path.join(out, '*.csv')))
found = sorted(os.path.basename(p)[:-4] for p in paths)
wrong = [] if found == sorted(CSVS) else [f'{out} holds {", ".join(found) or "no CSV"}, not {", ".join(CSVS)}']
for path in paths:
    name = os.path.basename(path)[:-4]
    side = name[-1] if name.startswith('warm-') else name[0]
    timed = not name.startswith('warm-')
    if timed:
        passes[side].append(name)
    rows = list(csv.DictReader(open(path)))
    count = Counter((r['kernel'], r['backend']) for r in rows)
    for kernel in expected:
        for backend in BACKENDS:
            if count[(kernel, backend)] != 1:
                wrong.append(f'{name} has {count[(kernel, backend)]} rows of {kernel} on {backend}')
    wrong += [f'{name} has a row of {k} on {b}, not in KERNELS.md on {", ".join(BACKENDS)}'
              for k, b in count if k not in expected or b not in BACKENDS]
    wrong += [f'{name}: {r["kernel"]} on {r["backend"]} ' + ('has a median' if r['median_ms'] else 'lacks a median')
              for r in rows if bool(r['median_ms']) != (timed and r['backend'] != 'Nerve')]
    for r in rows:
        key = (r['kernel'], r['backend'])
        if key not in order:
            order.append(key)
        source[key + (side,)].add(r['source_hash'])
        bits[key].add(r['output_hash'])
        side_bits[key + (side,)] = r['output_hash']
        if r['median_ms']:
            ms[key + (side,)].append(float(r['median_ms']))
if wrong:
    sys.exit('Inventory: ' + '; '.join(wrong))

failures = []
for key in order:
    for side in 'AB':
        if len(source[key + (side,)]) != 1:
            failures.append(f'{key[0]} on {key[1]}: side {side} printed {len(source[key + (side,)])} source hashes')
    if len(bits[key]) != 1:
        failures.append(f'{key[0]} on {key[1]}: output bits differ: {sorted(bits[key])}')

print(f'Passes: A {", ".join(passes["A"])}; B {", ".join(passes["B"])}; '
      f'{len({k for k, _ in order})} kernels, backends {", ".join(sorted({b for _, b in order}))}')
print()
print('| Kernel | Expected | Backend | Text changed | Bits equal | A ms | B ms | B/A | A spread | B spread | Moved |')
print('|---|---|---|---|---|---:|---:|---:|---:|---:|---|')
movers, changed = [], defaultdict(list)
for kernel, backend in order:
    key = (kernel, backend)
    text = source[key + ('A',)] != source[key + ('B',)]
    if text:
        changed[backend].append(kernel)
    row = f'| {kernel} | {expected.get(kernel, "?")} | {backend} | {"yes" if text else "no"} | {"yes" if len(bits[key]) == 1 else "NO"} |'
    a, b = ms[key + ('A',)], ms[key + ('B',)]
    if not a or not b:
        print(row + ' | | | | | | |')
        continue
    ratio = max(b) / max(a)
    spread_a, spread_b = max(a) / min(a) - 1, max(b) / min(b) - 1
    noise = max(0.03, spread_a, spread_b)
    moved = abs(ratio - 1) > noise
    if moved:
        movers.append(f'{kernel} on {backend}: B/A {ratio:.3f} ({"slower" if ratio > 1 else "faster"}), '
                      f'A {" ".join(f"{x:.4f}" for x in a)} ms, B {" ".join(f"{x:.4f}" for x in b)} ms, '
                      f'noise {noise * 100:.1f}%')
    print(row + f' {" / ".join(f"{x:.4f}" for x in a)} | {" / ".join(f"{x:.4f}" for x in b)} | {ratio:.3f} '
          f'| {spread_a * 100:.1f}% | {spread_b * 100:.1f}% | {"yes" if moved else "no"} |')

print()
llvm = [k for k, b in order if b == 'LLVM']
print(f'LLVM text identical on {len(llvm) - len(changed["LLVM"])} of {len(llvm)} kernels'
      + (f'; changed: {", ".join(changed["LLVM"])}' if changed['LLVM'] else ''))
for backend in sorted({b for _, b in order}):
    print(f'{backend} text changed on {len(changed[backend])}: {", ".join(changed[backend]) or "none"}')
arms = sorted(k for k, e in expected.items() if e == 'arm')
c_changed = set(changed['C']) | set(changed['CUDA'])
print('Expected arm but C and CUDA text unchanged:', ', '.join(k for k in arms if k not in c_changed) or 'none')
print('Expected control but C or CUDA text changed:',
      ', '.join(k for k in sorted(c_changed) if expected.get(k) == 'control') or 'none')
nerve = [k for k, b in order if b == 'Nerve']
for side in 'AB':
    differ = [k for k in nerve if side_bits.get((k, 'Nerve', side)) != side_bits.get((k, 'CUDA', side))]
    if nerve:
        print(f'Nerve bits equal CUDA bits on side {side}: {len(nerve) - len(differ)} of {len(nerve)}'
              + (f'; differ: {", ".join(differ)}' if differ else ''))
print()
print('Moved by more than max(3%, the larger pass-to-pass spread):')
for m in movers:
    print('  ' + m)
if not movers:
    print('  none')
print()
print('Failures (source hashes that disagree within a side, output bits that differ):', '; '.join(failures) or 'none')
sys.exit(1 if failures else 0)
