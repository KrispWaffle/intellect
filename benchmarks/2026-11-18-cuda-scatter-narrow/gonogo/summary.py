import csv, sys
from collections import defaultdict

passes = [list(csv.DictReader(open(p))) for p in sys.argv[1:]]
times = defaultdict(dict)
for rows in passes:
    for r in rows:
        key = (int(r['rows']), int(r['width']), int(r['ids']), r['selected'])
        times[key].setdefault(r['variant'], []).append(float(r['ms']))
worst = 1.0
for t in times.values():
    for v in t.values():
        if len(v) > 1:
            worst = max(worst, max(v) / min(v))
print(f'{len(times)} shapes, {len(passes)} passes; largest pass-to-pass ratio {worst:.3f}')
print('| rows x width, ids | selected | scalar us | ballot us | best stride | best stride0 | best walk | fill+walk | best stride / today |')
print('|---|---|---:|---:|---|---|---|---:|---:|')
for (rows, width, ids, selected), t in sorted(times.items(), key=lambda k: (k[0][1], k[0][2], k[0][0])):
    m = {v: max(x) for v, x in t.items()}
    today = m['scalar'] if selected == 'scalar' else m['ballot']
    def best(prefix):
        c = {v: x for v, x in m.items() if v.startswith(prefix)}
        if not c:
            return '-', float('inf')
        v = min(c, key=c.get)
        return f'{c[v] * 1000:.1f} ({v.split()[1]})', c[v]
    s, sv = best('stride ')
    s0, s0v = best('stride0 ')
    w, _ = best('walk ')
    print(f'| {rows}x{width}, {ids} | {selected} | {m["scalar"] * 1000:.1f} | {m["ballot"] * 1000:.1f} | {s} | {s0} | {w} '
          f'| {m["fill+walk"] * 1000:.1f} | {min(sv, s0v) / today:.2f} |')
