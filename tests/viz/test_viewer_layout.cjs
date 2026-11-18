const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const vm = require('node:vm');

const args = process.argv.slice(2);
const flag = args.indexOf('--chromium');
const chromium = flag >= 0 ? args.splice(flag, 2)[1] : '';
const viewer = args[0] || path.join(__dirname, '../../src/viz/viewer.html');
const html = fs.readFileSync(viewer, 'utf8');
const start = html.indexOf('function basisPath(');
const end = html.indexOf('function renderLinear(', start);
assert(start >= 0 && end > start, 'viewer contains the layout section');
const context = vm.createContext({});
const layoutGraph = vm.runInContext(html.slice(start, end) + '\nlayoutGraph', context);

function sample(d) {
  const points = [];
  let x = 0, y = 0;
  for (const command of d.match(/[MLC][^MLC]*/g)) {
    const v = command.slice(1).trim().split(/[ ,]+/).map(Number);
    assert(v.every(Number.isFinite), `finite path: ${d}`);
    if (command[0] === 'M') { [x, y] = v; points.push([x, y]); continue; }
    const steps = command[0] === 'C' ? 16 : 1;
    for (let i = 1; i <= steps; i++) {
      const t = i / steps, u = 1 - t;
      points.push(command[0] === 'C'
        ? [u**3*x + 3*u*u*t*v[0] + 3*u*t*t*v[2] + t**3*v[4], u**3*y + 3*u*u*t*v[1] + 3*u*t*t*v[3] + t**3*v[5]]
        : [x + (v[0]-x)*t, y + (v[1]-y)*t]);
    }
    [x, y] = command[0] === 'C' ? v.slice(4) : v;
  }
  return points;
}

const onBorder = (n, [x, y]) =>
  x >= n.x - .6 && x <= n.x + n.w + .6 && y >= n.y - .6 && y <= n.y + n.h + .6 &&
  Math.min(Math.abs(x - n.x), Math.abs(x - n.x - n.w), Math.abs(y - n.y), Math.abs(y - n.y - n.h)) < .6;

function entersCard(a, b, n) {
  let lo = 0, hi = 1;
  for (const [axis, min, max] of [[0, n.x + .2, n.x + n.w - .2], [1, n.y + .2, n.y + n.h - .2]]) {
    const delta = b[axis] - a[axis];
    if (!delta) { if (a[axis] <= min || a[axis] >= max) return false; continue; }
    const t0 = (min - a[axis]) / delta, t1 = (max - a[axis]) / delta;
    lo = Math.max(lo, Math.min(t0, t1));
    hi = Math.min(hi, Math.max(t0, t1));
    if (lo >= hi) return false;
  }
  return true;
}

let edgesChecked = 0;
function check(items, name) {
  const layout = layoutGraph(items);
  const box = new Map(layout.nodes.map(n => [n.id, n]));
  const attachments = new Set();
  assert.equal(layout.nodes.length, items.length, `${name}: every node is placed`);
  for (const a of layout.nodes) for (const b of layout.nodes) {
    if (a.id >= b.id) continue;
    const overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
    assert(!overlap, `${name}: nodes ${a.id} and ${b.id} overlap`);
  }
  for (const e of layout.edges) {
    const points = sample(e.d);
    assert(onBorder(box.get(e.from), points[0]), `${name}: edge ${e.from}->${e.to} starts on its source`);
    assert(onBorder(box.get(e.to), points.at(-1)), `${name}: edge ${e.from}->${e.to} ends on its target`);
    assert(points.at(-1)[0] > points[0][0], `${name}: edge ${e.from}->${e.to} runs left to right`);
    for (const key of [`out:${e.from}:${points[0]}`, `in:${e.to}:${points.at(-1)}`]) {
      assert(!attachments.has(key), `${name}: distinct edges share an attachment point`);
      attachments.add(key);
    }
    for (const n of layout.nodes) {
      if (n.id === e.from || n.id === e.to || n.x > points.at(-1)[0] || n.x + n.w < points[0][0]) continue;
      let lo = 0, hi = points.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (points[mid][0] < n.x) lo = mid + 1; else hi = mid; }
      for (let i = Math.max(1, lo); i < points.length && points[i-1][0] <= n.x + n.w; i++) {
        assert(!entersCard(points[i-1], points[i], n), `${name}: edge ${e.from}->${e.to} crosses card ${n.id}`);
      }
    }
    let turns = 0, last = 0;
    for (let i = 1; i < points.length; i++) {
      const dy = points[i][1] - points[i-1][1];
      if (Math.abs(dy) < .05) continue;
      const sign = Math.sign(dy);
      if (last && sign !== last) turns++;
      last = sign;
    }
    assert(turns <= 2, `${name}: edge ${e.from}->${e.to} wiggles (${turns} turns)`);
    edgesChecked++;
  }
  return layout;
}

const chain = Array.from({ length: 24 }, (_, id) => ({ id, w: [72, 320, 110][id % 3], h: 38, src: id ? [id - 1] : [] }));
chain[23].src.push(0, 0, 0, 0);
const repeated = check(chain, 'chain').edges.filter(e => e.from === 0 && e.to === 23);
assert.equal(repeated.length, 1, 'repeated operands share one edge');
assert.equal(repeated[0].count, 4, 'the shared edge counts its uses');

let seed = 42;
const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2**32;
for (let test = 0; test < 12; test++) {
  check(Array.from({ length: 40 }, (_, id) => {
    const src = id ? [id % 3 ? id - 1 : Math.floor((id - 1) / 2)] : [];
    if (id > 2 && random() < .7) src.push(Math.floor(random() * (id - 1)));
    return { id, src, h: 38, w: [72, 150, 320][id % 3] };
  }), `dag ${test}`);
}

assert.equal(layoutGraph([]).nodes.length, 0);
assert.equal(check([{ id: 0, w: 72, h: 38, src: [] }], 'single').edges.length, 0);
check([
  { id: 'input', w: 72, h: 38, src: [] },
  { id: 'weight', w: 110, h: 46, src: [] },
  { id: 'sum', w: 160, h: 38, src: ['input', 'weight'] },
  { id: 'unused', w: 72, h: 38, src: [] },
], 'disconnected and string IDs');
const deep = Array.from({ length: 512 }, (_, id) => ({ id, w: 72, h: 38, src: id ? [id-1] : [] }));
deep.at(-1).src.push(0);
check(deep, 'long skip');
assert.throws(() => layoutGraph([
  { id: 0, w: 72, h: 38, src: [1] }, { id: 1, w: 72, h: 38, src: [0] },
]), /acyclic/, 'invalid cyclic traces report an error');
{
  const from = html.indexOf('const LISTING_PAGE'), to = html.indexOf('function showFirstHit(', from);
  assert(from >= 0 && to > from, 'viewer contains the listing pager');
  class Node {
    constructor(tag, props = {}) { Object.assign(this, { tag, props, children: [], parent: null }); }
    adopt(nodes) { const list = nodes.flatMap(n => n.tag === '#fragment' ? n.children.splice(0) : [n]); list.forEach(n => n.parent = this); return list; }
    append(...nodes) { this.children.push(...this.adopt(nodes.flat().filter(n => n != null))); }
    before(node) { const p = this.parent; p.children.splice(p.children.indexOf(this), 0, ...p.adopt([node])); }
    remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  }
  const h = (tag, props, ...children) => { const n = new Node(tag, props); n.append(...children); return n; };
  const pager = vm.runInContext(html.slice(from, to) + '\n({ appendRows, firstOf, LISTING_PAGE })',
    vm.createContext({ h, document: { createDocumentFragment: () => new Node('#fragment') } }));
  const { appendRows, firstOf, LISTING_PAGE: page } = pager;
  const listing = (count, through) => {
    const box = new Node('div');
    appendRows(box, count, (i, part) => part.append(h('div', { line: i })), through);
    return box;
  };
  const lines = box => box.children.filter(n => 'line' in n.props).map(n => n.props.line);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const bar = box => box.children.find(n => n.props.class === 'more-rows');
  const short = listing(10);
  assert.deepEqual(lines(short), range(10), 'a short listing renders every line');
  assert(!bar(short), 'a short listing has no pager');
  const long = listing(page * 2 + 5);
  assert.deepEqual(lines(long), range(page), 'a long listing renders its first page');
  assert.equal(long.children.at(-1), bar(long), 'the pager follows the rendered lines');
  bar(long).children[1].props.onclick();
  assert.deepEqual(lines(long), range(page * 2), 'Show more renders the next page in order');
  bar(long).children[2].props.onclick();
  assert.deepEqual(lines(long), range(page * 2 + 5), 'Show all renders the rest');
  assert(!bar(long), 'a complete listing drops its pager');
  assert.deepEqual(lines(listing(page * 3, page * 2 + 7)), range(page * 2 + 8), 'a listing renders through its first hit');
  assert.equal(firstOf(new Set([5, 9])), 5);
  assert.equal(firstOf(new Set()), -1);
}
console.log(`PASS: ${edgesChecked} smooth edges with separate attachment points; no overlapping nodes or edges crossing cards`);

if (!chromium) {
  console.log('SKIP: INTELLECT_CHROMIUM names no Chromium binary, so the metrics tab was not laid out in a browser');
  process.exit(77);
}

const RECORD_TICKS = `<script>
const drawnText = new Map();
const fillText = CanvasRenderingContext2D.prototype.fillText;
CanvasRenderingContext2D.prototype.fillText = function (text, ...rest) {
  if (!drawnText.has(this.canvas)) drawnText.set(this.canvas, []);
  drawnText.get(this.canvas).push(String(text));
  return fillText.call(this, text, ...rest);
};
</script>`;
const PROBE = `<script>
addEventListener('load', () => {
  const dropped = new DataTransfer();
  dropped.items.add(new File([document.querySelector('#trace').textContent], 'transformer-training-run-with-system-metrics-recorded-overnight.json'));
  dispatchEvent(new DragEvent('drop', { dataTransfer: dropped, cancelable: true }));
  setTimeout(measure, 500);
});
function measure() {
  document.querySelector('#tab-metrics').click();
  const box = e => { const r = e.getBoundingClientRect(); return { left: r.left, right: r.right, top: r.top, bottom: r.bottom }; };
  const out = {
    width: innerWidth, scrollWidth: document.documentElement.scrollWidth, source: document.querySelector('#source').textContent, charts: box(document.querySelector('#metric-charts')),
    cards: [...document.querySelectorAll('.metric-card')].map(c => ({ name: c.querySelector('.name').textContent, ...box(c), text: drawnText.get(c.querySelector('canvas')) || [] })),
    table: [...document.querySelectorAll('#metric-table tr')].filter(tr => tr.querySelector('td')).map(tr => tr.querySelector('td').textContent),
  };
  const pre = document.createElement('pre');
  pre.id = 'layout-probe';
  pre.textContent = JSON.stringify(out);
  document.body.append(pre);
}
</script>`;

const sampled = at => ({ kind: 'sample', stride: 1, steps: 60, points: Array.from({ length: 60 }, (_, i) => [i * 1e6, at(i)]) });
const metricsTrace = {
  kernels: [], events: [],
  metrics: {
    'host memory (MiB)': sampled(i => 180 + (i % 7)),
    'GPU 0 memory (MiB)': sampled(i => 760 + (i > 30 ? 4 : 0)),
    'GPU 0 utilization (%)': sampled(() => 0),
    loss: { kind: 'loss', stride: 1, steps: 300, points: Array.from({ length: 300 }, (_, i) => [i * 2e5, 3 / (1 + i / 40)]) },
  },
};
const tag = '<script id="trace" type="application/json">__INTELLECT_VIZ_TRACE__</script>';
assert.equal(html.split(tag).length, 2, 'the viewer has one trace slot');
const metricsPage = html.replace(tag, tag.replace('__INTELLECT_VIZ_TRACE__', JSON.stringify(metricsTrace)))
  .replace('<body>', '<body>' + RECORD_TICKS).replace('</body>', PROBE + '</body>');

function laidOut(width) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'viz-layout-'));
  try {
    const page = path.join(dir, 'viewer.html');
    fs.writeFileSync(page, metricsPage);
    const dom = execFileSync(chromium, ['--headless=new', '--no-sandbox', '--disable-gpu', '--hide-scrollbars',
      `--user-data-dir=${path.join(dir, 'profile')}`, '--virtual-time-budget=5000', `--window-size=${width},900`,
      '--dump-dom', pathToFileURL(page).href + '#tab=metrics'], { encoding: 'utf8', timeout: 90000, stdio: ['ignore', 'pipe', 'ignore'] });
    const found = dom.match(/<pre id="layout-probe">([^<]*)<\/pre>/);
    assert(found, `${width} px: the viewer rendered the metrics tab`);
    return JSON.parse(found[1].replace(/&quot;/g, '"').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&'));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const near = (a, b) => Math.abs(a - b) <= 1.5;
const names = ['loss', 'loss · steps per second', 'host memory (MiB)', 'GPU 0 memory (MiB)', 'GPU 0 utilization (%)'];
for (const width of [500, 1000, 1600, 2560]) {
  const got = laidOut(width), at = `${width} px`;
  assert.deepEqual(got.cards.map(c => c.name), names, `${at}: one card per training metric, then per system metric`);
  assert(got.source.endsWith('overnight.json'), `${at}: the trace was opened from a file with a long name: ${got.source}`);
  assert(got.scrollWidth <= got.width, `${at}: the page is ${got.scrollWidth} px wide and scrolls sideways`);
  for (const c of got.cards) assert(c.left >= 0 && c.right <= got.width + 0.5, `${at}: card ${c.name} runs past the window (${c.left}..${c.right})`);
  const rows = [];
  for (const c of got.cards) {
    const row = rows.find(r => near(r[0].top, c.top));
    if (row) row.push(c); else rows.push([c]);
  }
  for (const row of rows) {
    assert(near(row[0].left, got.charts.left) && near(row.at(-1).right, got.charts.right),
      `${at}: the row of ${row.map(c => c.name).join(', ')} spans ${row[0].left}..${row.at(-1).right}, not the tab's ${got.charts.left}..${got.charts.right}`);
    for (let i = 1; i < row.length; i++) assert(row[i].left >= row[i - 1].right, `${at}: cards ${row[i - 1].name} and ${row[i].name} overlap`);
    assert(row.every(c => names.indexOf(c.name) < 2) || row.every(c => names.indexOf(c.name) >= 2), `${at}: a row mixes training and system metrics`);
  }
  const idle = got.cards.find(c => c.name === 'GPU 0 utilization (%)');
  assert(idle.text.length && !idle.text.some(t => /^-\d/.test(t)), `${at}: a metric that is 0 throughout draws negative values on its axis: ${idle.text.join(' ')}`);
  assert.deepEqual(got.table, names, `${at}: the table lists the metrics in the order of their cards`);
}
console.log('PASS: the metrics tab fills each row with training or system cards, inside the window, at 500 to 2560 px');
