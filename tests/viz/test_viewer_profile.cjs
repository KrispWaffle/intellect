const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const viewer = process.argv[2] || path.join(__dirname, '../../src/viz/viewer.html');
const html = fs.readFileSync(viewer, 'utf8');
function section(from, to) {
  const start = html.indexOf(from), end = html.indexOf(to, start);
  assert(start >= 0 && end > start, `viewer contains ${from}`);
  return html.slice(start, end);
}
const code = section('let T = null;',
                     'const S = {') +
  section('function table(', 'const measure =') +
  section('const KIND_TITLES', 'const metrics = {') +
  '\n({ prepare, rankedProfile, renderHotspots, show: trace => { T = trace; } })';
class Node {
  constructor(tag, props = {}) { Object.assign(this, { tag, props, children: [], listeners: {} }); }
  append(...nodes) { this.children.push(...nodes.flat().filter(n => n != null && n !== false)); }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, f) { this.listeners[type] = f; }
  text() { return typeof this.props.text === 'string' || typeof this.props.text === 'number' ? String(this.props.text) :
    this.children.map(c => c instanceof Node ? c.text() : String(c)).join(''); }
  find(f) { return f(this) ? this : this.children.filter(c => c instanceof Node).map(c => c.find(f)).find(Boolean); }
}
const hotspots = new Node('div');
const opened = [];
const context = vm.createContext({
  shapeText: shape => '[' + (shape || []).join(',') + ']',
  h: (tag, props, ...children) => { const n = new Node(tag, props || {}); n.append(...children); return n; },
  $: selector => (assert.equal(selector, '#hotspots'), hotspots),
  fmtUs: us => `${us} us`,
  openKernel: k => opened.push(k.id),
});
const { prepare, rankedProfile, renderHotspots, show } = vm.runInContext(code, context);

const kernel = (id, compiled, sources) => ({ id, name: 'kernel', root_op: 'REDUCE', shape: [], steps: [],
  compiled_ids: compiled, compiled_sources: sources });
const row = (kind, id, total, calls = 1, extra = {}) =>
  ({ kind, id, last: id, kernel: 'kernel', backend: 'c', source: '', calls, failures: 0, total, min: total, max: total, ...extra });
const trace = prepare({
  kernels: [kernel(1, [1, 3], ['a.cpp:4', 'a.cpp:4']), kernel(2, [2], ['b.cpp:9']), kernel(3, [4], [''])],
  events: [],
  profile: [
    row('kernel', 1, 30), row('kernel', 3, 5), row('kernel', 2, 50),
    row('kernel', 4, 0, 0, { failures: 2 }),
    row('stage', 2, 7),
    row('program', 2, 100, 1, { last: 4, kernel: 'stages 2-4' }),
    row('kernel', 9, 1),
  ],
});
const [first, second, third] = trace.kernels;
assert.equal(first.where, 'a.cpp:4', 'repeated sources are listed once');
assert.equal(third.where, '', 'empty sources are omitted');
assert(first.search.includes('a.cpp:4'), 'the filter matches source locations');
assert.equal(first.profileTotal, 35, 'a kernel compiled twice sums both instances');
assert.equal(second.profileTotal, 57, 'stage rows count; program rows overlap them and do not');
assert.equal(second.profile.length, 3, 'program rows still list on their first stage');
assert.equal(third.profileTotal, null, 'failure-only rows have no time');
assert.equal(trace.profile.find(r => r.id === 9).k, null, 'rows without a kernel entry stay unlinked');

const scoped = prepare({ kernels: [
  { id: 1, name: 'kernel_stage_17_matmul_16x32', root_op: 'untraced', scope: 'optimizer compile/jit trace', shape: [16, 32] },
  { id: 2, name: 'kernel', root_op: 'MATMUL', scope: 'loss', shape: [16, 32] },
  { id: 3, parent: 9, name: 'kernel_stage_3_exp_2x3', root_op: 'EXP', scope: 'jit trace', shape: [2, 3] },
], events: [] }).kernels;
assert.equal(scoped[0].title, 'kernel_stage_17_matmul_16x32', 'an untraced program stage is titled by its name');
assert.equal(scoped[0].path, 'optimizer compile / jit trace', 'and its whole scope is its path');
assert.equal(scoped[1].title, 'loss', 'a traced kernel is titled by its scope');
assert.equal(scoped[1].path, '');
assert.equal(scoped[2].title, 'kernel_stage_3_exp_2x3', 'a recorded program stage is titled by its name');

const ranked = rankedProfile(trace.profile, 'kernel');
assert.deepEqual(ranked.map(x => x.row.id), [2, 1, 3, 9, 4], 'slowest first, failures last');
assert.equal(ranked[0].share, 50 / 86, 'share is of the same kind');
assert.equal(ranked.at(-1).share, 0);
assert.deepEqual(rankedProfile(trace.profile, 'program').map(x => x.share), [1]);
assert.equal(rankedProfile(prepare({ kernels: [], events: [] }).profile, 'kernel').length, 0, 'old traces have no profile');

const stage = (id, name, compiled) => ({ id, parent: 1, name, root_op: 'SUB', shape: [2], steps: [],
  compiled_ids: [compiled], compiled_sources: ['train.cpp:9'] });
show(prepare({
  kernels: [{ id: 1, name: 'kernel', root_op: 'program', shape: [], steps: [], compiled_ids: [], compiled_sources: [] },
            stage(2, 'kernel_stage_0_sub_2', 1), stage(3, 'kernel_stage_1_reduce_sum_scalar', 2)],
  events: [],
  profile: [
    row('stage', 1, 40, 3, { backend: 'cuda', kernel: 'kernel_stage_0_sub_2' }),
    row('stage', 2, 60, 3, { backend: 'cuda', kernel: 'kernel_stage_1_reduce_sum_scalar' }),
    row('program', 1, 300, 3, { last: 2, backend: 'cuda', kernel: 'stages 1-2' }),
  ],
}));
renderHotspots();
const sections = hotspots.children.filter(n => n.tag === 'section');
assert.deepEqual(sections.map(n => n.find(c => c.tag === 'h3').text()), ['Stages', 'Programs'],
  'GPU stage rows get their own Stages section');
const stageRows = sections[0].find(n => n.tag === 'tbody').children;
assert.deepEqual(stageRows.map(tr => tr.children[1].text()), ['2', '1'], 'GPU stages rank by their GPU time');
assert(stageRows.every(tr => tr.children[4].text() === 'cuda'), 'each row names its backend');
stageRows[0].find(n => n.tag === 'button').props.onclick({ stopPropagation() {} });
stageRows[1].listeners.click();
assert.deepEqual(opened, [3, 2], 'a GPU stage row opens the stage it was compiled from');
console.log('viewer profile checks passed');
