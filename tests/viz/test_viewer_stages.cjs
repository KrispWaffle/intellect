const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const tracePath = process.argv[2];
assert(tracePath, 'usage: node test_viewer_stages.cjs TRACE.json [viewer.html]');
const viewer = process.argv[3] || path.join(__dirname, '../../src/viz/viewer.html');
const html = fs.readFileSync(viewer, 'utf8');
function section(from, to) {
  const start = html.indexOf(from), end = html.indexOf(to, start);
  assert(start >= 0 && end > start, `viewer contains ${from}`);
  return html.slice(start, end);
}
const location = { hash: '' };
let redraws = 0;
const context = vm.createContext({ location, URLSearchParams, prof: {},
  shapeText: shape => '[' + (shape || []).join(',') + ']', renderSidebar() { redraws++; }, renderStep() {},
  updateSidebarSteps() {} });
const code = section('let T = null;',
                     'const S = {') +
  section('const S = {', 'function writeHash') +
  section('function selectKernel', 'function stepLabel(') +
  '\n({ prepare, S, readHash, visibleKernels, visibleRoots, visibleGroups, clickCard, selectKernel, selectStep, setTrace: t => { T = t; } })';
const { prepare, S, readHash, visibleKernels, visibleRoots, visibleGroups, clickCard, selectKernel, selectStep, setTrace } =
  vm.runInContext(code, context);
const copy = value => JSON.parse(JSON.stringify(value));
// Values the viewer builds come from the vm's realm; compare them as data.
const eq = (actual, expected, message) => assert.deepEqual(copy(actual), expected, message);

const source = [
  '__device__ float twice(float v) {',
  '  return v * 2.0f;',
  '}',
  'extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *output) {',
  '  float v4 = buf0[0];',
  '  scratch2[0] = expf(v4 * 2.0f);',
  '}',
  'extern "C" __global__ void kernel_stage_1(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *output) {',
  '  float v9 = buf1[0];',
  '  scratch3[0] = expf(v9 * 2.0f);',
  '}',
  'extern "C" __global__ void kernel_stage_2(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *output) {',
  '  output[0] = scratch2[0] + scratch3[0];',
  '}',
  '',
].join('\n');
const shape = [4, 8];
const node = (op, src = [], extra = {}) => ({ op, shape, src, ...extra });
const row = (index, buffer, value, reads, nodes, summary) => ({ index, buffer, value, compute: -1, schedule: 'scalar',
  reads, reason: 'baseline scalar schedule', summary, entry: `kernel_stage_${index}`, nodes });
const launch = (index, buffer, reads) => ({ entry: `kernel_stage_${index}`, grid: 1, block: 256, shared: 0, buffer, reads, schedule: 'scalar' });
const layers = {
  id: 7, name: 'kernel', scope: 'model/forward', backend: 'CUDA', root_op: 'ADD', shape, stages: 3, rewrites: 0, status: 'ok',
  compiled_ids: [], compiled_sources: [],
  nodes: [node('ARRAY', [], { id: 10 }), node('CONST', [], { arg: '2', id: 11 }), node('MUL', [0, 1], { id: 12 }),
    node('EXP', [2], { id: 13 }), node('ARRAY', [], { id: 14 }), node('MUL', [4, 1], { id: 15 }), node('EXP', [5], { id: 16 }),
    node('ADD', [3, 6], { id: 17 })],
  steps: [
    { kind: 'graph', name: 'lowered', root: 7, nodes: [0, 1, 2, 3, 4, 5, 6, 7] },
    { kind: 'schedule', name: 'schedule', root: 7, nodes: [0, 1, 2, 3, 4, 5, 6, 7],
      stages: [row(0, 2, 3, [0], [3, 2, 1], 'exp_4x8'), row(1, 3, 6, [1], [6, 5, 1], 'exp_4x8'), row(2, 4, 7, [2, 3], [7], 'add_4x8')],
      buffers: [{ index: 0, role: 'input', shape, bytes: 128, source: 0 }, { index: 1, role: 'input', shape, bytes: 128, source: 4 },
        { index: 2, role: 'scratch', shape, bytes: 128, source: 3 }, { index: 3, role: 'scratch', shape, bytes: 128, source: 6 },
        { index: 4, role: 'output', shape, bytes: 128, source: 7 }] },
    { kind: 'code', name: 'CUDA source', lang: 'cuda', source,
      bindings: [0, 1, 2, 3, 4].map(index => ({ index, role: index < 2 ? 'input' : index < 4 ? 'scratch' : 'output', shape, bytes: 128 })),
      launches: [launch(0, 2, [0]), launch(1, 3, [1]), launch(2, 4, [2, 3])] },
  ],
};
const groupsOf = root => root.groups.map(g => g.members.map(c => c.stage));

const trace = prepare({ kernels: [copy(layers)], events: [] });
const parent = trace.kernels[0];
eq(parent.children.map(c => c.id), ['7.0', '7.1', '7.2'], 'a generate() entry derives one child per stage');
eq(trace.roots.map(k => k.id), [7], 'derived children are not roots');
const s1 = trace.byId.get('7.1');
assert.equal(s1, parent.children[1], 'a derived child is found by its URL id <parent>.<stage>');
assert.equal(s1.parentEntry, parent);
assert.equal(s1.title, 'S1 exp_4x8', 'a derived child is titled by its stage and summary');
eq(s1.steps.map(st => st.kind), ['schedule', 'code']);
const [sched, excerpt] = s1.steps;
eq(s1.nodes.map(n => n.op + (n.arg ? ' ' + n.arg : '')), ['BUFFER buf1', 'CONST 2', 'MUL', 'EXP'],
  'its graph holds its members, with the input it reads as a BUFFER leaf');
assert.equal(sched.root, 3);
eq(s1.nodes[2].src, [0, 1], 'member sources point into its own graph');
eq(sched.stages.map(r => [r.index, r.value, r.nodes, r.reason]), [[1, 3, [3, 2, 1], 'baseline scalar schedule']],
  'its schedule step holds its own row');
eq(sched.buffers.map(b => [b.index, b.source]), [[1, 0], [3, 3]], 'and the buffers it reads and writes');
const s2 = trace.byId.get('7.2');
eq(s2.nodes.map(n => [n.op, n.arg || '', n.detail || '']), [['BUFFER', 'buf2', 'written by S0'], ['BUFFER', 'buf3', 'written by S1'], ['ADD', '', '']],
  'values other stages write are BUFFER leaves naming their stage');
assert.equal(excerpt.source, source.split('\n').slice(7, 11).join('\n') + '\n', 'the code step is the definition of its entry');
assert(excerpt.excerpt && excerpt.name === 'CUDA source excerpt', 'labeled as an excerpt');
eq(excerpt.launches.map(l => l.entry), ['kernel_stage_1'], 'with its own launch');
eq(excerpt.bindings.map(b => b.index), [1, 3], 'and the arguments it uses');
eq(groupsOf(parent), [[0, 1], [2]], 'stages with the same code on other buffers merge');
eq(parent.groups.map(g => g.label), ['exp_4x8', 'add_4x8'], 'groups are labeled by summary');
assert.equal(trace.recorded, 1, 'derived children are not counted as recorded kernels');

const search = (id, stage) => ({ id, kernel: 7, ...(stage == null ? {} : { stage }), done: true, batches: [] });
const searched = prepare({ kernels: [copy(layers)], events: [], searches: [search(1, 1), search(2, 2), search(3)] });
const searchesOf = k => k.steps.filter(st => st.kind === 'search').map(st => st.search.id);
eq(searched.kernels.map(k => [k.id, searchesOf(k)]), [[7, [3]], ['7.0', []], ['7.1', [1]], ['7.2', [2]]],
  'a stage search is a step of the stage it searched, and a whole-kernel search of the kernel');

const { searchBatches } = vm.runInContext(section('function searchBatches(', 'function planSource(') + '\n({ searchBatches })',
  vm.createContext({}));
const plan = (schedule, ms, extra = {}) => ({ schedules: [schedule], ms, ...extra });
const ended = searchBatches({ done: true, batches: [
  { round: 1, stage: 0, plans: [plan('scalar', 10, { kept: true }), plan('lanes', 5, { kept: true })] },
  { round: 2, stage: 0, interrupted: true,
    plans: [plan('scalar', null), plan('lanes', null), plan('unroll', null, { rejected: 'timed out' }), plan('split', null)] }] });
eq(ended.map(b => b.plans.map(p => p.result)), [['kept', 'selected'], ['not timed', 'not timed', 'rejected', 'not timed']],
  'a batch the budget ended selects nothing; its plans are rejected or not timed, and the batch before it selects');

function split(what, mutate) {
  const t = copy(layers);
  mutate(t, t.steps[1].stages[1]);
  eq(groupsOf(prepare({ kernels: [t], events: [] }).kernels[0]), [[0], [1], [2]], `${what} splits a group`);
}
function own(t, op, arg) {
  t.nodes.push(node(op, [], { arg }));
  return t.nodes.length - 1;
}
split('a reason', (t, r) => { r.reason = 'tiled for reuse'; });
split('a CONST value', (t, r) => { const c = own(t, 'CONST', '3'); t.nodes[5].src = [4, c]; r.nodes = [6, 5, c]; });
const streams = (a, b) => (t, r) => {
  const first = own(t, 'RAND', `stream=${a}`), second = own(t, 'RAND', `stream=${b}`);
  t.nodes[2].src = [0, first]; t.steps[1].stages[0].nodes = [3, 2, first];
  t.nodes[5].src = [4, second]; r.nodes = [6, 5, second];
};
split('a RAND stream', streams(1, 2));
const same = prepare({ kernels: [(t => { streams(1, 1)(t, t.steps[1].stages[1]); return t; })(copy(layers))], events: [] }).kernels[0];
eq(groupsOf(same), [[0, 1], [2]], 'the same RAND stream on other buffers still merges');
split('an output shape', t => { t.nodes[6].shape = [32]; });
split('a read shape', t => { t.nodes[4].shape = [8, 4]; });
const reads = (s0, s1) => (t, r) => {
  t.nodes[2].src = s0; t.steps[1].stages[0].nodes = [3, 2];
  t.nodes[5].src = s1; r.nodes = [6, 5];
};
split('x*x against x*y', reads([0, 4], [4, 4]));
const xy = prepare({ kernels: [(t => { reads([0, 4], [4, 0])(t, t.steps[1].stages[1]); return t; })(copy(layers))], events: [] }).kernels[0];
eq(groupsOf(xy), [[0, 1], [2]], 'x*y and y*x read two values each and merge');
const wiring = again => (t, r) => {
  const sub0 = t.nodes.push(node('SUB', [0, 4])) - 1, mul0 = t.nodes.push(node('MUL', [sub0, 0])) - 1;
  const sub1 = t.nodes.push(node('SUB', [0, 4])) - 1, mul1 = t.nodes.push(node('MUL', [sub1, again])) - 1;
  t.nodes[3].src = [mul0]; t.steps[1].stages[0].nodes = [3, mul0, sub0];
  t.nodes[6].src = [mul1]; r.nodes = [6, mul1, sub1];
};
split('(x-y)*x against (x-y)*y', wiring(4));
const rewired = prepare({ kernels: [(t => { wiring(0)(t, t.steps[1].stages[1]); return t; })(copy(layers))], events: [] }).kernels[0];
eq(groupsOf(rewired), [[0, 1], [2]], '(x-y)*x twice merges');
split('a launch grid', t => { t.steps[2].launches[1].grid = 2; });
split('a stage without members', (t, r) => { r.nodes = []; });

const old = copy(layers);
for (const r of old.steps[1].stages) { delete r.summary; delete r.entry; }
const before = prepare({ kernels: [old, { id: 8, name: 'kernel_stage_3', root_op: 'untraced', scope: 'jit trace', steps: [] }], events: [] });
assert.equal(before.kernels.length, 2, 'an old trace derives no children');
eq(before.roots.map(k => k.id), [7, 8], 'and its untraced entries stay top-level');

const stage = (id, k, summary, compiled, dims = shape) => ({ id, parent: 3, name: `kernel_stage_${k}_${summary}`,
  scope: 'step/jit trace', backend: 'C', root_op: 'EXP', shape: dims, stages: 1, status: 'ok', compiled_ids: [compiled],
  compiled_sources: ['train.cpp:9'], nodes: [node('ARRAY', [], { id: 1, shape: dims }), node('EXP', [0], { id: 2, shape: dims })],
  steps: [{ kind: 'schedule', name: 'schedule', root: 1, nodes: [0, 1],
    stages: [{ index: 0, buffer: 1, value: 1, compute: -1, schedule: 'scalar', reads: [0], reason: 'baseline scalar schedule',
      summary, entry: `kernel_stage_${k}_${summary}_stage_0`, nodes: [1] }],
    buffers: [{ index: 0, role: 'input', shape, bytes: 128, source: 0 }, { index: 1, role: 'output', shape, bytes: 128, source: 1 }] }] });
const profileRow = (kind, id, total, last = id) => ({ kind, id, last, kernel: 'k', backend: 'c', source: '', calls: 2, failures: 0, total, min: 1, max: 1 });
const program = prepare({
  kernels: [{ id: 3, name: 'kernel', scope: 'step/jit trace', backend: 'C', root_op: 'program', shape: [], stages: 3, status: 'ok',
    nodes: [], steps: [{ kind: 'graph', name: 'program graph', root: null, nodes: [] }] },
  stage(4, 0, 'exp_4x8', 20), stage(5, 1, 'exp_4x8', 21), stage(6, 2, 'exp_8x4', 22, [8, 4])],
  events: [{ cat: 'run', kernel: 5, lane: 'CPU', ts: 0, dur: 4 }],
  profile: [profileRow('stage', 20, 3), profileRow('stage', 21, 5), profileRow('stage', 22, 7), profileRow('program', 20, 16, 22),
    profileRow('step', 20, 17, 22)],
});
const [entry, p0, p1, p2] = program.kernels;
assert(entry.children.length === 3 && entry.children.every((c, i) => c === [p0, p1, p2][i]), 'a program lists its recorded stages in order');
eq(program.roots.map(k => k.id), [3], 'and only the program is a root');
assert.equal(program.byId.get('5'), p1, 'a recorded stage keeps its own URL id');
assert.equal(p1.title, 'kernel_stage_1_exp_4x8', 'a recorded stage is titled by its name');
eq(groupsOf(entry), [[0, 1], [2]], 'program stages with the same code merge');
eq(entry.groups.map(g => g.label), ['exp_4x8', 'exp_8x4'], 'program groups are labeled by summary');
const rowOf = kind => program.profile.find(r => r.kind === kind);
assert.equal(program.profile.find(r => r.id === 21 && r.kind === 'stage').k, p1, 'a stage row opens its stage');
assert.equal(rowOf('program').k, entry, 'a program row opens the program');
assert.equal(rowOf('step').k, entry, 'a step row opens the program');
eq(entry.groups.map(g => g.total), [8, 7], 'a group sums its stages\' profiled time');
assert.equal(entry.profileTotal, 15, 'the program sums its stages, not the rows spanning them');
assert.equal(p1.runCount, 1, 'a stage run lands on its stage');

setTrace(program);
S.kernel = entry.index; S.filter = '';
eq(visibleKernels().map(k => k.id), [3, 4, 6], 'each group appears once, by its first stage');
S.kernel = p1.index;
eq(visibleKernels().map(k => k.id), [3, 5, 6], 'the selected stage stands for its group');
S.filter = 'exp_8x4';
eq(visibleRoots().map(k => k.id), [3], 'a filter matching a stage keeps its program');
eq(visibleGroups(entry).map(g => g.label), ['exp_4x8', 'exp_8x4'], 'and shows the matching group and the selected one');
S.kernel = entry.index;
eq(visibleGroups(entry).map(g => g.label), ['exp_8x4'], 'only the matching group otherwise');
S.filter = 'no such kernel';
eq(visibleRoots().map(k => k.id), [], 'a filter matching nothing hides the program');
S.filter = '';
setTrace(trace);
location.hash = '#k=7.2&s=1';
readHash();
assert.equal(trace.kernels[S.kernel], s2, 'reloading restores a derived stage');
assert.equal(S.step, 1);
S.kernel = 0; S.step = 0;
location.hash = '#k=7.9&s=0';
readHash();
assert.equal(S.kernel, 0, 'an unknown id falls back to the first entry');

const at = () => [S.kernel, S.step, S.closed];
selectKernel(parent.index, 1);
redraws = 0;
clickCard(parent);
eq(at(), [parent.index, 1, true], 'a click on the selected card closes it where it is');
assert.equal(redraws, 1, 'and redraws the list');
clickCard(parent);
eq(at(), [parent.index, 1, false], 'a second click reopens it on the same step');
clickCard(parent);
selectStep(2);
eq(at(), [parent.index, 2, false], 'moving to a step reopens a closed card');
assert.equal(redraws, 4, 'and redraws the list to show its steps');
selectKernel(s1.index, 1);
clickCard(parent);
eq(at(), [parent.index, 0, false], 'with a stage selected, a click returns to the card\'s own steps');
selectKernel(s1.index, 1);
S.closed = true;
clickCard(parent);
eq(at(), [s1.index, 1, false], 'a closed card reopens on the stage it had selected');
setTrace(before);
S.kernel = 0; S.step = 1; S.closed = true;
clickCard(before.kernels[1]);
eq(at(), [1, 0, false], 'a click on another card selects and opens it');
setTrace(trace);
S.kernel = 0; S.step = 0;

const { graph, layoutGraph } = vm.runInContext(
  section('const graph = {', 'function basisPath(') +
  section('function basisPath(',
          'function renderLinear(') +
  '\n({ graph, layoutGraph })', context);
const chain = Array.from({ length: 10 }, (_, i) => ({ id: i, w: 120, h: 38, src: i ? [i - 1] : [] }));
const forest = layoutGraph([...chain, { id: 10, w: 120, h: 38, src: [] }, { id: 11, w: 120, h: 38, src: [10] }]);
const out = forest.nodes.find(n => n.id === 11);
assert(out.x + out.w < forest.width - 1, 'the output is not the rightmost node');
let opened = null;
graph.ctx = { svg: { getBoundingClientRect: () => ({ width: 600, height: 700 }) }, layout: forest, output: 11 };
graph.setTransform = t => { opened = t; };
graph.fit(true);
assert(opened.x + out.x * opened.k >= 0 && opened.x + (out.x + out.w) * opened.k <= 600 &&
       opened.y + out.y * opened.k >= 0 && opened.y + (out.y + out.h) * opened.k <= 700,
       'a readable fit opens with the output on screen');

const real = prepare(JSON.parse(fs.readFileSync(tracePath, 'utf8')));
const sourceOf = c => (c.steps.find(st => st.kind === 'code') || {}).source;
const merged = real.roots.flatMap(r => (r.groups || []).filter(g => g.members.length > 1));
const programs = real.roots.filter(r => r.root_op === 'program');
assert(programs.length >= 1, 'the trace has a program');
for (const p of programs) assert.equal(p.children.length, p.stages, `program #${p.id} lists every stage`);
const programGroups = merged.filter(g => g.members[0].parentEntry.root_op === 'program');
const derivedGroups = merged.filter(g => g.members[0].derived);
assert(programGroups.length >= 1 && derivedGroups.length >= 1, 'merged program and generate() stages exist');
for (const g of programGroups) {
  const texts = g.members.map(c => sourceOf(c).split(c.name).join('NAME'));
  assert(texts.every(t => t === texts[0]), `program stages ${g.members.map(c => c.name)} merge with identical source`);
}
function body(c) {
  const names = new Map();
  const rename = id => names.get(id) || names.set(id, '#' + names.size).get(id);
  return sourceOf(c).split('\n').slice(1).join('\n')
    .replace(/\b[A-Za-z_]\w*\b/g, id => /\d/.test(id) ? rename(id) : id);
}
for (const g of derivedGroups) {
  const texts = g.members.map(body);
  assert(texts[0] && texts.every(t => t === texts[0]), `stages ${g.members.map(c => c.id)} merge with the same code`);
}
console.log(`viewer stage checks passed (${programGroups.length} program and ${derivedGroups.length} generate() merges in the trace)`);
