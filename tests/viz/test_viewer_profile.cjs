// Checks how the viewer maps `intellect profile` rows to kernels and ranks
// them for the profiler's Hotspots view, without a browser.
// Usage: node test_viewer_profile.cjs [viewer.html]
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
const code = section('// ---------------------------------------------------------------- trace',
                     '// ---------------------------------------------------------------- state') +
  section('// One kind\'s rows, slowest first', 'function renderHotspots') +
  '\n({ prepare, rankedProfile })';
const context = vm.createContext({ shapeText: shape => '[' + (shape || []).join(',') + ']' });
const { prepare, rankedProfile } = vm.runInContext(code, context);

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
console.log('viewer profile checks passed');
