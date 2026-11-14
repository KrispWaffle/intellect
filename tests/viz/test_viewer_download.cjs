// Exercises download round trips and profiler selection without a browser.
// Usage: node test_viewer_download.cjs [viewer.html]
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

// The tests here and beside this file run sections of the viewer's script, so
// a syntax error elsewhere in it would pass them all. Parse the whole script.
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
assert(scripts.length > 0, 'the viewer has a script');
for (const script of scripts) new vm.Script(script, { filename: 'viewer.html' });

// The theme is chosen in the head. The main script follows the trace, so the
// frames a browser draws while the trace arrives come before it runs.
{
  const head = html.slice(0, html.indexOf('<body>'));
  const early = [...head.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
  assert.equal(early.length, 1, 'the viewer sets its theme before its body');
  const paintedFor = (getItem, system) => {
    const root = { dataset: {}, style: { setProperty(name, value) { this[name] = value; } } };
    vm.runInNewContext(early[0], {
      document: { documentElement: root },
      localStorage: { getItem },
      matchMedia: query => ({ matches: query === '(prefers-color-scheme: dark)' && system === 'dark' }),
    });
    return { theme: root.dataset.theme, label: root.style['--theme-choice'] };
  };
  const themeFor = (getItem, system) => paintedFor(getItem, system).theme;
  for (const [stored, system, want] of [[null, 'light', 'light'], [null, 'dark', 'dark'], ['auto', 'dark', 'dark'],
    ['dark', 'light', 'dark'], ['light', 'dark', 'light']]) {
    assert.equal(themeFor(key => key === 'intellect-viz-theme' ? stored : null, system), want,
      `Theme: ${stored || 'unset'} on a ${system} system is ${want} from the first frame`);
  }
  assert.equal(themeFor(() => { throw new Error('blocked'); }, 'dark'), 'dark', 'a browser that blocks storage follows the system');

  // The Theme button's label is the same script's, through CSS: text written
  // into the button would say "auto" until the main script ran.
  assert(/<button[^>]* id="theme"[^>]*>Theme: <\/button>/.test(html), 'the Theme button names no choice in its markup');
  assert(html.includes('#theme::after { content: var(--theme-choice, "auto"); }'), 'the Theme button draws the choice the head script set');
  assert.equal(paintedFor(() => 'dark', 'light').label, '"dark"', 'the button says dark from the first frame');
  assert.equal(paintedFor(() => null, 'dark').label, '"auto"', 'no stored choice is auto');
  assert.deepEqual(paintedFor(() => 'x"; }', 'dark'), { theme: 'dark', label: '"auto"' }, 'a stored value that is no theme is auto');
}

const traceSlot = { textContent: '' };
const savedPage = {
  querySelector: () => traceSlot,
  get outerHTML() { return `<html><script id="trace" type="application/json">${traceSlot.textContent}</script></html>`; },
};
// Enough of an element for showSource: attributes, dataset and children.
function element() {
  const attributes = {};
  return {
    attributes, dataset: {}, children: [], hidden: true,
    setAttribute(name, value) { attributes[name] = value; },
    removeAttribute(name) { delete attributes[name]; delete this[name]; },
    replaceChildren(...nodes) { this.children = nodes; },
  };
}
const elements = { '#summary': {}, '#download': { disabled: true }, '#run-info': { hidden: true }, '#source': element(), '#brand': element() };
const doc = { body: { append() {} }, title: 'intellect viz' };
const downloads = [], cleanup = [], urls = new Map();
const location = { hash: '' }, prof = { view: 'hotspots' };
const context = vm.createContext({
  savedPage, location, prof, URLSearchParams, Blob,
  shapeText: shape => '[' + (shape || []).join(',') + ']',
  $: selector => elements[selector],
  summaryText: () => '', switchTab() {}, renderSidebar() {}, renderStep() {},
  document: doc,
  h: (tag, props) => ({
    tag, ...props,
    click() { assert.equal(tag, 'a'); downloads.push({ ...props, blob: urls.get(props.href) }); },
    remove() {},
  }),
  URL: {
    createObjectURL(blob) { const url = 'blob:' + urls.size; urls.set(url, blob); return url; },
    revokeObjectURL(url) { assert(urls.delete(url)); },
  },
  setTimeout: callback => cleanup.push(callback),
});
const code = section('// ---------------------------------------------------------------- trace',
                     '// ---------------------------------------------------------------- state') +
  section('const S = {', 'function writeHash') +
  section('function fmtUs', 'function fmtBytes') +
  section('// What the recorder noted about the run', 'function showRun') +
  section('const compareKey', 'function diffBox') + section('function lineDiff', 'function rewriteCard') +
  section('function previousGraph', '// What a rewrite changed') +
  section('// A reshape\'s or an expand\'s argument', '// Appends now') + section('// The stages of a partition or schedule step as code', '// A step') +
  section('// A line of the linearized IR as the viewer writes it', 'function visibleRoots') +
  section('// The plans a schedule search measured, once each', 'function renderSearch') +
  section('function load(trace)', 'function openFile') +
  '\n({ load, downloadViewer, parseTraceText, mergeChunk, showSource, runFacts, matchKernels, sourceOf, scheduleOf, diffHunks, changeText, graphCode, baseGraph, stageCode, basePartition, codeHits, matchesFilter, searchPlans, searchBatches, S })';
const { load, downloadViewer, parseTraceText, mergeChunk, showSource, runFacts, matchKernels, sourceOf, scheduleOf, diffHunks, changeText, graphCode, baseGraph, stageCode, basePartition, codeHits, matchesFilter, searchPlans, searchBatches, S } =
  vm.runInContext(code, context);

async function download(expected) {
  const count = downloads.length;
  downloadViewer();
  assert.equal(downloads.length, count + 1, 'each download starts a new file');
  const { blob, download: filename } = downloads.at(-1);
  assert.equal(filename, 'intellect-viz.html');
  assert.equal(blob.type, 'text/html;charset=utf-8');
  const page = await blob.text();
  assert(page.startsWith('<!doctype html>'), 'the file opens as HTML');
  assert.deepEqual(JSON.parse(JSON.stringify(parseTraceText(page))), expected,
    'the downloaded trace retains the original data without runtime caches or circular links');
  cleanup.shift()();
  assert.equal(urls.size, 0, 'object URLs are released after downloading');
  return page;
}

(async () => {
  const trace = { version: 1, kernels: [{ id: 1, name: 'first', steps: [], compiled_ids: [1],
    source: '</script><script>alert("trace")</script> & Unicode: \u03bb' }],
    events: [{ cat: 'run', kernel: 1, ts: 0, dur: 10, lane: 'CPU' }],
    profile: [{ kind: 'kernel', id: 1, calls: 1, total: 10 }] };
  const expected = JSON.parse(JSON.stringify(trace));
  load(trace);
  assert.equal(elements['#download'].disabled, false, 'loading a trace enables Download');
  assert.equal(S.tab, 'profiler', 'profiles open the Profiler tab');
  assert.equal(prof.view, 'timeline', 'Timeline opens first');
  assert.equal(trace.profile[0].k, trace.kernels[0], 'the rendered profile has circular links');
  assert(!traceSlot.textContent.includes('<'), 'trace data cannot close its script tag');
  const page = await download(expected);

  location.hash = '#tab=profiler&view=hotspots';
  load(parseTraceText(page));
  assert.equal(prof.view, 'hotspots', 'explicit Hotspots links still work');
  await download(expected);

  location.hash = '#tab=profiler&view=timeline';
  load(JSON.parse(JSON.stringify(expected)));
  assert.equal(prof.view, 'timeline', 'explicit Timeline links still work');

  const next = { version: 1, kernels: [], events: [], profile: [] };
  location.hash = '#tab=profiler&view=hotspots';
  load(JSON.parse(JSON.stringify(next)));
  assert.equal(prof.view, 'timeline', 'traces without profiles use Timeline');
  await download(next);

  // The source pill, and the name as a link back to a relay's runs.
  const pill = elements['#source'], brand = elements['#brand'];
  showSource('remote', 'K7F2-29QX');
  assert.equal(pill.hidden, false);
  assert.equal(pill.dataset.kind, 'remote');
  assert.deepEqual(pill.children.map(c => c.text || c), ['remote', 'K7F2-29QX']);
  assert.equal(doc.title, 'intellect viz · remote K7F2-29QX');
  assert.equal(brand.attributes.href, '.', 'on a relay the name links back to the runs');
  showSource('file', 'capture.html');
  assert.equal(pill.dataset.kind, 'file');
  assert.equal(doc.title, 'intellect viz · saved file capture.html');
  assert(!('href' in brand.attributes), 'a file loaded into a relay page has no runs to go back to');
  showSource('local', '');
  assert.deepEqual(pill.children, ['local']);
  assert(!('href' in brand.attributes), 'the local viewer has no runs page');
  showSource('remote', 'K7F2-29QX', 'live');
  assert.equal(pill.dataset.state, 'live');
  assert.deepEqual(pill.children.map(c => c.text || c), ['remote', 'K7F2-29QX'],
    'only the dot and the tab title tell a live run apart');
  assert.equal(doc.title, 'intellect viz · remote K7F2-29QX · live');
  showSource('remote', 'K7F2-29QX', 'stopped');
  assert.equal(pill.dataset.state, 'stopped');
  showSource('remote', 'K7F2-29QX', 'done');
  assert(!('state' in pill.dataset), 'a finished run is not marked');
  assert.deepEqual(pill.children.map(c => c.text || c), ['remote', 'K7F2-29QX']);

  // A live run's chunks add up to its trace.
  const run = [
    { version: 1, now: 10, dropped_events: 0, kernels: [{ id: 1, name: 'a' }, { id: 2, name: 'b' }], events: [{ ts: 0 }],
      metrics: { loss: { stride: 1, steps: 2, from: 0, points: [[1, 0.9], [2, 0.5]] } },
      bin_us: 1000, event_count: 1, rollups: [
        { cat: 'run', lane: 'CPU', kernel: 1, count: 3, total: 30, min: 5, max: 15, end: 2100, bins: [[0, 2, 20, 15], [2, 1, 10, 10]] }] },
    { version: 1, now: 20, dropped_events: 3, kernels: [{ id: 1, name: 'a', compiled_ids: [7] }, { id: 3, name: 'c' }],
      events: [{ ts: 12 }, { ts: 15 }], profile: [{ id: 7 }],
      // The last bucket of "loss" comes again with its final value, and a new one follows.
      metrics: { loss: { stride: 1, steps: 3, from: 1, points: [[2, 0.7], [3, null]] }, accuracy: { stride: 1, steps: 1, from: 0, points: [[3, 0.5]] } },
      bin_us: 1000, event_count: 3, rollups: [
        { cat: 'run', lane: 'CPU', kernel: 1, count: 5, total: 52, min: 5, max: 15, end: 3300, bins: [[2, 2, 20, 10], [3, 1, 12, 12]] },
        { cat: 'scope', lane: 'host', label: 'step', count: 1, total: 9, min: 9, max: 9, end: 9, bins: [[0, 1, 9, 9]] }] },
  ].reduce(mergeChunk, { kernels: [], events: [] });
  assert.deepEqual(JSON.parse(JSON.stringify(run)), {
    version: 1, now: 20, dropped_events: 3, profile: [{ id: 7 }],
    kernels: [{ id: 1, name: 'a', compiled_ids: [7] }, { id: 2, name: 'b' }, { id: 3, name: 'c' }],
    events: [{ ts: 0 }, { ts: 12 }, { ts: 15 }],
    metrics: { loss: { stride: 1, steps: 3, points: [[1, 0.9], [2, 0.7], [3, null]] }, accuracy: { stride: 1, steps: 1, points: [[3, 0.5]] } },
    bin_us: 1000, event_count: 3, rollups: [
      { cat: 'run', lane: 'CPU', kernel: 1, count: 5, total: 52, min: 5, max: 15, end: 3300, bins: [[0, 2, 20, 15], [2, 2, 20, 10], [3, 1, 12, 12]] },
      { cat: 'scope', lane: 'host', label: 'step', count: 1, total: 9, min: 9, max: 9, end: 9, bins: [[0, 1, 9, 9]] }],
  }, 'a kernel sent again replaces itself in place; events append; a metric and a rollup take their changed buckets and bins');
  // prepare() summarizes each metric; a value that was not finite is skipped.
  load(JSON.parse(JSON.stringify(run)));
  const series = Object.fromEntries(vm.runInContext('T', context).series.map(s => [s.name, s]));
  assert.deepEqual([series.loss.min, series.loss.max, series.loss.minAt, series.loss.first, series.loss.last, series.loss.bad],
    [0.7, 0.9, 1, 0.9, 0.7, 1]);
  assert.deepEqual([series.accuracy.buckets.length, series.accuracy.min], [1, 0.5]);
  // Totals come from the rollups, which count every event: five runs, though the trace lists none of them one by one.
  const merged = vm.runInContext('T', context);
  assert.deepEqual([merged.kernels[0].runCount, merged.kernels[0].runTotal, merged.kernels[0].runMax, merged.kernels[0].runMean],
    [5, 52, 15, 10.4]);
  assert.equal(merged.rollups.find(r => r.cat === 'scope').name, 'step');
  // Wider bins: a chunk then brings every bin again, and the old ones go.
  mergeChunk(run, { bin_us: 2000, event_count: 6, rollups: [
    { cat: 'run', lane: 'CPU', kernel: 1, count: 6, total: 60, min: 5, max: 15, end: 5000, bins: [[0, 2, 20, 15], [1, 3, 32, 12], [2, 1, 8, 8]] }] });
  assert.deepEqual(JSON.parse(JSON.stringify(run.rollups.map(r => r.bins))), [[[0, 2, 20, 15], [1, 3, 32, 12], [2, 1, 8, 8]], []]);
  // Wide buckets of a metric: mean, lowest, highest and steps that were not finite.
  mergeChunk(run, { metrics: { loss: { stride: 2, steps: 5, from: 0, points: [[1, 0.8, 0.7, 0.9, 0], [3, 0.4, 0.4, 0.4, 1], [5, 0.3, 0.3, 0.3, 0]] } } });
  load(JSON.parse(JSON.stringify(run)));
  const wide = vm.runInContext('T', context).series.find(s => s.name === 'loss');
  assert.deepEqual([wide.stride, wide.steps, wide.min, wide.minAt, wide.max, wide.first, wide.last, wide.bad], [2, 5, 0.3, 4, 0.9, 0.8, 0.3, 1]);
  // Steps per second come from when a loss's buckets began; the last bucket has no end, so no rate.
  load({ version: 1, kernels: [], events: [], metrics: {
    loss: { kind: 'loss', stride: 2, steps: 8, from: 0, points: [[0, 1, 1, 1, 0], [1e6, 1, 1, 1, 0], [1.5e6, 1, 1, 1, 0], [3.5e6, 1, 1, 1, 0]] },
    accuracy: { kind: 'value', stride: 1, steps: 2, from: 0, points: [[1, 0.5], [2, 0.6]] },
    'host memory (MiB)': { kind: 'sample', stride: 1, steps: 2, from: 0, points: [[1e6, 100], [2e6, 120]] } } });
  // Through JSON: the viewer's arrays are another context's, which deepEqual tells apart.
  const shown = JSON.parse(JSON.stringify(vm.runInContext('T', context).series));
  assert.deepEqual(shown.map(s => [s.name, s.kind]), [['loss', 'loss'], ['loss · steps per second', 'rate'],
    ['accuracy', 'value'], ['host memory (MiB)', 'sample']], 'a loss is followed by its rate; the program\'s own metrics have none');
  assert.deepEqual(shown[1].buckets.map(b => b.mean), [2, 4, 1], 'two steps in 1 s, in 0.5 s and in 2 s');
  assert.deepEqual([shown[1].stride, shown[1].min, shown[1].max, shown[1].last], [2, 1, 4, 1]);
  // A schedule search: plans count once, and each batch compares against its own requested plan.
  const plan = (schedules, ms, kept) => ({ schedules, ms, ...(kept ? { kept: true } : {}) });
  const search = { done: true, batches: [
    { round: 1, stage: 0, plans: [plan(['scalar'], 10), plan(['unroll 4'], 4, true), plan(['unroll 8'], null)] },
    { round: 2, stage: 0, plans: [plan(['scalar'], 20), plan(['unroll 4'], 8), plan(['unroll 4 split'], 6, true)] }] };
  assert.equal(searchPlans(search).length, 4, 'a plan timed in two batches is one plan');
  const grouped = JSON.parse(JSON.stringify(searchBatches(search)));
  assert.deepEqual(grouped.map(b => b.plans.map(p => [p.schedules[0], p.result, p.isNew, p.change])), [
    [['scalar', 'dropped', false, null], ['unroll 4', 'kept', true, -0.6], ['unroll 8', 'rejected', true, null]],
    [['scalar', 'dropped', false, null], ['unroll 4', 'dropped', false, -0.6], ['unroll 4 split', 'selected', true, -0.7]]],
    'a change is against the requested plan of the same batch, though the second batch ran twice as slow');
  const flat = JSON.parse(JSON.stringify(searchBatches({ done: true, batches: [{ round: 1, stage: 0, plans: [plan(['scalar'], 10, true), plan(['unroll 4'], 9.9)] }] })));
  assert.deepEqual(flat[0].plans.map(p => p.result), ['selected', 'dropped'], 'a gain under 2% keeps the requested plan');
  // The step and its merge: a chunk brings a search whole.
  const live1 = [{ kernels: [{ id: 1, name: 'k', steps: [], compiled_ids: [] }], events: [], searches: [{ id: 1, kernel: 1, done: false, batches: [search.batches[0]] }] },
    { searches: [{ ...search, id: 1, kernel: 1 }] }].reduce(mergeChunk, { kernels: [], events: [] });
  load(JSON.parse(JSON.stringify(live1)));
  const stepped = vm.runInContext('T', context).kernels[0].steps;
  assert.deepEqual([stepped.length, stepped[0].kind, stepped[0].search.batches.length], [1, 'search', 2]);
  // The filter finds text in generated source and linearized IR, by step and line.
  const searched = { search: '7 relu c add', steps: [
    { kind: 'graph', name: 'tensor graph', nodes: [] },
    { kind: 'linear', name: 'linearized IR', lines: [{ id: 0, op: 'DEFINE_GLOBAL', arg: 0, src: [] }, { id: 4, op: 'MAX', src: [2, 3] }, { id: 5, op: 'STORE', src: [0, 4] }] },
    { kind: 'code', name: 'C source', source: 'void k(float *buf0) {\n  float v4 = fmaxf(v2, v3);\n  buf0[i] = v4;\n}\n' }] };
  const hits = (text) => JSON.parse(JSON.stringify(codeHits(searched, text)));
  assert.deepEqual(hits('fmaxf'), [{ step: 2, lines: [1] }], 'source is searched by line');
  assert.deepEqual(hits('= max (%2, %3)'), [{ step: 1, lines: [1] }], 'IR is searched as the viewer writes it');
  assert.deepEqual(hits('buf0'), [{ step: 2, lines: [0, 2] }]);
  assert.deepEqual([hits('v'), hits('nothing like it')], [[], []], 'one character is too little to search code for');
  assert.deepEqual([matchesFilter(searched, 'relu'), matchesFilter(searched, 'fmaxf'), matchesFilter(searched, 'sqrt')], [true, true, false],
    'the filter keeps a kernel named by the text or with it in its code');
  // A graph as code: a line per node, sources first, named by IR id; a rewrite's lines line up with the graph before it.
  const graphed = { nodes: [
    { op: 'ARRAY', shape: [2, 3], id: 14, src: [] }, { op: 'CONST', arg: '0.5', shape: [], id: 22, src: [] },
    { op: 'ADD', shape: [], id: 23, src: [1, 1] }, { op: 'MUL', shape: [2, 3], id: 25, src: [0, 2] },
    { op: 'CONST', arg: '1', shape: [], id: 23, src: [] }, { op: 'MUL', shape: [2, 3], id: 25, src: [0, 4] },
    { op: 'STAGE', arg: 'S0 scalar', shape: [2, 3], id: 0, src: [0] }, { op: 'RESHAPE', shape: [6], src: [0] },
    { op: 'BUFFER', arg: 'buf0', shape: [2, 3], id: 14, src: [] }] };
  const lowered = graphCode(graphed, { nodes: [0, 1, 2, 3] }).map(line => line.text);
  const folded = graphCode(graphed, { nodes: [0, 4, 5] }).map(line => line.text);
  const pad = call => call.padEnd(30) + '  // ';
  assert.deepEqual(JSON.parse(JSON.stringify(lowered)),
    [pad('%14 = ARRAY()') + '[2,3]', pad('%22 = CONST(0.5)') + '[]', pad('%23 = ADD(%22, %22)') + '[]', pad('%25 = MUL(%14, %23)') + '[2,3]']);
  assert.deepEqual([folded[0], folded[2]], [lowered[0], lowered[3]],
    'the node rebuilt above the fold keeps its name, so its line and every untouched line read the same after it');
  assert.equal(folded[1], pad('%23 = CONST(1)') + '[]');
  assert.deepEqual(JSON.parse(JSON.stringify(graphCode(graphed, { nodes: [0, 8, 6, 7] }))).map(line => line.text.replace(/ +\/\//, ' //')),
    ['%14 = ARRAY() // [2,3]', '%14.2 = BUFFER(buf0) // [2,3]', 'S0 = STAGE(%14, S0 scalar) // [2,3]', 'n7 = RESHAPE(%14, [6]) // [6]'],
    'a second node with an IR id is told apart; a stage is named by its number; a node without an id by its place; a reshape takes its shape as its argument');
  // What a line is drawn from: its sources as node ids to link, its argument, its shape, and the gap that puts the shape where the text has it.
  const drawn = JSON.parse(JSON.stringify(graphCode(graphed, { nodes: [0, 1, 2, 3] })));
  assert.deepEqual(drawn[3], { id: 3, name: '%25', op: 'MUL', tint: 'MUL', srcs: [{ id: 0, name: '%14' }, { id: 2, name: '%23' }], arg: '', shape: '[2,3]', pad: 13,
    text: pad('%25 = MUL(%14, %23)') + '[2,3]' });
  assert.deepEqual([drawn[1].arg, drawn[1].srcs], ['0.5', []], 'a constant has its value as its argument and no sources');
  assert.equal(JSON.parse(JSON.stringify(graphCode(graphed, { nodes: [0, 6] })))[1].tint, 'STAGE');
  for (const line of drawn)
    assert.equal(`${line.name} = ${line.op}(${[...line.srcs.map(src => src.name), ...(line.arg ? [line.arg] : [])].join(', ')})${' '.repeat(line.pad)}// ${line.shape}`, line.text,
      'a line drawn from its parts reads as its text');
  // What a step's code is compared with: lowering against the Tensor graph, a rewrite against the graph before it.
  const passes = { steps: [
    { kind: 'graph', name: 'tensor graph', root: 3, nodes: [0, 1, 2, 3] }, { kind: 'graph', name: 'lowered', root: 3, nodes: [0, 1, 2, 3] },
    { kind: 'rewrite', name: 'const_fold', root: 5, nodes: [0, 4, 5] }, { kind: 'rewrite', name: 'const_fold', nodes: [] },
    { kind: 'schedule', name: 'schedule', root: 5, nodes: [0, 4, 5] }, { kind: 'graph', name: 'stage graph', root: 6, nodes: [6] }] };
  assert.deepEqual(passes.steps.map(st => passes.steps.indexOf(baseGraph(passes, st))), [-1, 0, 1, -1, -1, -1],
    'lowering is compared with the Tensor graph, a rewrite with the graph before it, and a rewrite without a snapshot or any other step with nothing');
  assert.equal(baseGraph({ steps: [passes.steps[1]] }, passes.steps[1]), null, 'a program stage has no Tensor graph to compare with');
  // Stages as code: a stage is named by the value it stores, so the stage fusion left alone keeps its line.
  const planned = { nodes: [
    { op: 'ARRAY', shape: [8, 4], id: 1, src: [] }, { op: 'MATMUL', shape: [8, 2], id: 4, src: [0, 0] },
    { op: 'ADD', shape: [8, 2], id: 5, src: [1, 0] }, { op: 'REDUCE', arg: 'Sum axes=[1]', shape: [8], id: 6, src: [2] }] };
  const unfused = { kind: 'partition', nodes: [0, 1, 2, 3], stages: [
    { index: 0, value: 1, nodes: [1] }, { index: 1, value: 2, nodes: [2] }, { index: 2, value: 3, nodes: [3] }] };
  const fused = { kind: 'schedule', nodes: [0, 1, 2, 3], stages: [
    { index: 0, value: 2, nodes: [2, 1], buffer: 1 }, { index: 1, value: 3, nodes: [3], buffer: 2 }, { index: 2, value: -1, nodes: [] }] };
  const stageLines = step => JSON.parse(JSON.stringify(stageCode(planned, step))).map(line => line.text.replace(/ +\/\//, ' //'));
  assert.deepEqual(stageLines(unfused), ['%4 = STAGE(MATMUL %4) // [8,2]', '%5 = STAGE(ADD %5) // [8,2]', '%6 = STAGE(REDUCE %6) // [8]']);
  assert.deepEqual(stageLines(fused), ['%5 = STAGE(MATMUL %4, ADD %5) // [8,2]', '%6 = STAGE(REDUCE %6) // [8]'],
    'a fused stage lists its nodes in graph order; the stage after it has another number and the same line; a stage without a value has none');
  assert.deepEqual(stageCode(planned, fused).map(line => line.value), [2, 3], 'a line carries the node its stage stores');
  // What fusion's stages are compared with: the planner's first partition, for a kernel's schedule and a program's stages.
  const ran = { kind: 'partition', name: 'stages', nodes: [0, 1, 2, 3], stages: [] }, drawn0 = { kind: 'graph', name: 'program graph', nodes: [] };
  assert.deepEqual([unfused, fused, ran, drawn0].map(st => basePartition({ steps: [drawn0, unfused, fused, ran] }, st)), [null, unfused, unfused, null]);
  assert.equal(basePartition({ steps: [fused] }, fused), null, 'a program stage, planned alone, has no partition to compare with');
  assert.deepEqual(JSON.parse(JSON.stringify(stageCode(planned, fused)[0].srcs)), [{ id: 1, op: 'MATMUL', name: '%4' }, { id: 2, op: 'ADD', name: '%5' }],
    'and the nodes it computes, each with its op, to colour and link');
  // Comparing two runs: kernels pair by path, what they compute, backend and shape, in order.
  const entry = (id, title, shape, extra = {}) => ({ id, title, path: 'train', backend: 'C', shape, steps: [], ...extra });
  const mine = [entry(1, 'matmul', [4, 4]), entry(2, 'matmul', [4, 4]), entry(3, 'add', [4]), entry(9, 'S0 x', [1], { derived: true }),
    entry(4, 'kernel_stage_7_exp_4', [4], { summary: 'exp_4' })];
  const theirs = [entry(11, 'matmul', [4, 4]), entry(12, 'add', [8]), entry(13, 'kernel_stage_5_exp_4', [4], { summary: 'exp_4' })];
  assert.deepEqual(JSON.parse(JSON.stringify(matchKernels(mine, theirs))).map(([a, b]) => [a && a.id, b && b.id]),
    [[1, 11], [2, null], [3, null], [4, 13], [null, 12]],
    'the second of two alike has no partner; another shape is another kernel; a stage pairs by what it computes; cut-out stages are skipped');
  const coded = source => ({ steps: [{ kind: 'code', source }, { kind: 'schedule', stages: [{ summary: 'matmul_4x4', schedule: 'tile(0,4)', reason: 'fits' }] }] });
  assert.equal(sourceOf(coded('void k_stage_3(){ k_stage_12(); }')), 'void k_stage_N(){ k_stage_N(); }', 'a stage renumbered is not a change');
  assert.deepEqual(JSON.parse(JSON.stringify(scheduleOf(coded('')))), ['matmul_4x4 · tile(0,4) · fits']);
  assert.deepEqual(JSON.parse(JSON.stringify(diffHunks(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'], ['a', 'b', 'c', 'd', 'e', 'f', 'X', 'h'], 1))),
    [['…', 5], [' ', 'f'], ['-', 'g'], ['+', 'X'], [' ', 'h']], 'a diff keeps its changes, the lines around them, and how many it left out');
  assert.deepEqual([changeText(90, 100), changeText(110, 100), changeText(100, 100), changeText(5, 0), changeText(null, 100)],
    ['▼ 10.0%', '▲ 10.0%', 'same', '–', '–']);
  // Checked values: a chunk brings an entry as it stands; the first to hold a value not finite is where it began.
  const checked = [
    { kernels: [{ id: 1, name: 'mul', steps: [], compiled_ids: [] }, { id: 2, name: 'log', steps: [], compiled_ids: [] }], events: [],
      values: [{ kernel: 1, checks: 1, bad: 0, min: 1, max: 2, mean: 1.5 }, { name: 'weights', checks: 1, bad: 0, min: 0, max: 1, mean: 0.5 }] },
    { values: [{ kernel: 1, checks: 3, bad: 4, min: -8, max: 2, mean: -3, first_bad: { check: 3, ts: 900 } },
      { kernel: 2, checks: 2, bad: 4, first_bad: { check: 2, ts: 500 } }] },
  ].reduce(mergeChunk, { kernels: [], events: [] });
  assert.deepEqual(JSON.parse(JSON.stringify(checked.values.map(v => [v.kernel || v.name, v.checks, v.bad]))), [[1, 3, 4], ['weights', 1, 0], [2, 2, 4]]);
  load(JSON.parse(JSON.stringify(checked)));
  const seen = vm.runInContext('T', context);
  assert.deepEqual([seen.firstBad.label, seen.kernels[0].badValues, seen.kernels[1].badValues, seen.kernels[1].values.checks],
    ['#2 log', true, true, 2], 'the log kernel was first, though the mul kernel is listed first');
  // Run details: a chunk replaces them whole, and the run's end reads from them and the relay's state.
  assert.equal(elements['#run-info'].hidden, true, 'a trace without run details has no Run button');
  const started = { started: 1794634849, command: 'intellect train.cpp --viz', host: 'box', commit: 'feae785b0c647323999b961b4e0c5c15b74362ed',
    branch: 'main', version: '0.4.0', built_with: 'GCC 13.3.0', devices: { CPU: 'Some CPU' } };
  mergeChunk(run, { now: 2e6, run: started });
  mergeChunk(run, { now: 5e6, run: { ...started, ended: 'finished', compilers: { C: '/usr/bin/gcc' } } });
  load(JSON.parse(JSON.stringify(run)));
  assert.equal(elements['#run-info'].hidden, false);
  const facts = Object.fromEntries(runFacts(run, 'done'));
  assert.deepEqual([facts.Command, facts.Duration, facts.Commit, facts.intellect, facts.CPU, facts['C compiler'], 'Directory' in facts],
    ['intellect train.cpp --viz', '5.00 s · finished', 'feae785b0c64 on main', '0.4.0 · built with GCC 13.3.0', 'Some CPU', '/usr/bin/gcc', false]);
  assert.equal(Object.fromEntries(runFacts({ now: 2e6, run: started }, 'live')).Duration, '2.00 s · still running');
  assert.equal(Object.fromEntries(runFacts({ now: 2e6, run: started }, 'stopped')).Duration, '2.00 s · stopped without finishing');
  assert.equal(Object.fromEntries(runFacts({ now: 2e6, run: started }, null)).Duration, '2.00 s · not finished when this was saved');
  // A trace recorded before rollups gets them from its events.
  load({ version: 1, kernels: [{ id: 1, name: 'a', steps: [], compiled_ids: [] }], events: [
    { cat: 'run', lane: 'CPU', kernel: 1, ts: 100, dur: 300 }, { cat: 'run', lane: 'CPU', kernel: 1, ts: 900, dur: 400, details: { execution: 2 } },
    { cat: 'scope', lane: 'host', label: 'all', ts: 0, dur: 600000 }] });
  const old = vm.runInContext('T', context);
  assert.deepEqual([old.bin_us, old.event_count, old.kernels[0].runCount, old.kernels[0].runTotal, old.kernels[0].gpuExec], [2000, 3, 2, 700, 2]);
  assert.deepEqual(JSON.parse(JSON.stringify(old.rollups.find(r => r.cat === 'run').bins)), [[0, 2, 700, 400]],
    'a run from 900 to 1,300 lies in the first 2,000 µs bin');
  const all = old.rollups.find(r => r.cat === 'scope').bins;
  assert.deepEqual([all.length, all[0], all[299], all.reduce((a, b) => a + b[2], 0)].map(v => JSON.stringify(v)),
    ['300', '[0,1,2000,600000]', '[299,0,2000,0]', '600000'], 'a long event is busy in every bin it spans and counted where it starts');
  mergeChunk(run, { reset: true, version: 1, now: 30, kernels: [{ id: 4, name: 'd' }], events: [] });
  assert.deepEqual([run.kernels.map(k => k.id).join(), run.events.length, 'profile' in run, 'metrics' in run], ['4', 0, false, false],
    'a reset drops what came before it');
  showSource('__INTELLECT_VIZ_SOURCE__', '');
  assert.equal(pill.hidden, true, 'a viewer without a source shows no pill');
  console.log('viewer download, profiler selection and source checks passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
