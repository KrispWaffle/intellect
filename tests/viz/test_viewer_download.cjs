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
const elements = { '#summary': {}, '#download': { disabled: true }, '#source': element(), '#brand': element() };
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
  section('function load(trace)', 'function openFile') +
  '\n({ load, downloadViewer, parseTraceText, mergeChunk, showSource, S })';
const { load, downloadViewer, parseTraceText, mergeChunk, showSource, S } = vm.runInContext(code, context);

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
      metrics: { loss: [[1, 0.9], [2, 0.7]] } },
    { version: 1, now: 20, dropped_events: 3, kernels: [{ id: 1, name: 'a', compiled_ids: [7] }, { id: 3, name: 'c' }],
      events: [{ ts: 12 }, { ts: 15 }], profile: [{ id: 7 }], metrics: { loss: [[3, null]], accuracy: [[3, 0.5]] } },
  ].reduce(mergeChunk, { kernels: [], events: [] });
  assert.deepEqual(JSON.parse(JSON.stringify(run)), {
    version: 1, now: 20, dropped_events: 3, profile: [{ id: 7 }],
    kernels: [{ id: 1, name: 'a', compiled_ids: [7] }, { id: 2, name: 'b' }, { id: 3, name: 'c' }],
    events: [{ ts: 0 }, { ts: 12 }, { ts: 15 }],
    metrics: { loss: [[1, 0.9], [2, 0.7], [3, null]], accuracy: [[3, 0.5]] },
  }, 'a kernel sent again replaces itself in place, and events and metric points append');
  // prepare() summarizes each metric; a value that was not finite is skipped.
  load(JSON.parse(JSON.stringify(run)));
  const series = Object.fromEntries(vm.runInContext('T', context).series.map(s => [s.name, s]));
  assert.deepEqual([series.loss.min, series.loss.max, series.loss.minAt, series.loss.last, series.loss.bad],
    [0.7, 0.9, 1, 1, 1]);
  assert.deepEqual([series.accuracy.points.length, series.accuracy.min], [1, 0.5]);
  mergeChunk(run, { reset: true, version: 1, now: 30, kernels: [{ id: 4, name: 'd' }], events: [] });
  assert.deepEqual([run.kernels.map(k => k.id).join(), run.events.length, 'profile' in run, 'metrics' in run], ['4', 0, false, false],
    'a reset drops what came before it');
  showSource('__INTELLECT_VIZ_SOURCE__', '');
  assert.equal(pill.hidden, true, 'a viewer without a source shows no pill');
  console.log('viewer download, profiler selection and source checks passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
