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
const elements = { '#summary': {}, '#download': { disabled: true } };
const downloads = [], cleanup = [], urls = new Map();
const location = { hash: '' }, prof = { view: 'hotspots' };
const context = vm.createContext({
  savedPage, location, prof, URLSearchParams, Blob,
  shapeText: shape => '[' + (shape || []).join(',') + ']',
  $: selector => elements[selector],
  summaryText: () => '', switchTab() {}, renderSidebar() {}, renderStep() {},
  document: { body: { append() {} } },
  h: (tag, props) => ({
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
  '\n({ load, downloadViewer, parseTraceText, S })';
const { load, downloadViewer, parseTraceText, S } = vm.runInContext(code, context);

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
  console.log('viewer download and profiler selection checks passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
