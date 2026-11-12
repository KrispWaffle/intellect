// Runs SmolLM2 off the page's thread, as smollm_chat.cpp does: each message
// becomes a user turn in SmolLM2's chat template, and the reply streams one
// sampled token at a time until <|im_end|>. The model runs one token per call
// and keeps every layer's keys and values on the GPU, so each token of the
// conversation runs once. Messages in: {message}, {reset}.
// Messages out: {status}, {progress}, {ready}, {token}, {done}, {error}.
import { fetchFile, loadKernel } from './intellect-webgpu.js';
import { Tokenizer } from './tokenizer.js';

// SmolLM2's model card suggests a low temperature.
const temperature = 0.2, topK = 40, maxTokens = 256;
const system = 'You are a helpful AI assistant named SmolLM, trained by Hugging Face';
let kernel, tokenizer, context, imStart, imEnd, endOfText, newline, systemTurn;
let turns = [];
// The ids at positions 0, 1, ... of the GPU's key and value caches.
let cached = [];

function sample(logits) {
  const top = [];
  for (let i = 0; i < logits.length; i++) {
    if (top.length === topK && logits[i] <= logits[top[topK - 1]]) continue;
    let at = top.length === topK ? topK - 1 : top.length;
    while (at > 0 && logits[top[at - 1]] < logits[i]) { top[at] = top[at - 1]; at--; }
    top[at] = i;
  }
  const weights = top.map((id) => Math.exp((logits[id] - logits[top[0]]) / temperature));
  let pick = Math.random() * weights.reduce((a, b) => a + b, 0);
  for (let k = 0; k < top.length; k++) if ((pick -= weights[k]) <= 0) return top[k];
  return top[0];
}

// GPT-2's byte-level BPE after SmolLM2's first pre-tokenizer, which makes
// every digit its own piece.
const encode = (text) => text.split(/(\d)/).filter(Boolean).flatMap((piece) => tokenizer.encode(piece));
const turn = (role, text, closed) =>
  [imStart, ...encode(`${role}\n${text}`), ...(closed ? [imEnd, newline] : [])];

async function load() {
  postMessage({ status: 'Loading the tokenizer...' });
  const [vocab, merges] = await Promise.all([
    fetchFile('vocab.json').then((r) => r.json()), fetchFile('merges.txt').then((r) => r.text())]);
  tokenizer = new Tokenizer(vocab, merges);
  [imStart, imEnd, endOfText] = ['<|im_start|>', '<|im_end|>', '<|endoftext|>'].map((s) => tokenizer.id(s));
  newline = encode('\n')[0];
  systemTurn = turn('system', system, true);
  postMessage({ status: 'Downloading SmolLM2...' });
  kernel = await loadKernel('smollm', {
    base: new URL('./', self.location.href),
    onProgress: (received, total) => postMessage({ progress: received / total }),
  });
  // Each cache is [kv_heads, context, head_dim].
  context = kernel.state[0].shape[1];
  const info = kernel.device.adapterInfo;
  postMessage({ ready: [info?.vendor, info?.architecture].filter(Boolean).join(' ') || 'WebGPU' });
}

// The logits after the last of ids. Runs the ids after the longest prefix the
// cache holds, one per call; the last one runs even when the cache holds it.
async function next(ids) {
  let kept = 0;
  while (kept < cached.length && kept < ids.length && cached[kept] === ids[kept]) kept++;
  kept = Math.min(kept, ids.length - 1);
  cached.length = kept;
  let logits;
  for (let at = kept; at < ids.length; at++) {
    logits = await kernel.run({ token: new Float32Array([ids[at]]), position: new Float32Array([at]) });
    cached.push(ids[at]);
  }
  return logits;
}

async function reply(message) {
  turns.push(turn('user', message, true), turn('assistant', '', false));
  const decoder = new TextDecoder();
  const length = () => turns.reduce((n, t) => n + t.length, systemTurn.length);
  const start = performance.now();
  let generated = 0;
  for (; generated < maxTokens; generated++) {
    // Drop whole old turns, never the system prompt or the reply in progress.
    while (length() > context && turns.length > 2) turns.shift();
    if (length() > context) break;
    const id = sample(await next(systemTurn.concat(...turns)));
    if (id === imEnd || id === endOfText) break;
    turns[turns.length - 1].push(id);
    const text = decoder.decode(tokenizer.bytes(id), { stream: true });
    if (text) postMessage({ token: text });
  }
  turns[turns.length - 1].push(imEnd, newline);
  postMessage({ done: { tokens: generated, seconds: (performance.now() - start) / 1000 } });
}

const ready = load().catch((error) => postMessage({ error: error.message }));
let queue = ready;
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    if (!kernel) return;
    if (data.reset) turns = [];
    else await reply(data.message);
  }).catch((error) => postMessage({ error: error.message }));
};
