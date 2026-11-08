// Runs GPT-2 off the page's thread: loads the exported kernel and tokenizer,
// then answers each message with a reply sampled one token at a time, as
// gpt2_chat.cpp does. Messages in: {message} or {reset}. Messages out:
// {status}, {progress}, {ready}, {token}, {done}, {error}.
import { loadKernel } from './intellect-webgpu.js';
import { Tokenizer } from './tokenizer.js';

const temperature = 0.8, topK = 40, maxTokens = 64;
let kernel, tokenizer, context, endOfText;
let transcript = [];

// Samples from softmax(logits / temperature) over the topK most likely tokens.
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

async function load() {
  postMessage({ status: 'Loading the tokenizer...' });
  const [vocab, merges] = await Promise.all([
    fetch('vocab.json').then((r) => r.json()), fetch('merges.txt').then((r) => r.text())]);
  tokenizer = new Tokenizer(vocab, merges);
  endOfText = tokenizer.id('<|endoftext|>');
  postMessage({ status: 'Downloading GPT-2...' });
  kernel = await loadKernel('gpt2', {
    base: new URL('./', self.location.href),
    onProgress: (received, total) => postMessage({ progress: received / total }),
  });
  context = kernel.inputs.tokens.shape[0];
  const info = kernel.device.adapterInfo;
  postMessage({ ready: [info?.vendor, info?.architecture].filter(Boolean).join(' ') || 'WebGPU' });
}

async function reply(message) {
  transcript.push(...tokenizer.encode((transcript.length ? '\n' : '') + `User: ${message}\nGPT-2:`));
  const decoder = new TextDecoder();
  const tokens = new Float32Array(context), last = new Float32Array(1);
  const start = performance.now();
  let generated = 0;
  for (; generated < maxTokens; generated++) {
    if (transcript.length > context) transcript = transcript.slice(transcript.length - context);
    tokens.fill(0);
    tokens.set(transcript);
    last[0] = transcript.length - 1;
    const next = sample(await kernel.run({ tokens, last }));
    const text = decoder.decode(tokenizer.bytes(next), { stream: true });
    if (next === endOfText || text.includes('\n')) break;
    transcript.push(next);
    if (text) postMessage({ token: text });
  }
  postMessage({ done: { tokens: generated, seconds: (performance.now() - start) / 1000 } });
}

const ready = load().catch((error) => postMessage({ error: error.message }));
let queue = ready;
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    if (!kernel) return;
    if (data.reset) transcript = [];
    else await reply(data.message);
  }).catch((error) => postMessage({ error: error.message }));
};
