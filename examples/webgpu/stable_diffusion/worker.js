// Runs Stable Diffusion off the page's thread with the three exported
// kernels, as stable_diffusion.cpp does: CLIP embeds the prompt and the empty
// prompt, the diffusor takes DDIM steps from seeded noise, and the decoder
// turns the latent into pixels. Messages in: {prompt, steps, seed, guidance}.
// Messages out: {status}, {progress}, {ready}, {step}, {image}, {error}.
import { createScratch, fetchFile, loadKernel, loadMeta, requestDevice } from './intellect-webgpu.js';
import { ClipTokenizer } from './clip_tokenizer.js';

const names = ['text_model', 'diffusor', 'decoder'];
let tokenizer, kernels;

async function load() {
  postMessage({ status: 'Loading the tokenizer...' });
  const [vocab, merges] = await Promise.all([
    fetchFile('vocab.json').then((r) => r.json()), fetchFile('merges.txt').then((r) => r.text())]);
  tokenizer = new ClipTokenizer(vocab, merges);
  const base = new URL('./', self.location.href);
  const metas = await Promise.all(names.map((name) => loadMeta(name, base)));
  const device = await requestDevice(metas);
  device.lost.then((info) => postMessage({ error: `The GPU device was lost: ${info.message || info.reason}` }));
  // The kernels run one after another, so they share scratch buffers: about
  // 2.6 GB instead of 5 GB of GPU memory.
  const scratch = createScratch(device, metas);
  kernels = {};
  for (const [i, name] of names.entries()) {
    postMessage({ status: `Downloading ${name} (${i + 1} of ${names.length})...` });
    kernels[name] = await loadKernel(name, {
      device, meta: metas[i], scratch, base,
      onProgress: (received, total) => postMessage({ progress: (i + received / total) / names.length }),
    });
  }
  const info = device.adapterInfo;
  postMessage({ ready: [info?.vendor, info?.architecture].filter(Boolean).join(' ') || 'WebGPU' });
}

// Standard normal noise from a seed (mulberry32 and Box-Muller).
function noise(seed, count) {
  let state = seed >>> 0;
  const uniform = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - uniform())), angle = 2 * Math.PI * uniform();
    out[i] = r * Math.cos(angle);
    if (i + 1 < count) out[i + 1] = r * Math.sin(angle);
  }
  return out;
}

// Stops at the first non-finite result, naming the stage that produced it.
function finite(values, where) {
  const bad = values.findIndex((v) => !Number.isFinite(v));
  if (bad >= 0)
    throw new Error(`The GPU returned ${values[bad]} at element ${bad} of ${where}. ` +
                    'Try a new incognito window; if it persists, report this message.');
  return values;
}

async function generate({ prompt, steps, seed, guidance }) {
  const start = performance.now();
  const empty = finite(await kernels.text_model.run({ ids: tokenizer.encode('') }), 'the empty prompt\'s embedding');
  const conditioned = finite(await kernels.text_model.run({ ids: tokenizer.encode(prompt) }), 'the prompt\'s embedding');
  const context = new Float32Array(empty.length * 2);
  context.set(empty);
  context.set(conditioned, empty.length);

  // Scaled-linear betas from 0.00085 to 0.012 over 1000 steps, sampled at
  // steps timesteps 1, 1 + 1000 / steps, ... as stable_diffusion.cpp does.
  const cumulative = [];
  for (let i = 0, product = 1; i < 1000; i++) {
    const beta = (Math.sqrt(0.00085) + (Math.sqrt(0.012) - Math.sqrt(0.00085)) * i / 999) ** 2;
    cumulative.push(product *= 1 - beta);
  }
  const timesteps = Array.from({ length: steps }, (_, i) => 1 + i * Math.floor(1000 / steps));

  let latent = noise(seed, 4 * 64 * 64);
  for (let i = timesteps.length - 1; i >= 0; i--) {
    const stepStart = performance.now();
    latent = await kernels.diffusor.run({
      latent, context, t: new Float32Array([timesteps[i]]), guidance: new Float32Array([guidance]),
      alpha: new Float32Array([cumulative[timesteps[i]]]),
      alpha_prev: new Float32Array([i ? cumulative[timesteps[i - 1]] : 1]),
    });
    finite(latent, `the latent after step ${timesteps.length - i}`);
    postMessage({ step: { done: timesteps.length - i, total: timesteps.length,
                          seconds: (performance.now() - stepStart) / 1000 } });
  }
  postMessage({ status: 'Decoding...' });
  const planes = await kernels.decoder.run({ latent });
  finite(planes, 'the decoded image');
  const pixels = new Uint8ClampedArray(512 * 512 * 4);
  for (let p = 0; p < 512 * 512; p++) {
    for (let c = 0; c < 3; c++) pixels[p * 4 + c] = Math.round(255 * planes[c * 512 * 512 + p]);
    pixels[p * 4 + 3] = 255;
  }
  postMessage({ image: pixels, seconds: (performance.now() - start) / 1000 }, [pixels.buffer]);
}

const ready = load().catch((error) => postMessage({ error: error.message }));
let queue = ready;
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    if (kernels) await generate(data);
  }).catch((error) => postMessage({ error: error.message }));
};
