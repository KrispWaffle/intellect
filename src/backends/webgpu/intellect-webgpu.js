// Runs a kernel or program that intellect's export_webgpu() wrote, in a
// browser with WebGPU. <name>.json lists the buffers, the stages with each
// stage's WGSL module, the named inputs and any state; <name>.safetensors
// holds the other inputs' values: narrow inputs as they are, which the kernels
// read and widen, and float32 inputs as float16 where float16 holds them bit
// for bit.
// A program's state stays on the GPU: each run copies the state's new values
// over it after computing the output.
//
//   import { loadKernel } from './intellect-webgpu.js';
//   const kernel = await loadKernel('gpt2');
//   const logits = await kernel.run({ tokens, last });
//
// loadKernel requests its own device unless one is passed. A device for
// several kernels comes from requestDevice(kernels' metadata).

const LIMITS = ['maxStorageBufferBindingSize', 'maxBufferSize', 'maxStorageBuffersPerShaderStage'];

// A device with the adapter's largest limits, checked against what every
// kernel's metadata says it needs.
export async function requestDevice(metas = []) {
  if (!navigator.gpu) throw new Error('This browser does not support WebGPU.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const requiredLimits = {};
  for (const name of LIMITS) {
    requiredLimits[name] = adapter.limits[name];
    for (const meta of metas)
      if (meta.limits[name] > adapter.limits[name])
        throw new Error(`${meta.kernel} needs ${name} = ${meta.limits[name]}, but this adapter allows ${adapter.limits[name]}.`);
  }
  return adapter.requestDevice({ requiredLimits });
}

// Fetches a page's file, asking the server whether its cached copy is
// current. A plain fetch may reuse a cached file without asking, and pages
// served one after another from one origin (python -m http.server sends no
// Cache-Control) share names such as vocab.json, so a page could get another
// page's file.
export async function fetchFile(url) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) throw new Error(`Cannot load ${url}: HTTP ${response.status}`);
  return response;
}

let halfBits;
function widenHalf(h) {
  if (!halfBits) {
    halfBits = new Uint32Array(65536);
    const float = new Float32Array(1), bits = new Uint32Array(float.buffer);
    for (let h = 0; h < 65536; h++) {
      const sign = (h & 0x8000) << 16, exponent = (h >> 10) & 0x1f, mantissa = h & 0x3ff;
      float[0] = mantissa * 2 ** -24;
      halfBits[h] = sign | (exponent === 0 ? bits[0] : exponent === 31 ? 0x7f800000 | mantissa << 13
                                                                       : (exponent + 112) << 23 | mantissa << 13);
    }
  }
  return halfBits[h];
}

const NARROW = {
  f16: { dtype: 'F16', bits: 16 }, bf16: { dtype: 'BF16', bits: 16 }, u8: { dtype: 'U8', bits: 8 }, u4: { dtype: 'U8', bits: 4 },
  e2m1: { dtype: 'U8', bits: 4 }, e4m3: { dtype: 'U8', bits: 8 }, e8m0: { dtype: 'U8', bits: 8 },
};
const DTYPE_BYTES = { F32: 4, F16: 2, BF16: 2, U8: 1 };
const STAGING_BYTES = 1 << 23;
// The limit of safetensors' own reader and nn::load.
const HEADER_LIMIT = 100000000;

// writeBuffer takes whole 4-byte words at 4-byte offsets, so bytes wait in a
// staging array until a word is complete, and a narrow tensor that ends inside
// a word ends padded with zeros.
class TensorWriter {
  constructor(device, buffer, widen, errors) {
    this.device = device;
    this.errors = errors;
    this.buffer = buffer;
    this.widen = widen;
    this.staged = new Uint8Array(STAGING_BYTES);
    this.used = 0;
    this.offset = 0;
    this.odd = -1;
  }

  write(bytes) {
    if (!this.widen) {
      for (let at = 0; at < bytes.length;) {
        const n = Math.min(bytes.length - at, this.staged.length - this.used);
        this.staged.set(bytes.subarray(at, at + n), this.used);
        this.used += n;
        at += n;
        if (this.used === this.staged.length) this.flush(this.used);
      }
      return;
    }
    const words = new Uint32Array(this.staged.buffer);
    for (let at = 0; at < bytes.length; at++) {
      if (this.odd < 0) { this.odd = bytes[at]; continue; }
      words[this.used / 4] = widenHalf(this.odd | bytes[at] << 8);
      this.odd = -1;
      this.used += 4;
      if (this.used === this.staged.length) this.flush(this.used);
    }
  }

  end() {
    const whole = Math.ceil(this.used / 4) * 4;
    this.staged.fill(0, this.used, whole);
    this.flush(whole);
  }

  flush(bytes) {
    const words = bytes - bytes % 4;
    this.device.pushErrorScope('validation');
    this.device.pushErrorScope('out-of-memory');
    try {
      this.device.queue.writeBuffer(this.buffer, this.offset, this.staged, 0, words);
    } finally {
      for (let scope = 0; scope < 2; scope++)
        this.errors.push(this.device.popErrorScope().catch((error) => error));
    }
    this.offset += words;
    this.staged.copyWithin(0, words, bytes);
    this.used = bytes - words;
  }
}

// A large model's file does not fit one ArrayBuffer, so no more than a few
// staging arrays of it are ever in memory.
// Content-Length counts the bytes sent, which a compressing server makes
// fewer than the file's, so once the header gives the file's size progress
// reports that.
async function streamWeights(url, name, device, targets, onProgress) {
  const response = await fetchFile(url);
  let total = Number(response.headers.get('Content-Length')) || 0;
  const reader = response.body.getReader();
  let chunk = new Uint8Array(0), at = 0, received = 0;
  const next = async () => {
    const { done, value } = await reader.read();
    if (done) throw new Error(`${name}.safetensors ends early`);
    received += value.length;
    if (total) onProgress?.(received, Math.max(total, received));
    chunk = value;
    at = 0;
  };
  const take = async (count, use) => {
    while (count > 0) {
      if (at === chunk.length) await next();
      const n = Math.min(count, chunk.length - at);
      use(chunk.subarray(at, at + n));
      at += n;
      count -= n;
    }
  };
  const gather = async (count) => {
    const bytes = new Uint8Array(count);
    let filled = 0;
    await take(count, (piece) => { bytes.set(piece, filled); filled += piece.length; });
    return bytes;
  };
  try {
    const lengthBytes = await gather(8);
    const length = Number(new DataView(lengthBytes.buffer).getBigUint64(0, true));
    if (length > HEADER_LIMIT) throw new Error(`${name}.safetensors declares a ${length}-byte header`);
    const header = JSON.parse(new TextDecoder().decode(await gather(length)));
    for (const weight of targets.keys())
      if (!(weight in header) || weight === '__metadata__') throw new Error(`${name}.safetensors has no ${weight}`);
    const entries = Object.entries(header).filter(([key]) => key !== '__metadata__')
      .sort(([, a], [, b]) => a.data_offsets[0] - b.data_offsets[0]);
    total = 8 + length;
    for (const [, info] of entries) total = Math.max(total, 8 + length + info.data_offsets[1]);
    onProgress?.(received, Math.max(total, received));
    const errors = [];
    let position = 0;
    for (const [key, info] of entries) {
      const [begin, end] = info.data_offsets;
      if (!(info.dtype in DTYPE_BYTES))
        throw new Error(`Unsupported safetensors dtype ${info.dtype} for ${key}`);
      if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || end < begin ||
          (end - begin) % DTYPE_BYTES[info.dtype])
        throw new Error(`${name}.safetensors gives ${key} the bytes [${begin}, ${end}), not whole elements`);
      if (begin !== position) throw new Error(`${name}.safetensors leaves a gap before ${key}`);
      position = end;
      const target = targets.get(key);
      if (!target) {
        await take(end - begin, () => {});
        continue;
      }
      if (target.storage ? info.dtype !== NARROW[target.storage]?.dtype : !['F32', 'F16'].includes(info.dtype))
        throw new Error(`${key} is ${info.dtype}, but its buffer holds ${target.storage ?? 'float32'}`);
      const widen = !target.storage && info.dtype === 'F16';
      // A manifest from before element counts pads an f16 or bf16 tensor to a
      // word; it holds no u8 or u4, whose length the byte count cannot give.
      if (target.storage && target.elements === undefined && NARROW[target.storage].bits < 16)
        throw new Error(`${key} holds ${target.storage} codes, but the manifest gives no element count`);
      const counted = target.storage && target.elements !== undefined;
      const bytes = widen ? 2 * (end - begin) : counted || !target.storage ? end - begin
        : Math.ceil((end - begin) / 4) * 4;
      const expected = counted ? Math.ceil(target.elements * NARROW[target.storage].bits / 8) : target.buffer.size;
      if (bytes !== expected)
        throw new Error(`${key} holds ${bytes} bytes for a buffer of ${expected}`);
      const writer = new TensorWriter(device, target.buffer, widen, errors);
      await take(end - begin, (piece) => writer.write(piece));
      writer.end();
    }
    const failed = (await Promise.all(errors)).find(Boolean);
    if (failed) throw new Error(`Uploading ${name}'s weights failed: ${failed.message}`);
  } finally {
    reader.cancel().catch(() => {});
  }
}

// <name>.json, the kernel's metadata, for requestDevice() before loading
// several kernels on one device.
export async function loadMeta(name, base = location.href) {
  return (await fetchFile(new URL(name + '.json', base).href)).json();
}

// Scratch storage that several kernels on one device can share: each kernel
// packs its scratch buffers into the same few large buffers at aligned
// offsets, so the pool holds the largest kernel's scratch instead of the sum.
// Kernels that share it must not run at the same time; a page that awaits
// each run() before the next is fine. Pass the result as loadKernel's
// scratch option, with the same meta object.
export function createScratch(device, metas) {
  const capacity = Math.min(device.limits.maxBufferSize, 2 ** 31);
  const align = device.limits.minStorageBufferOffsetAlignment;
  const sizes = [], layouts = new Map();
  for (const meta of metas) {
    const used = [], layout = new Map();
    const scratch = meta.buffers.map((b, i) => [b.bytes, i]).filter(([, i]) => meta.buffers[i].role === 'scratch');
    for (const [bytes, i] of scratch.sort(([a], [b]) => b - a)) {
      let bin = used.findIndex((u) => Math.ceil(u / align) * align + bytes <= capacity);
      if (bin < 0) bin = used.push(0) - 1;
      const offset = Math.ceil(used[bin] / align) * align;
      used[bin] = offset + bytes;
      layout.set(i, { bin, offset, size: bytes });
    }
    used.forEach((u, bin) => { sizes[bin] = Math.max(sizes[bin] ?? 0, u); });
    layouts.set(meta, layout);
  }
  const bins = sizes.map((size) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE }));
  return { bins, layouts };
}

// Loads <name>.json (unless options.meta has it) and <name>.safetensors
// relative to the page (or to options.base) and prepares every pipeline and
// buffer.
export async function loadKernel(name, { device, meta, scratch, base = location.href, onProgress } = {}) {
  const url = (suffix) => new URL(name + suffix, base).href;
  meta ??= await loadMeta(name, base);
  const shared = scratch?.layouts.get(meta);
  if (scratch && !shared) throw new Error(`createScratch() was not given the meta that ${name} loads with.`);
  device ??= await requestDevice([meta]);

  // Popped before anything awaits, and also when preparing throws, so no
  // other work on the device runs inside these scopes.
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  let bindings, prepared, readback, failure;
  try {
    const copied = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const usage = { input: copied, output: copied, state: copied, scratch: GPUBufferUsage.STORAGE };
    bindings = meta.buffers.map((b, i) => {
      const slot = shared?.get(i);
      return slot ? { buffer: scratch.bins[slot.bin], offset: slot.offset, size: slot.size }
                  : { buffer: device.createBuffer({ size: b.bytes, usage: usage[b.role] }) };
    });
    prepared = meta.launches.map((launch) => {
      // A dispatch may not read and write one buffer, even different ranges of
      // it, but it may write it twice: ranges of a shared scratch buffer bind
      // as read-write, and their shader declarations say so.
      const writable = launch.buffers.map((buffer, b) =>
        b + 1 === launch.buffers.length || 'offset' in bindings[buffer]);
      let code = launch.wgsl;
      writable.forEach((w, b) => {
        if (w) code = code.replace(`@binding(${b}) var<storage, read>`, `@binding(${b}) var<storage, read_write>`);
      });
      const layout = device.createBindGroupLayout({
        entries: launch.buffers.map((_, b) => ({
          binding: b, visibility: GPUShaderStage.COMPUTE,
          buffer: { type: writable[b] ? 'storage' : 'read-only-storage' },
        })),
      });
      return {
        launch,
        pipeline: {
          layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
          compute: { module: device.createShaderModule({ code }), entryPoint: launch.entry },
        },
        bindGroup: device.createBindGroup({
          layout, entries: launch.buffers.map((buffer, b) => ({ binding: b, resource: bindings[buffer] })),
        }),
      };
    });
    readback = device.createBuffer({ size: meta.buffers[meta.output.buffer].bytes,
                                     usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  } catch (error) {
    failure = error;
  }
  const [outOfMemory, validation] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
  if (failure) throw failure;
  for (const [scope, error] of [['out-of-memory', outOfMemory], ['validation', validation]])
    if (error) throw new Error(`Preparing ${name} failed (${scope}): ${error.message}`);
  const targets = new Map(meta.buffers.flatMap((b, i) =>
    b.weight ? [[b.weight, { buffer: bindings[i].buffer, storage: b.storage, elements: b.elements }]] : []));
  await streamWeights(url('.safetensors'), name, device, targets, onProgress);

  const buffers = bindings.map((b) => b.buffer);
  const perDimension = device.limits.maxComputeWorkgroupsPerDimension;
  const stages = await Promise.all(prepared.map(async ({ launch, pipeline, bindGroup }) => {
    const x = Math.min(launch.workgroups, perDimension);
    return { pipeline: await device.createComputePipelineAsync(pipeline), bindGroup, x,
             y: Math.ceil(launch.workgroups / x) };
  }));
  const output = meta.output;
  const count = output.shape.reduce((a, b) => a * b, 1);
  return {
    device,
    inputs: meta.inputs,
    output,
    // A program's state: each has a buffer, its new value's buffer and a shape.
    state: meta.state ?? [],
    // values: input name -> Float32Array of that input's element count.
    // Resolves to the output; a program's state then holds its new values.
    async run(values) {
      for (const [input, array] of Object.entries(values)) {
        const spec = meta.inputs[input];
        if (!spec) throw new Error(`${name} has no input named ${input}`);
        const length = spec.shape.reduce((a, b) => a * b, 1);
        if (array.length !== length)
          throw new Error(`${name} input ${input} has shape [${spec.shape}], ${length} values, but got ${array.length}`);
      }
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('internal');
      for (const [input, array] of Object.entries(values))
        device.queue.writeBuffer(buffers[meta.inputs[input].buffer], 0, array);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (const stage of stages) {
        pass.setPipeline(stage.pipeline);
        pass.setBindGroup(0, stage.bindGroup);
        pass.dispatchWorkgroups(stage.x, stage.y);
      }
      pass.end();
      encoder.copyBufferToBuffer(buffers[output.buffer], 0, readback, 0, readback.size);
      for (const state of meta.state ?? [])
        encoder.copyBufferToBuffer(buffers[state.next], 0, buffers[state.buffer], 0, meta.buffers[state.buffer].bytes);
      device.queue.submit([encoder.finish()]);
      const errors = await Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()]);
      const error = errors.find(Boolean);
      if (error) throw new Error(`Running ${name} failed: ${error.message}`);
      await readback.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(readback.getMappedRange(0, count * 4).slice(0));
      readback.unmap();
      return result;
    },
  };
}
