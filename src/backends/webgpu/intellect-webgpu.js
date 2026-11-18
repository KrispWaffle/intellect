// Runs a kernel or program that intellect's export_webgpu() wrote, in a
// browser with WebGPU. <name>.json lists the buffers, the stages with each
// stage's WGSL module, the named inputs and any state; <name>.safetensors
// holds the other inputs' values: f16 and bf16 inputs as they are, which the
// kernels read and widen, and float32 inputs as float16 where that kept them
// exact enough.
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

// Content-Length counts the bytes sent, which a compressing server makes
// fewer than the file's, so the array grows when the file is longer.
async function download(url, onProgress) {
  const response = await fetchFile(url);
  const total = Number(response.headers.get('Content-Length')) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  let bytes = new Uint8Array(total);
  const reader = response.body.getReader();
  for (let received = 0; ;) {
    const { done, value } = await reader.read();
    if (done) return bytes.subarray(0, received);
    if (received + value.length > bytes.length) {
      const grown = new Uint8Array(Math.max(2 * bytes.length, received + value.length));
      grown.set(bytes.subarray(0, received));
      bytes = grown;
    }
    bytes.set(value, received);
    received += value.length;
    onProgress?.(received, Math.max(total, received));
  }
}

let halfTable;
function widenHalf(halves) {
  if (!halfTable) {
    halfTable = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 0x1f, fraction = h & 0x3ff;
      halfTable[h] = exponent === 0 ? sign * fraction * 2 ** -24
        : exponent === 31 ? (fraction ? NaN : sign * Infinity)
        : sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
    }
  }
  const out = new Float32Array(halves.length);
  for (let i = 0; i < halves.length; i++) out[i] = halfTable[halves[i]];
  return out;
}

const NARROW_DTYPES = { f16: 'F16', bf16: 'BF16' };

// Each tensor's loader takes its buffer's storage: an f16 or bf16 buffer gets
// the file's bits as they are, any other buffer float32 values.
function readSafetensors(bytes) {
  const length = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length)));
  const data = 8 + length;
  const tensors = new Map();
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const [begin, end] = info.data_offsets;
    const at = bytes.byteOffset + data + begin;
    const view = (Type) => at % Type.BYTES_PER_ELEMENT === 0
      ? new Type(bytes.buffer, at, (end - begin) / Type.BYTES_PER_ELEMENT)
      : new Type(bytes.slice(data + begin, data + end).buffer);
    if (!['F16', 'BF16', 'F32'].includes(info.dtype))
      throw new Error(`Unsupported safetensors dtype ${info.dtype} for ${name}`);
    tensors.set(name, (storage) => {
      if (storage) {
        if (info.dtype !== NARROW_DTYPES[storage])
          throw new Error(`${name} is ${info.dtype}, but its buffer holds ${storage}`);
        const halves = view(Uint16Array);
        if (halves.length % 2 === 0) return halves;
        // writeBuffer takes whole 4-byte words.
        const padded = new Uint16Array(halves.length + 1);
        padded.set(halves);
        return padded;
      }
      if (info.dtype === 'F16') return widenHalf(view(Uint16Array));
      if (info.dtype === 'F32') return view(Float32Array);
      throw new Error(`${name} is ${info.dtype}, but its buffer holds float32`);
    });
  }
  return tensors;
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
  const weights = readSafetensors(await download(url('.safetensors'), onProgress));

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
    for (const [i, b] of meta.buffers.entries()) {
      if (!b.weight) continue;
      const load = weights.get(b.weight);
      if (!load) throw new Error(`${name}.safetensors has no ${b.weight}`);
      device.queue.writeBuffer(bindings[i].buffer, 0, load(b.storage));
    }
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
