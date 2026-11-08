// Runs a kernel that intellect's export_webgpu() wrote, in a browser with
// WebGPU. <name>.json lists the kernel's buffers, its stages with each stage's
// WGSL module, and its named inputs; <name>.safetensors holds the other
// inputs' values, float16 where that kept them exact enough.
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

async function fetchChecked(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot load ${url}: HTTP ${response.status}`);
  return response;
}

async function download(url, onProgress) {
  const response = await fetchChecked(url);
  const total = Number(response.headers.get('Content-Length')) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const bytes = new Uint8Array(total);
  const reader = response.body.getReader();
  for (let received = 0; ;) {
    const { done, value } = await reader.read();
    if (done) return bytes;
    bytes.set(value, received);
    received += value.length;
    onProgress?.(received, total);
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

function readSafetensors(bytes) {
  const length = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length)));
  const data = 8 + length;
  const tensors = new Map();
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const [begin, end] = info.data_offsets;
    const at = bytes.byteOffset + data + begin;
    // A view when aligned, so a 1.7 GB file is not held twice.
    const view = (Type) => at % Type.BYTES_PER_ELEMENT === 0
      ? new Type(bytes.buffer, at, (end - begin) / Type.BYTES_PER_ELEMENT)
      : new Type(bytes.slice(data + begin, data + end).buffer);
    if (info.dtype === 'F16') tensors.set(name, () => widenHalf(view(Uint16Array)));
    else if (info.dtype === 'F32') tensors.set(name, () => view(Float32Array));
    else throw new Error(`Unsupported safetensors dtype ${info.dtype} for ${name}`);
  }
  return tensors;
}

// <name>.json, the kernel's metadata, for requestDevice() before loading
// several kernels on one device.
export async function loadMeta(name, base = location.href) {
  return (await fetchChecked(new URL(name + '.json', base).href)).json();
}

// Loads <name>.json (unless options.meta has it) and <name>.safetensors
// relative to the page (or to options.base) and prepares every pipeline and
// buffer.
export async function loadKernel(name, { device, meta, base = location.href, onProgress } = {}) {
  const url = (suffix) => new URL(name + suffix, base).href;
  meta ??= await loadMeta(name, base);
  device ??= await requestDevice([meta]);
  const weights = readSafetensors(await download(url('.safetensors'), onProgress));

  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  const usage = { input: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, scratch: GPUBufferUsage.STORAGE,
                  output: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC };
  const buffers = meta.buffers.map((b) => device.createBuffer({ size: b.bytes, usage: usage[b.role] }));
  for (const [i, b] of meta.buffers.entries()) {
    if (!b.weight) continue;
    const values = weights.get(b.weight);
    if (!values) throw new Error(`${name}.safetensors has no ${b.weight}`);
    device.queue.writeBuffer(buffers[i], 0, values());
  }
  const perDimension = device.limits.maxComputeWorkgroupsPerDimension;
  const stages = await Promise.all(meta.launches.map(async (launch) => {
    const layout = device.createBindGroupLayout({
      entries: launch.buffers.map((_, b) => ({
        binding: b, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: b + 1 === launch.buffers.length ? 'storage' : 'read-only-storage' },
      })),
    });
    const pipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: device.createShaderModule({ code: launch.wgsl }), entryPoint: launch.entry },
    });
    const bindGroup = device.createBindGroup({
      layout, entries: launch.buffers.map((buffer, b) => ({ binding: b, resource: { buffer: buffers[buffer] } })),
    });
    const x = Math.min(launch.workgroups, perDimension);
    return { pipeline, bindGroup, x, y: Math.ceil(launch.workgroups / x) };
  }));
  const output = meta.output;
  const readback = device.createBuffer({ size: meta.buffers[output.buffer].bytes,
                                         usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  for (const scope of ['out-of-memory', 'validation']) {
    const error = await device.popErrorScope();
    if (error) throw new Error(`Preparing ${name} failed (${scope}): ${error.message}`);
  }

  const count = output.shape.reduce((a, b) => a * b, 1);
  return {
    device,
    inputs: meta.inputs,
    output,
    // values: input name -> Float32Array of that input's element count.
    async run(values) {
      for (const [input, array] of Object.entries(values)) {
        const spec = meta.inputs[input];
        if (!spec) throw new Error(`${name} has no input named ${input}`);
        device.queue.writeBuffer(buffers[spec.buffer], 0, array);
      }
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (const stage of stages) {
        pass.setPipeline(stage.pipeline);
        pass.setBindGroup(0, stage.bindGroup);
        pass.dispatchWorkgroups(stage.x, stage.y);
      }
      pass.end();
      encoder.copyBufferToBuffer(buffers[output.buffer], 0, readback, 0, readback.size);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(readback.getMappedRange(0, count * 4).slice(0));
      readback.unmap();
      return result;
    },
  };
}
