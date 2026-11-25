const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const runtime = process.argv[2] || path.join(__dirname, '../../src/backends/webgpu/intellect-webgpu.js');
globalThis.GPUBufferUsage = { STORAGE: 0x80, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 1 };
globalThis.GPUShaderStage = { COMPUTE: 4 };

function safetensors(tensors) {
  const header = {}, data = [];
  let offset = 0;
  for (const [name, dtype, bytes] of tensors) {
    header[name] = { dtype, shape: [bytes.length / (dtype === 'F32' ? 4 : 2)], data_offsets: [offset, offset + bytes.length] };
    offset += bytes.length;
    data.push(bytes);
  }
  const text = new TextEncoder().encode(JSON.stringify(header));
  const length = Math.ceil(text.length / 8) * 8;
  const file = new Uint8Array(8 + length + offset).fill(0x20, 8, 8 + length);
  new DataView(file.buffer).setBigUint64(0, BigInt(length), true);
  file.set(text, 8);
  let at = 8 + length;
  for (const bytes of data) { file.set(bytes, at); at += bytes.length; }
  return file;
}

function noise(count, seed) {
  const bytes = new Uint8Array(count);
  for (let i = 0, x = seed; i < count; i++) bytes[i] = (x = (Math.imul(x, 1103515245) + 12345) >>> 0) >>> 24;
  return bytes;
}

// intellect-webgpu.js's staging array, which a weight's bytes fill before
// each write.
const STAGING = 1 << 23;
let written = 0;

function serve(file, piece, length = String(file.length)) {
  written = 0;
  globalThis.fetch = async () => ({
    ok: true,
    headers: { get: (key) => (key === 'Content-Length' ? length : null) },
    body: {
      getReader() {
        let at = 0;
        return {
          async read() {
            assert(at - written <= STAGING + (1 << 16) + piece, `${at} bytes were read but only ${written} written`);
            if (at >= file.length) return { done: true };
            const value = file.slice(at, at + piece);
            at += piece;
            return { done: false, value };
          },
          async cancel() {},
        };
      },
    },
  });
}

function recordingDevice({ failingWrites = false, throwingWrites = false } = {}) {
  const buffers = [];
  let scopes = 0, wrote = false;
  const device = {
    limits: { maxComputeWorkgroupsPerDimension: 65535 },
    queue: {
      writeBuffer(buffer, offset, data, dataOffset = 0, size = data.byteLength - dataOffset) {
        if (throwingWrites) throw new Error('writeBuffer threw');
        assert(offset % 4 === 0 && size % 4 === 0, `writeBuffer takes whole words, got ${size} bytes at ${offset}`);
        assert(offset + size <= buffer.size, `a write ends at ${offset + size} in a ${buffer.size}-byte buffer`);
        buffer.bytes.set(new Uint8Array(data.buffer, data.byteOffset + dataOffset, size), offset);
        written += size;
        wrote = true;
      },
    },
    createBuffer({ size }) {
      const buffer = { size, bytes: new Uint8Array(size) };
      buffers.push(buffer);
      return buffer;
    },
    pushErrorScope() { scopes++; },
    async popErrorScope() {
      assert(scopes-- > 0, 'every popped error scope was pushed');
      return failingWrites && wrote ? { message: 'out of memory' } : null;
    },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createShaderModule: () => ({}),
    createBindGroup: () => ({}),
    createComputePipelineAsync: async () => ({}),
  };
  return { device, buffers, scopesLeft: () => scopes };
}

async function main() {
  // A data: URL makes the runtime a module whatever Node infers for a .js file.
  const source = Buffer.from(fs.readFileSync(runtime)).toString('base64');
  const { loadKernel } = await import(`data:text/javascript;base64,${source}`);
  const halfBits = (h) => {
    const sign = (h & 0x8000) << 16, exponent = (h >> 10) & 0x1f, fraction = h & 0x3ff;
    if (exponent === 31) return (sign | 0x7f800000 | fraction << 13) >>> 0;
    const magnitude = exponent === 0 ? fraction * 2 ** -24 : (1 + fraction / 1024) * 2 ** (exponent - 15);
    return (sign | new Uint32Array(new Float32Array([magnitude]).buffer)[0]) >>> 0;
  };
  const padded = (bytes, length) => { const out = new Uint8Array(length); out.set(bytes); return out; };

  const f32 = noise(STAGING + 4 * 3, 1);
  const halves = noise(STAGING / 2 + 2, 2);
  const bf16 = noise(2 * 5, 3), f16 = noise(STAGING + 2 * 7, 4), unused = noise(10, 5), nibbles = noise(5, 7);
  const file = safetensors([['big', 'F32', f32], ['unused', 'F16', unused], ['odd', 'BF16', bf16],
                            ['halves', 'F16', halves], ['narrow', 'F16', f16], ['nibbles', 'U8', nibbles]]);
  const widened = new Uint8Array(new Uint32Array(Array.from(new Uint16Array(halves.buffer), halfBits)).buffer);
  const meta = {
    kernel: 'k',
    buffers: [
      { bytes: f32.length, role: 'input', weight: 'big' },
      { bytes: 12, role: 'input', weight: 'odd', storage: 'bf16', elements: 5 },
      { bytes: widened.length, role: 'input', weight: 'halves' },
      { bytes: f16.length + 2, role: 'input', weight: 'narrow', storage: 'f16', elements: f16.length / 2 },
      { bytes: 8, role: 'input', weight: 'nibbles', storage: 'u4', elements: 9 },
      { bytes: 4, role: 'output' },
    ],
    launches: [{ entry: 'k_stage_0', workgroups: 1, buffers: [0, 1, 2, 3, 4, 5], wgsl: '' }],
    inputs: {},
    output: { buffer: 5, shape: [1] },
    limits: {},
  };

  for (const piece of [7, 4093, 1 << 16, file.length]) {
    serve(file, piece);
    const { device, buffers, scopesLeft } = recordingDevice();
    const progress = [];
    await loadKernel('k', { device, meta, base: 'http://x/', onProgress: (received, total) => progress.push([received, total]) });
    const at = (b) => buffers[b].bytes;
    assert.deepEqual(at(0), f32, `${piece}-byte pieces: a float32 weight arrives bit for bit`);
    assert.deepEqual(at(1), padded(bf16, 12), `${piece}-byte pieces: an odd bf16 weight ends padded with zeros`);
    assert.deepEqual(at(2), widened, `${piece}-byte pieces: a float32 weight stored as F16 is widened`);
    assert.deepEqual(at(3), padded(f16, f16.length + 2), `${piece}-byte pieces: an f16 weight keeps its bits`);
    assert.deepEqual(at(4), padded(nibbles, 8), `${piece}-byte pieces: 9 u4 codes keep their 5 bytes, padded`);
    assert.deepEqual(progress.at(-1), [file.length, file.length], `${piece}-byte pieces: progress reaches the file's length`);
    assert.equal(scopesLeft(), 0, `${piece}-byte pieces: no error scope stays pushed`);
  }

  for (const [storage, elements] of [['e2m1', 9], ['e4m3', 5], ['e8m0', 5]]) {
    serve(file, 4093);
    const codes = structuredClone(meta);
    Object.assign(codes.buffers[4], { storage, elements });
    const { device, buffers } = recordingDevice();
    await loadKernel('k', { device, meta: codes, base: 'http://x/' });
    assert.deepEqual(buffers[4].bytes, padded(nibbles, 8), `${elements} ${storage} codes keep their 5 bytes, padded`);
  }

  const uncounted = structuredClone(meta);
  for (const b of uncounted.buffers) if (b.storage !== 'u4') delete b.elements;
  serve(file, 4093);
  const { device: older, buffers: olderBuffers } = recordingDevice();
  await loadKernel('k', { device: older, meta: uncounted, base: 'http://x/' });
  assert.deepEqual(olderBuffers[1].bytes, padded(bf16, 12), 'f16 and bf16 weights without element counts still load');

  serve(file, file.length, null);
  const unsized = [];
  await loadKernel('k', { device: recordingDevice().device, meta, base: 'http://x/',
                          onProgress: (received, total) => unsized.push(total) });
  assert(unsized.length > 0 && unsized.every((total) => total === file.length),
         'without Content-Length, progress counts toward the size the header gives');

  const reversed = file.slice();
  const lengthOf = Number(new DataView(reversed.buffer).getBigUint64(0, true));
  const text = new TextDecoder().decode(reversed.subarray(8, 8 + lengthOf));
  const swapped = text.replace(/"data_offsets":\[0,(\d+)\]/, (_, end) => `"data_offsets":[${end},0]`.padEnd(
    `"data_offsets":[0,${end}]`.length));
  reversed.set(new TextEncoder().encode(swapped), 8);
  const refusals = [
    ['a missing weight', file, { 2: { weight: 'absent' } }, 'k.safetensors has no absent'],
    ['a weight of another storage', file, { 0: { storage: 'bf16' } }, 'big is F32, but its buffer holds bf16'],
    ['a bf16 weight for a float32 buffer', file, { 1: { storage: undefined } }, 'odd is BF16, but its buffer holds float32'],
    ['a weight larger than its buffer', file, { 0: { bytes: f32.length - 4 } }, `big holds ${f32.length} bytes`],
    ['a weight smaller than its buffer', file, { 0: { bytes: f32.length + 4 } }, `big holds ${f32.length} bytes`],
    ['a bf16 weight an element short', file, { 1: { elements: 6 } }, 'odd holds 10 bytes for a buffer of 12'],
    ['a bf16 weight short of a manifest without counts', file, { 1: { elements: undefined, bytes: 16 } },
     'odd holds 12 bytes for a buffer of 16'],
    ['a u4 weight two codes short', file, { 4: { elements: 11 } }, 'nibbles holds 5 bytes for a buffer of 6'],
    ['a u4 weight without an element count', file, { 4: { elements: undefined } },
     'nibbles holds u4 codes, but the manifest gives no element count'],
    ['a U8 weight for a float32 buffer', file, { 4: { storage: undefined } }, 'nibbles is U8, but its buffer holds float32'],
    ['a truncated file', file.slice(0, file.length - 3), {}, 'k.safetensors ends early'],
    ['a reversed byte range', reversed, {}, 'not whole elements'],
    ['a partial element', safetensors([['big', 'F32', noise(6, 6)], ['unused', 'F16', unused], ['odd', 'BF16', bf16],
                                        ['halves', 'F16', halves], ['narrow', 'F16', f16], ['nibbles', 'U8', nibbles]]),
     {}, 'not whole elements'],
    ['an unsupported dtype', safetensors([['big', 'F32', f32], ['unused', 'I8', unused], ['odd', 'BF16', bf16],
                                           ['halves', 'F16', halves], ['narrow', 'F16', f16],
                                           ['nibbles', 'U8', nibbles]]),
     {}, 'Unsupported safetensors dtype I8'],
  ];
  for (const [what, bytes, changes, message, failures] of [
    ...refusals,
    ['a write the device reports failing', file, {}, "Uploading k's weights failed: out of memory", { failingWrites: true }],
    ['a write that throws', file, {}, 'writeBuffer threw', { throwingWrites: true }]]) {
    serve(bytes, 4096);
    const broken = structuredClone(meta);
    for (const [b, change] of Object.entries(changes)) Object.assign(broken.buffers[b], change);
    const { device, scopesLeft } = recordingDevice(failures);
    await assert.rejects(loadKernel('k', { device, meta: broken, base: 'http://x/' }),
                         (error) => error.message.includes(message), `${what} is refused naming it`);
    assert.equal(scopesLeft(), 0, `${what} leaves no error scope pushed`);
  }
  console.log('loader checks passed');
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
