"""Run pages that `intellect export` wrote in headless Chromium on the GPU and
compare their outputs with a reference computed here. Needs a Chromium binary
(--chromium, from INTELLECT_CHROMIUM) and a WebGPU GPU adapter; the page
reports through a POST to the test's own server, so no browser driver is
needed."""
import argparse
import copy
from fractions import Fraction
import http.server
import json
import math
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import threading

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")

X_RUNS = [[[((i * 8 + k + 3 * run) % 9 - 4) / 4 for k in range(8)] for i in range(4)] for run in range(2)]
W = [[(k * 16 + j) % 7 - 3 for j in range(16)] for k in range(8)]
NOT_FLOAT16 = -2049.0
B = [NOT_FLOAT16 if j == 5 else (j - 8) / 16 for j in range(16)]
STATE = [float(j - 5) for j in range(16)]
STEP_RUNS = [[float(j % 4 + 1 + run) for j in range(16)] for run in range(2)]
ODD_BF16 = [0x3F80, 0xC040, 0x3E20, 0x4049, 0xBF00]
ODD_X = [1.0, 2.0, -4.0, 0.5, 3.0]
ODD_U4 = [(5 * i + 3) % 16 for i in range(17)]
ODD_U4_BYTES = [ODD_U4[i] | (ODD_U4[i + 1] << 4 if i + 1 < len(ODD_U4) else 0) for i in range(0, len(ODD_U4), 2)]
E2M1_BYTES = [c | (c + 1) << 4 for c in range(0, 16, 2)]
# Tied zeros in a row long enough for a workgroup tree, which must keep the later one.
TIES = [[-0.0, 0.0] + [1.0] * 98, [-0.0 if k == 2 else 0.0 if k == 65 else 1.0 for k in range(100)]]
EXPONENT_MANTISSA_BITS = {"f16": (5, 10), "bf16": (8, 7), "e2m1": (2, 1), "e4m3": (4, 3)}


def floats(values):
    return ", ".join(f"{float(v)!r}f" for v in values)


def float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def widened_bits(code, storage):
    if storage == "e8m0":
        return 0x7FC00000 if code == 255 else float_bits(math.ldexp(1, code - 127))
    exponent_bits, mantissa_bits = EXPONENT_MANTISSA_BITS[storage]
    bias = (1 << (exponent_bits - 1)) - 1
    sign, exponent = code >> (exponent_bits + mantissa_bits), (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    if storage == "e4m3" and code & 0x7F == 0x7F:
        return sign << 31 | 0x7FF00000
    if storage in ("f16", "bf16") and exponent == (1 << exponent_bits) - 1:
        return sign << 31 | 0x7F800000 | mantissa << (23 - mantissa_bits)
    magnitude = (math.ldexp(mantissa, 1 - bias - mantissa_bits) if exponent == 0
                 else math.ldexp(mantissa + (1 << mantissa_bits), exponent - bias - mantissa_bits))
    return float_bits(-magnitude if sign else magnitude)


PROGRAM = f"""
#include "intellect.hpp"
#include <numeric>

int main() {{
  const auto out = export_directory();
  auto x = tensor({{4, 8}}, std::vector<float>(32));
  auto w = tensor({{8, 16}}, {{{floats(v for row in W for v in row)}}});
  auto b = tensor({{16}}, {{{floats(B)}}});
  auto y = matmul(x, w) + b;
  export_webgpu(generate(y - max(y, {{1}}, true), {{genType::WGSL, "rows"}}), out, {{{{"x", x}}}});
  auto state = tensor({{16}}, {{{floats(STATE)}}});
  auto step = tensor({{16}}, std::vector<float>(16));
  export_webgpu("counter", state * tensor(3.0f), {{{{state, state + step}}}}, out, {{{{"step", step}}}});
  std::vector<std::uint16_t> patterns(65536);
  std::iota(patterns.begin(), patterns.end(), std::uint16_t(0));
  export_webgpu(generate(tensor({{65536}}, StorageType::F16, patterns), {{genType::WGSL, "f16_copy"}}), out);
  export_webgpu(generate(tensor({{65536}}, StorageType::BF16, patterns), {{genType::WGSL, "bf16_copy"}}), out);
  std::vector<std::uint16_t> pairs;
  for (const auto h : patterns) pairs.insert(pairs.end(), {{std::uint16_t(0xFC00), h}});
  auto shared = tensor({{65536, 1, 2}}, StorageType::F16, pairs);
  export_webgpu(generate(max(expand(shared, {{65536, 4, 2}}), {{2}}), {{genType::WGSL, "f16_shared"}}), out);
  auto odd = tensor({{5}}, StorageType::BF16, {{{", ".join(map(str, ODD_BF16))}}});
  auto odd_x = tensor({{5}}, std::vector<float>(5));
  export_webgpu(generate(odd * odd_x, {{genType::WGSL, "odd_bf16"}}), out, {{{{"x", odd_x}}}});
  std::vector<std::uint8_t> bytes(256);
  std::iota(bytes.begin(), bytes.end(), std::uint8_t(0));
  export_webgpu(generate(packed({{256}}, StorageType::U8, bytes), {{genType::WGSL, "u8_copy"}}), out);
  auto odd_u4 = packed({{{len(ODD_U4)}}}, StorageType::U4, {{{", ".join(map(str, ODD_U4_BYTES))}}});
  export_webgpu(generate(odd_u4, {{genType::WGSL, "u4_odd"}}), out);
  auto e2m1 = packed({{16}}, StorageType::E2M1, {{{", ".join(map(str, E2M1_BYTES))}}});
  export_webgpu(generate(e2m1, {{genType::WGSL, "e2m1_copy"}}), out);
  export_webgpu(generate(packed({{256}}, StorageType::E4M3, bytes), {{genType::WGSL, "e4m3_copy"}}), out);
  export_webgpu(generate(packed({{256}}, StorageType::E8M0, bytes), {{genType::WGSL, "e8m0_copy"}}), out);
  auto ties = tensor({{2, 100}}, std::vector<float>(200));
  export_webgpu(generate(min(ties, {{1}}), {{genType::WGSL, "min_ties"}}), out, {{{{"x", ties}}}});
}}
"""

PAGE = """<!doctype html>
<script type="module">
import { createScratch, fetchFile, loadKernel, loadMeta, requestDevice } from './intellect-webgpu.js';
const send = (report) => fetch('/report', { method: 'POST', body: JSON.stringify(report) });
try {
  // Chromium's first adapter request after it starts can come back empty.
  let adapter = null;
  for (let attempt = 0; attempt < 20 && !adapter; attempt++) {
    adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) await new Promise((resolve) => setTimeout(resolve, 250));
  }
  if (!adapter) {
    await send({ adapter: null });
  } else {
    const runs = await (await fetchFile('runs.json')).json();
    const names = Object.keys(runs);
    const metas = await Promise.all(names.map((name) => loadMeta(name)));
    const device = await requestDevice(metas);
    const scratch = createScratch(device, metas);
    const outputs = {};
    for (const [i, name] of names.entries()) {
      const kernel = await loadKernel(name, { device, meta: metas[i], scratch });
      outputs[name] = [];
      for (const values of runs[name]) {
        const arrays = Object.fromEntries(Object.entries(values).map(([input, v]) => [input, new Float32Array(v)]));
        // Bits, since JSON has no NaN, infinity or -0.
        outputs[name].push(Array.from(new Uint32Array((await kernel.run(arrays)).buffer)));
      }
    }
    const missing = structuredClone(metas[0]);
    missing.buffers.find((b) => b.weight).weight = 'missing';
    const failedLoad = await loadKernel(names[0], { device, meta: missing })
      .then(() => 'loaded', (error) => error.message);
    // With no error scope left on the device, popErrorScope() rejects.
    const leftScope = await device.popErrorScope().then(() => true, () => false);
    const { vendor, architecture, description, isFallbackAdapter } = device.adapterInfo;
    await send({ adapter: { vendor, architecture, description, isFallbackAdapter }, outputs, failedLoad, leftScope });
  }
} catch (error) {
  await send({ error: String(error?.stack ?? error) });
}
</script>
"""

# Without these, Chromium on Linux gives WebGPU only SwiftShader or no adapter.
GPU_FLAGS = (["--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface"]
             if sys.platform.startswith("linux") else [])


class Unavailable(Exception):
    pass


def expected():
    rows = []
    for x in X_RUNS:
        y = [[sum(Fraction(x[i][k]) * W[k][j] for k in range(8)) + Fraction(B[j]) for j in range(16)]
             for i in range(4)]
        rows.append([float_bits(float(v - max(row))) for row in y for v in row])
    counter, state = [], list(STATE)
    for step in STEP_RUNS:
        counter.append([float_bits(3 * s) for s in state])
        state = [s + d for s, d in zip(state, step)]
    odd = [float_bits(struct.unpack("<f", struct.pack("<I", widened_bits(h, "bf16")))[0] * x)
           for h, x in zip(ODD_BF16, ODD_X)]
    ties = []
    for row in TIES:
        least = row[0]
        for v in row[1:]:
            least = least if least < v else v
        ties.append(float_bits(least))
    return {"rows": rows, "counter": counter,
            "f16_copy": [[widened_bits(h, "f16") for h in range(65536)]],
            "bf16_copy": [[widened_bits(h, "bf16") for h in range(65536)]],
            "f16_shared": [[widened_bits(h, "f16") for h in range(65536) for _ in range(4)]],
            "odd_bf16": [odd],
            "u8_copy": [[float_bits(c) for c in range(256)]],
            "u4_odd": [[float_bits(c) for c in ODD_U4]],
            "e2m1_copy": [[widened_bits(c, "e2m1") for c in range(16)]],
            "e4m3_copy": [[widened_bits(c, "e4m3") for c in range(256)]],
            "e8m0_copy": [[widened_bits(c, "e8m0") for c in range(256)]],
            "min_ties": [ties]}


def differences(outputs, reference):
    found = []
    for name, runs in reference.items():
        got_runs = outputs.get(name)
        if got_runs is None or len(got_runs) != len(runs):
            found.append(f"{name}: {None if got_runs is None else len(got_runs)} runs, expected {len(runs)}")
            continue
        for run, (got, want) in enumerate(zip(got_runs, runs)):
            if len(got) != len(want):
                found.append(f"{name} run {run}: {len(got)} outputs, expected {len(want)}")
                continue
            found += [f"{name} run {run} element {i:#06x}: {g:#010x}, expected {w:#010x}"
                      for i, (g, w) in enumerate(zip(got, want)) if g != w]
    if set(outputs) != set(reference):
        found.append(f"kernels {sorted(outputs)}, expected {sorted(reference)}")
    return found


def verdict(report, reference):
    assert report is not None, "the page never reported"
    assert "error" not in report, report.get("error")
    adapter = report["adapter"]
    if adapter is None:
        raise Unavailable("Chromium found no WebGPU adapter")
    wrong = differences(report["outputs"], reference)
    assert not wrong, f"{len(wrong)} outputs differ: " + "; ".join(wrong[:20])
    assert "has no missing" in report["failedLoad"], f"a load without its weight gave {report['failedLoad']!r}"
    assert not report["leftScope"], "a failed load left an error scope on the device"
    if adapter.get("isFallbackAdapter") is not False:
        raise Unavailable(f"Chromium ran the page on the software adapter {adapter}")


class Server(http.server.ThreadingHTTPServer):
    def __init__(self, directory):
        self.reports = queue.Queue()
        server = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(directory), **kwargs)

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(204)
                self.end_headers()
                server.reports.put(json.loads(body))

            def log_message(self, *args):
                pass

        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def url(self, page):
        return f"http://127.0.0.1:{self.server_address[1]}/{page}"


def browse(chromium, url, flags, seconds, server, log):
    # --no-sandbox: Ubuntu's AppArmor blocks the sandbox's user namespaces.
    with open(log, "w", encoding="utf-8") as stderr:
        process = subprocess.Popen([chromium, "--headless=new", "--no-sandbox", "--enable-unsafe-webgpu",
                                    f"--user-data-dir={log.with_suffix('.profile')}", *flags, url],
                                   stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            return server.reports.get(timeout=seconds)
        except queue.Empty:
            return None
        finally:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--chromium", default="")
    parser.add_argument("--require", action="store_true")
    args = parser.parse_args()

    def unavailable(why):
        print(why, file=sys.stderr)
        sys.exit(1 if args.require else 77)

    if not args.chromium or not Path(args.chromium).is_file():
        unavailable("INTELLECT_CHROMIUM names no Chromium binary")
    shutil.rmtree(args.scratch, ignore_errors=True)
    args.scratch.mkdir(parents=True)
    program = args.scratch / "pages.cpp"
    program.write_text(PROGRAM, encoding="utf-8")
    out = args.scratch / "out"
    exported = subprocess.run([args.cli, "--config", args.config, "--cache-dir", str(args.scratch / "cache"),
                               "export", str(program), "-o", str(out)],
                              capture_output=True, text=True, timeout=600)
    assert exported.returncode == 0, (exported.stdout, exported.stderr)

    shared = json.loads((out / "f16_shared.json").read_text(encoding="utf-8"))
    wgsl = shared["launches"][0]["wgsl"]
    terms = wgsl.find("workgroupBarrier();", wgsl.find("workgroupBarrier();") + 1)
    assert terms > 0 and "_tile0[" in wgsl[terms:], "f16_shared reads its patterns from workgroup memory"
    ties = json.loads((out / "min_ties.json").read_text(encoding="utf-8"))
    assert "workgroupBarrier();" in ties["launches"][0]["wgsl"], "min_ties runs as a workgroup tree"
    rows = json.loads((out / "rows.json").read_text(encoding="utf-8"))
    assert len(rows["launches"]) > 1 and "scratch" in [b["role"] for b in rows["buffers"]], \
        "rows runs several stages through scratch"
    header = (out / "rows.safetensors").read_bytes()
    dtypes = {name: info["dtype"] for name, info in
              json.loads(header[8:8 + int.from_bytes(header[:8], "little")]).items()}
    assert sorted(dtypes.values()) == ["F16", "F32"], f"W is float16 and B float32: {dtypes}"
    assert json.loads((out / "counter.json").read_text(encoding="utf-8"))["state"], "counter keeps state"
    for name, storage, dtype, count, size in [("f16_copy", "f16", "F16", 65536, 131072),
                                              ("bf16_copy", "bf16", "BF16", 65536, 131072),
                                              ("odd_bf16", "bf16", "BF16", 5, 10), ("u8_copy", "u8", "U8", 256, 256),
                                              ("u4_odd", "u4", "U8", len(ODD_U4), len(ODD_U4_BYTES)),
                                              ("e2m1_copy", "e2m1", "U8", 16, 8), ("e4m3_copy", "e4m3", "U8", 256, 256),
                                              ("e8m0_copy", "e8m0", "U8", 256, 256)]:
        meta = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        narrow = [b for b in meta["buffers"] if b.get("storage")]
        assert [(b["storage"], b["bytes"], b["elements"]) for b in narrow] == [(storage, (size + 3) // 4 * 4, count)], \
            f"{name} has one {storage} buffer of {size} bytes, padded to a word: {meta['buffers']}"
        data = (out / f"{name}.safetensors").read_bytes()
        info = json.loads(data[8:8 + int.from_bytes(data[:8], "little")])[narrow[0]["weight"]]
        assert info["dtype"] == dtype and info["data_offsets"][1] - info["data_offsets"][0] == size, \
            f"{name} stores its {storage} weight as {dtype}: {info}"

    reference = expected()
    (out / "index.html").write_text(PAGE, encoding="utf-8")
    (out / "silent.html").write_text("<!doctype html><title>reports nothing</title>\n", encoding="utf-8")
    (out / "runs.json").write_text(json.dumps({"rows": [{"x": sum(x, [])} for x in X_RUNS],
                                               "counter": [{"step": step} for step in STEP_RUNS],
                                               "f16_copy": [{}], "bf16_copy": [{}], "f16_shared": [{}],
                                               "odd_bf16": [{"x": ODD_X}], "u8_copy": [{}], "u4_odd": [{}],
                                               "e2m1_copy": [{}], "e4m3_copy": [{}], "e8m0_copy": [{}],
                                               "min_ties": [{"x": sum(TIES, [])}]}),
                                   encoding="utf-8")
    server = Server(out)
    try:
        report = browse(args.chromium, server.url("index.html"), GPU_FLAGS, 120, server,
                        args.scratch / "gpu.log")
        try:
            verdict(report, reference)
        except Unavailable as error:
            unavailable(str(error))
        print(f"the page matched on {report['adapter']}")

        for name, run, element in [("rows", 1, 3), ("f16_copy", 0, 0x7C01), ("bf16_copy", 0, 0x0001),
                                   ("f16_shared", 0, 4 * 0x0001), ("u4_odd", 0, len(ODD_U4) - 1), ("e2m1_copy", 0, 8),
                                   ("e4m3_copy", 0, 0xFF), ("e8m0_copy", 0, 0)]:
            wrong = copy.deepcopy(reference)
            wrong[name][run][element] += 1
            try:
                verdict(report, wrong)
                raise SystemExit(f"a one-ulp difference in {name} passed")
            except AssertionError:
                pass
        wrong = copy.deepcopy(reference)
        wrong["min_ties"][0][0] ^= 0x80000000
        try:
            verdict(report, wrong)
            raise SystemExit("-0 in place of +0 in min_ties passed")
        except AssertionError:
            pass

        software = browse(args.chromium, server.url("index.html"), ["--use-webgpu-adapter=swiftshader"], 120, server,
                          args.scratch / "software.log")
        try:
            verdict(software, reference)
            raise SystemExit("a page on the software adapter passed")
        except Unavailable as error:
            assert "software adapter" in str(error), error

        silent = browse(args.chromium, server.url("silent.html"), [], 5, server, args.scratch / "silent.log")
        try:
            verdict(silent, reference)
            raise SystemExit("a page that never reported passed")
        except AssertionError as error:
            assert "never reported" in str(error), error
    finally:
        server.shutdown()
    print("browser checks passed")


if __name__ == "__main__":
    main()
