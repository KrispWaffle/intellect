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


def floats(values):
    return ", ".join(f"{float(v)!r}f" for v in values)


PROGRAM = f"""
#include "intellect.hpp"

int main() {{
  const auto out = webgpu_export_directory();
  auto x = tensor({{4, 8}}, std::vector<float>(32));
  auto w = tensor({{8, 16}}, {{{floats(v for row in W for v in row)}}});
  auto b = tensor({{16}}, {{{floats(B)}}});
  auto y = matmul(x, w) + b;
  export_webgpu(generate(y - max(y, {{1}}, true), {{genType::WGSL, "rows"}}), out, {{{{"x", x}}}});
  auto state = tensor({{16}}, {{{floats(STATE)}}});
  auto step = tensor({{16}}, std::vector<float>(16));
  export_webgpu("counter", state * tensor(3.0f), {{{{state, state + step}}}}, out, {{{{"step", step}}}});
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
        outputs[name].push(Array.from(await kernel.run(arrays)));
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
        rows.append([float(v - max(row)) for row in y for v in row])
    counter, state = [], list(STATE)
    for step in STEP_RUNS:
        counter.append([3 * s for s in state])
        state = [s + d for s, d in zip(state, step)]
    return {"rows": rows, "counter": counter}


def verdict(report, reference):
    assert report is not None, "the page never reported"
    assert "error" not in report, report.get("error")
    adapter = report["adapter"]
    if adapter is None:
        raise Unavailable("Chromium found no WebGPU adapter")
    assert report["outputs"] == reference, f"the page computed {report['outputs']}, expected {reference}"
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

    rows = json.loads((out / "rows.json").read_text(encoding="utf-8"))
    assert len(rows["launches"]) > 1 and "scratch" in [b["role"] for b in rows["buffers"]], \
        "rows runs several stages through scratch"
    header = (out / "rows.safetensors").read_bytes()
    dtypes = {name: info["dtype"] for name, info in
              json.loads(header[8:8 + int.from_bytes(header[:8], "little")]).items()}
    assert sorted(dtypes.values()) == ["F16", "F32"], f"W is float16 and B float32: {dtypes}"
    assert json.loads((out / "counter.json").read_text(encoding="utf-8"))["state"], "counter keeps state"

    reference = expected()
    (out / "index.html").write_text(PAGE, encoding="utf-8")
    (out / "silent.html").write_text("<!doctype html><title>reports nothing</title>\n", encoding="utf-8")
    (out / "runs.json").write_text(json.dumps({"rows": [{"x": sum(x, [])} for x in X_RUNS],
                                               "counter": [{"step": step} for step in STEP_RUNS]}),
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

        wrong = copy.deepcopy(reference)
        bits = struct.unpack("<I", struct.pack("<f", wrong["rows"][1][3]))[0]
        wrong["rows"][1][3] = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
        try:
            verdict(report, wrong)
            raise SystemExit("a one-ulp difference passed")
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
