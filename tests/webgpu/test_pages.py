"""Open the WebGPU example pages in headless Chromium with loads that fail,
and check that each page reports the error and keeps its form disabled, and
that it runs the worker.js its folder serves now rather than a cached copy of
an older one. Needs Chromium (--chromium, from INTELLECT_CHROMIUM) but no GPU:
every load fails before the page asks for an adapter."""
import argparse
import http.server
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")

PAGES = ["gpt2_chat", "smollm_chat", "stable_diffusion"]

HARNESS = """<!doctype html>
<body>
<script type="module">
const pages = %s;
const post = (path, body) => fetch(path, { method: 'POST', body: JSON.stringify(body ?? {}) });
async function awaitError(src) {
  const frame = document.createElement('iframe');
  frame.src = src;
  document.body.append(frame);
  let status = null;
  for (let waited = 0; waited < 10000; waited += 100) {
    await new Promise((resolve) => setTimeout(resolve, 100));
    const page = frame.contentDocument;
    status = page?.getElementById('status')?.textContent ?? null;
    if (status?.startsWith('Error')) {
      const enabled = !page.querySelector('[type=submit]').disabled;
      frame.remove();
      return { status, enabled };
    }
  }
  frame.remove();
  return { status, enabled: null };
}
const results = {};
for (const page of pages) {
  results[`${page} without its files`] = await awaitError(`${page}/index.html`);
  results[`${page} without its runtime`] = await awaitError(`${page}-no-runtime/index.html`);
  results[`${page} first worker`] = await awaitError(`${page}-swap/index.html`);
}
await post('/swap');
for (const page of pages) results[`${page} second worker`] = await awaitError(`${page}-swap/index.html`);
await post('/report', results);
</script>
"""

YEAR = 365 * 24 * 3600


def stub_worker(path, name, age):
    path.write_text(f"postMessage({{ error: {json.dumps(name)} }});\n", encoding="utf-8")
    # An old Last-Modified and no Cache-Control let a browser reuse the file
    # without asking, as python -m http.server serves it.
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


class Server(http.server.ThreadingHTTPServer):
    def __init__(self, directory, swap):
        self.reports = queue.Queue()
        server = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(directory), **kwargs)

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/swap":
                    swap()
                else:
                    server.reports.put(json.loads(body))
                self.send_response(204)
                self.end_headers()

            def log_message(self, *args):
                pass

        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()


def expected():
    want = {}
    for page in PAGES:
        want[f"{page} without its files"] = "Error: Cannot load"
        want[f"{page} without its runtime"] = "Error: the worker did not load"
        want[f"{page} first worker"] = "Error: first"
        want[f"{page} second worker"] = "Error: second"
    return want


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--chromium", default="")
    parser.add_argument("--require", action="store_true")
    args = parser.parse_args()

    if not args.chromium or not Path(args.chromium).is_file():
        print("INTELLECT_CHROMIUM names no Chromium binary", file=sys.stderr)
        sys.exit(1 if args.require else 77)
    shutil.rmtree(args.scratch, ignore_errors=True)
    site = args.scratch / "site"
    for page in PAGES:
        for suffix in ["", "-no-runtime", "-swap"]:
            folder = site / (page + suffix)
            shutil.copytree(args.examples / page, folder)
            if suffix != "-no-runtime":
                shutil.copy(args.runtime, folder / "intellect-webgpu.js")
            if page == "smollm_chat":
                shutil.copy(args.examples / "gpt2_chat" / "tokenizer.js", folder)
        stub_worker(site / f"{page}-swap" / "worker.js", "first", YEAR)
    (site / "index.html").write_text(HARNESS % json.dumps(PAGES), encoding="utf-8")

    def swap():
        for page in PAGES:
            stub_worker(site / f"{page}-swap" / "worker.js", "second", YEAR // 2)

    server = Server(site, swap)
    log = args.scratch / "chromium.log"
    try:
        with open(log, "w", encoding="utf-8") as stderr:
            # --no-sandbox: Ubuntu's AppArmor blocks the sandbox's user namespaces.
            process = subprocess.Popen([args.chromium, "--headless=new", "--no-sandbox",
                                        f"--user-data-dir={args.scratch / 'profile'}",
                                        f"http://127.0.0.1:{server.server_address[1]}/index.html"],
                                       stdout=subprocess.DEVNULL, stderr=stderr)
            try:
                report = server.reports.get(timeout=240)
            except queue.Empty:
                report = None
            finally:
                process.kill()
                process.wait()
    finally:
        server.shutdown()
    assert report is not None, f"the harness never reported; see {log}"
    failures = []
    for case, status in expected().items():
        got = report.get(case)
        if not got or not (got["status"] or "").startswith(status):
            failures.append(f"{case}: status {got and got['status']!r}, expected {status!r}...")
        elif got["enabled"]:
            failures.append(f"{case}: the form is enabled after the error")
    assert not failures, "\n".join(failures)
    print(f"{len(report)} page loads reported their errors with the form disabled")


if __name__ == "__main__":
    main()
