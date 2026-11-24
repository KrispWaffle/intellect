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
  let status = null, enabled = null;
  for (let waited = 0; waited < 10000; waited += 100) {
    await new Promise((resolve) => setTimeout(resolve, 100));
    const page = frame.contentDocument;
    status = page?.getElementById('status')?.textContent ?? null;
    if (status?.startsWith('Error')) {
      enabled = !page.querySelector('[type=submit]').disabled;
      break;
    }
  }
  const workerErrors = frame.contentDocument?.defaultView?.workerErrors ?? null;
  frame.remove();
  return { status, enabled, workerErrors };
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

WORKER_ERROR_RECORDER = """<script>
window.workerErrors = [];
window.Worker = class extends Worker {
  constructor(...args) {
    super(...args);
    this.addEventListener('error', (event) => workerErrors.push({
      type: event.constructor.name, message: event.message ?? null,
      filename: event.filename ?? null, lineno: event.lineno ?? null }));
  }
};
</script>"""

WORKER_LOAD_FAILURE_EVENT = {"type": "Event", "message": None, "filename": None, "lineno": None}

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
        self.log = []
        self.started = time.monotonic()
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

            def log_message(self, format, *args):
                server.record(self.client_address, format % args)

            def handle(self):
                try:
                    super().handle()
                except Exception as error:
                    request = getattr(self, "requestline", "") or "no request line"
                    server.record(self.client_address, f"failed on {request!r}: {error!r}")
                    raise

        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def record(self, client, line):
        self.log.append(f"{time.monotonic() - self.started:7.3f} s, port {client[1]}: {line}")



def read_netlog(path):
    """The URLs of the requests to the test's server that Chromium's NetLog
    recorded, and a line for each that failed below HTTP and for each network
    change. The NetLog holds one event per line, and a kill can cut it
    anywhere, so read it line by line."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        constants = json.loads(lines[0].rstrip(",") + "}")["constants"]
        names = {value: name for name, value in constants["logEventTypes"].items()}
        errors = {value: name for name, value in constants["netError"].items()}
    except (OSError, IndexError, KeyError, ValueError) as error:
        return set(), [f"no NetLog to read: {error}"]
    changes = {"NETWORK_CHANGED", "NETWORK_IP_ADDRESSES_CHANGED", "NETWORK_CONNECTIVITY_CHANGED"}
    urls, first_errors, outcomes, found, start, closed = {}, {}, {}, [], None, False
    for line in lines[1:]:
        line = line.rstrip(",")
        end = next((end for end in ("]}", "]") if line.endswith(end)), "")
        try:
            event = json.loads(line.removesuffix(end))
            name, source, at = names.get(event["type"]), event["source"]["id"], int(event["time"])
            params = event.get("params") or {}
            url, net_error = str(params.get("url", "")), params.get("net_error")
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        closed = closed or bool(end)
        start = at if start is None else start
        if name == "URL_REQUEST_START_JOB" and url.startswith("http://127.0.0.1"):
            urls[source] = url
        elif source in urls and name == "REQUEST_ALIVE" and event.get("phase") == 2:
            outcomes[source] = (at, net_error)
        elif source in urls and net_error and errors.get(net_error) != "ERR_IO_PENDING":
            first_errors.setdefault(source, (at, net_error))
        elif name in changes:
            found.append((at, f"{name} {json.dumps(params)}"))
    for source, (at, net_error) in outcomes.items():
        if net_error:
            found.append((at, f"{urls[source]} {errors.get(net_error, net_error)}"))
    for source, (at, net_error) in first_errors.items():
        if source not in outcomes:
            found.append((at, f"{urls[source]} {errors.get(net_error, net_error)}, and the NetLog has no end "
                              "for this request, so Chromium may have retried it"))
    lines = [f"{at - start} ms: {text}" for at, text in sorted(found)]
    if not closed:
        lines.append("the NetLog ends early, so its last events may be missing")
    return set(urls.values()), lines or ["none"]


def evidence(server, scratch):
    try:
        chromium = (scratch / "chromium.log").read_text(encoding="utf-8", errors="replace").splitlines() or ["empty"]
    except OSError as error:
        chromium = [f"unreadable: {error}"]
    sections = [("Requests the server answered or failed", server.log or ["none"]),
                ("Requests Chromium saw fail, and network changes (netlog.json)",
                 read_netlog(scratch / "netlog.json")[1]),
                ("chromium.log", chromium)]
    return "".join(f"\n{title}:\n  " + "\n  ".join(lines) for title, lines in sections)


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
            index = folder / "index.html"
            index.write_text(index.read_text(encoding="utf-8").replace("<head>", "<head>\n" + WORKER_ERROR_RECORDER, 1),
                             encoding="utf-8")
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
                                        "--enable-logging=stderr", f"--log-net-log={args.scratch / 'netlog.json'}",
                                        f"http://127.0.0.1:{server.server_address[1]}/index.html"],
                                       stdout=subprocess.DEVNULL, stderr=stderr)
            try:
                report = server.reports.get(timeout=240)
            except queue.Empty:
                report = None
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    finally:
        server.shutdown()
    assert report is not None, "the harness never reported" + evidence(server, args.scratch)
    failures = []
    for case, status in expected().items():
        got = report.get(case)
        if not got or not (got["status"] or "").startswith(status):
            failures.append(f"{case}: status {got and got['status']!r}, expected {status!r}..., "
                            f"worker error events {got and got['workerErrors']}")
        elif got["enabled"]:
            failures.append(f"{case}: the form is enabled after the error, "
                            f"worker error events {got['workerErrors']}")
        elif case.endswith("without its runtime") and got["workerErrors"] != [WORKER_LOAD_FAILURE_EVENT]:
            failures.append(f"{case}: worker error events {got['workerErrors']}, "
                            f"expected [{WORKER_LOAD_FAILURE_EVENT}]")
    requested = read_netlog(args.scratch / "netlog.json")[0]
    for page in PAGES:
        runtime = f"/{page}-no-runtime/intellect-webgpu.js"
        if not any(f'"GET {runtime} HTTP/1.1" 404' in line for line in server.log):
            failures.append(f"{page} without its runtime: the server's log has no 404 for {runtime}")
        if not any(url.endswith(runtime) for url in requested):
            failures.append(f"{page} without its runtime: the NetLog has no request for {runtime}")
    assert not failures, "\n".join(failures) + evidence(server, args.scratch)
    print(f"{len(report)} page loads reported their errors with the form disabled")


if __name__ == "__main__":
    main()
