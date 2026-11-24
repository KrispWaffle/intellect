"""Load gpt2_chat without its model files in headless Chromium, ATTEMPTS
times, while the test's kind of server misbehaves in one way, and count the
statuses the page shows. "Error: Cannot load ..." is a pass; "Error: the
worker did not load" is the failure #188 saw once.

  probe.py CHROMIUM ATTEMPTS none
  probe.py CHROMIUM ATTEMPTS fault 404|close|reset|truncate|delay3 FILE N
      the Nth request for gpt2_chat/FILE gets the fault (N=1 is the page's
      no-cache prefetch, N=2 the worker's own request, if it makes one; the
      summary says in how many attempts the fault fired)
  probe.py CHROMIUM ATTEMPTS drip FILE SECONDS
      the prefetch of FILE sends its headers at once and its body over SECONDS
  probe.py CHROMIUM ATTEMPTS gc
      the parent page forces a full garbage collection every millisecond"""
import collections
import http.server
import json
import queue
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = """<!doctype html><body><script type="module">
let collecting = %s;
(async () => { while (collecting) { gc(); await new Promise((r) => setTimeout(r, 1)); } })();
const frame = document.createElement('iframe');
frame.src = 'gpt2_chat/index.html';
document.body.append(frame);
let status = null;
for (let waited = 0; waited < 10000; waited += 100) {
  await new Promise((r) => setTimeout(r, 100));
  status = frame.contentDocument?.getElementById('status')?.textContent ?? null;
  if (status?.startsWith('Error')) break;
}
collecting = false;
await fetch('/report', { method: 'POST', body: JSON.stringify({ status }) });
</script>"""


def attempt(chromium, scratch, mode, args):
    site = scratch / "site"
    shutil.copytree(ROOT / "examples/webgpu/gpt2_chat", site / "gpt2_chat")
    shutil.copy(ROOT / "src/backends/webgpu/intellect-webgpu.js", site / "gpt2_chat")
    (site / "index.html").write_text(HARNESS % ("true" if mode == "gc" else "false"))
    reports, log, seen, fired = queue.Queue(), [], collections.Counter(), []
    start = time.monotonic()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(site), **k)

        def log_message(self, format, *a):
            log.append(f"{time.monotonic() - start:.3f} {format % a}")

        def do_POST(self):
            reports.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def do_GET(self):
            seen[self.path] += 1
            if mode == "fault" and self.path == f"/gpt2_chat/{args[1]}" and seen[self.path] == int(args[2]):
                log.append(f"{time.monotonic() - start:.3f} {args[0]} on {self.path} request {args[2]}")
                fired.append(self.path)
                if args[0] == "404":
                    return self.send_error(404)
                if args[0] in ("close", "reset"):
                    if args[0] == "reset":
                        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self.close_connection = True
                    return
                if args[0] == "truncate":
                    body = (site / "gpt2_chat" / args[1]).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/javascript")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body[:len(body) // 2])
                    self.close_connection = True
                    return
                time.sleep(3)
            super().do_GET()

        def copyfile(self, source, outputfile):
            if not (mode == "drip" and self.path == f"/gpt2_chat/{args[0]}" and seen[self.path] == 1):
                return super().copyfile(source, outputfile)
            fired.append(self.path)
            body, pieces = source.read(), 20
            for k in range(pieces):
                outputfile.write(body[k * len(body) // pieces:(k + 1) * len(body) // pieces])
                outputfile.flush()
                time.sleep(float(args[1]) / pieces)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    process = subprocess.Popen([chromium, "--headless=new", "--no-sandbox", "--js-flags=--expose-gc",
                                f"--user-data-dir={scratch / 'profile'}",
                                f"http://127.0.0.1:{server.server_address[1]}/index.html"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        status = reports.get(timeout=30)["status"]
    except queue.Empty:
        status = "(no report)"
    process.kill()
    process.wait()
    server.shutdown()
    server.server_close()
    return status, [line for line in log if ".js" in line], bool(fired)


def main():
    chromium, attempts, mode, args = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    counts, fired = collections.Counter(), 0
    for i in range(attempts):
        with tempfile.TemporaryDirectory() as scratch:
            status, log, hit = attempt(chromium, Path(scratch), mode, args)
        fired += hit
        counts[status.split(":", 2)[1].strip()[:24] if ":" in status else status] += 1
        if i == 0 or "did not load" in status:
            print(f"attempt {i + 1}: {status!r}\n  " + "\n  ".join(log))
    suffix = f", fired in {fired} of {attempts}" if mode in ("fault", "drip") else ""
    print(f"{' '.join([mode, *args])} {dict(counts)}{suffix}")


if __name__ == "__main__":
    main()
