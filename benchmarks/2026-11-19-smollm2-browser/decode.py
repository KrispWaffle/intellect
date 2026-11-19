"""Serves PAGE_DIR, a SmolLM2 page that `intellect export` wrote, with
decode.html beside it, opens decode.html in headless Chromium on the GPU and
prints the page's report as JSON.

    python3 decode.py PAGE_DIR CHROMIUM [--tokens N] [--rounds R]
"""
import argparse
import http.server
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("page", type=Path)
parser.add_argument("chromium")
parser.add_argument("--tokens", type=int, default=8)
parser.add_argument("--rounds", type=int, default=1)
parser.add_argument("--seconds", type=int, default=600)
args = parser.parse_args()
shutil.copy(Path(__file__).with_name("decode.html"), args.page / "decode.html")
reports = queue.Queue()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *rest, **kwargs):
        super().__init__(*rest, directory=str(args.page), **kwargs)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(204)
        self.end_headers()
        reports.put(json.loads(body))

    def log_message(self, *rest):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_address[1]}/decode.html?tokens={args.tokens}&rounds={args.rounds}"
# --no-sandbox: Ubuntu's AppArmor blocks the sandbox's user namespaces. The
# Vulkan flags select the GPU adapter on Linux.
flags = ["--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface"] if sys.platform.startswith("linux") else []
with open(args.page / "chromium.log", "w", encoding="utf-8") as log:
    chromium = subprocess.Popen([args.chromium, "--headless=new", "--no-sandbox", "--enable-unsafe-webgpu",
                                 f"--user-data-dir={args.page / '.profile'}", *flags, url],
                                stdout=subprocess.DEVNULL, stderr=log)
    try:
        report = reports.get(timeout=args.seconds)
    except queue.Empty:
        report = {"error": f"no report within {args.seconds} s"}
    finally:
        chromium.kill()
        chromium.wait()
        server.shutdown()
print(json.dumps(report))
sys.exit(1 if "error" in report else 0)
