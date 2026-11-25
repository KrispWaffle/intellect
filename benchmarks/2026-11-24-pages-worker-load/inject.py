"""Run tests/webgpu/test_pages.py with one fault in its server.

  inject.py close PATH N -- TEST_ARGUMENTS
      the Nth request for PATH gets its connection closed with no response
  inject.py stall N SECONDS -- TEST_ARGUMENTS
      the server accepts no connection for SECONDS before its Nth accept,
      as a starved accept loop would
  inject.py plain PATH - -- TEST_ARGUMENTS
      the server sends PATH as text/plain"""
import collections
import http.server
import socketserver
import sys
import time
from pathlib import Path

mode, first, second = sys.argv[1:4]
sys.argv = [sys.argv[0]] + sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/webgpu"))
import test_pages  # noqa: E402

if mode == "close":
    seen = collections.Counter()
    serve = http.server.SimpleHTTPRequestHandler.do_GET

    def do_GET(self):
        seen[self.path] += 1
        if self.path == first and seen[self.path] == int(second):
            self.close_connection = True
            return
        serve(self)
    http.server.SimpleHTTPRequestHandler.do_GET = do_GET
elif mode == "plain":
    guess = http.server.SimpleHTTPRequestHandler.guess_type

    def guess_type(self, path):
        return "text/plain" if str(path).endswith(first) else guess(self, path)
    http.server.SimpleHTTPRequestHandler.guess_type = guess_type
else:
    calls = 0
    accept = socketserver.TCPServer.get_request

    def get_request(self):
        global calls
        calls += 1
        if calls == int(first):
            time.sleep(float(second))
        return accept(self)
    socketserver.TCPServer.get_request = get_request

start = time.monotonic()
test_pages.main()
print(f"passed in {time.monotonic() - start:.2f} s")
