"""Runs `intellect relay`, uploads a VIZ=1 trace to it, and opens it by code.

Usage: test_relay.py --cli intellect --exe intellect_viz_tests
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request

failures = 0
TRACE_TAG = '<script id="trace" type="application/json">'


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print("FAIL", what)


class Relay:
    """An `intellect relay` on loopback, stopped on exit."""

    def __init__(self, cli, *options):
        self.proc = subprocess.Popen([cli, "relay", "--host", "127.0.0.1", "--port", "0", *options],
                                     stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        lines = []
        reader = threading.Thread(target=lambda: lines.append(self.proc.stderr.readline()), daemon=True)
        reader.start()
        reader.join(30)
        match = re.search(r"listening on 127\.0\.0\.1:(\d+)", lines[0] if lines else "")
        if not match:
            self.proc.kill()
            raise SystemExit(f"FAIL the relay announces its port: {lines}")
        self.url = f"http://127.0.0.1:{match.group(1)}"
        # Drain the log so the relay never blocks writing it.
        threading.Thread(target=self.proc.stderr.read, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.proc.kill()
        self.proc.wait()


def get(url):
    """(status, final URL, body) for a GET, following redirects."""
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status, response.url, response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, url, e.read().decode("utf-8")


def post(url, body, headers={}):
    try:
        request = urllib.request.Request(url, data=body, method="POST", headers=headers)
        with urllib.request.urlopen(request, timeout=30) as r:
            return r.status, r.read().decode("utf-8").strip()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8").strip()


def embedded_trace(page):
    start = page.find(TRACE_TAG)
    if start < 0:
        return None
    start += len(TRACE_TAG)
    return json.loads(page[start:page.find("</script>", start)])


def run_exit_upload(exe, relay_url, mode="--exit-serve"):
    env = dict(os.environ, VIZ="1", VIZ_RELAY=relay_url, VIZ_BROWSER="0")
    env.pop("VIZ_PATH", None)
    try:
        return subprocess.run([exe, mode], env=env, stderr=subprocess.PIPE,
                              stdout=subprocess.DEVNULL, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None


def check_upload(cli, exe):
    with Relay(cli) as relay:
        result = run_exit_upload(exe, relay.url + "/")
        check(result is not None and result.returncode == 0, "VIZ_RELAY uploads at exit and returns")
        if result is None:
            return
        match = re.search(r"open (http://\S+/([2-9A-Z]{4}-[2-9A-Z]{4}))\n\s+or enter \2 at "
                          + re.escape(relay.url) + "/", result.stderr)
        check(match is not None, f"the run prints its link and code: {result.stderr!r}")
        if not match:
            return
        link, code = match.groups()
        status, _, page = get(link)
        trace = embedded_trace(page) if status == 200 else None
        check(trace is not None and len(trace["kernels"]) == 1,
              f"the link shows the uploaded trace (status {status})")
        check('<html lang="en" data-source="remote">' in page, "a relay labels its viewer remote")

        typed = code.lower().replace("-", " ")
        status, final, page = get(relay.url + "/open?code=" + urllib.parse.quote_plus(typed))
        check(status == 200 and final.endswith("/" + code) and embedded_trace(page) is not None,
              f"a typed code in any case opens the trace: {status} {final}")

        status, _, page = get(relay.url + "/")
        check(status == 200 and 'action="open"' in page and '<div class="source">remote</div>' in page,
              "the relay asks for a code on a page labeled remote")
        check(f'href="{code}"' in page and f'href="{code}#k=1"' in page and "1 kernel &middot;" in page,
              "the relay lists the run with its counts and a link to its kernel")
        status, _, page = get(relay.url + "/ZZZZ-ZZZZ")
        check(status == 404 and "No trace has code ZZZZ-ZZZZ" in page, f"unknown codes are 404: {status}")
        status, _, page = get(relay.url + "/open?code=nope")
        check(status == 404 and "is not a code" in page, f"malformed codes are 404: {status}")

        # An upload cannot close the viewer's script element.
        hostile = {"kernels": [], "events": [], "note": "</script><script>window.pwned=1</script>"}
        status, code = post(relay.url + "/traces", json.dumps(hostile).encode())
        check(status == 201, f"the relay stores JSON: {status}")
        status, _, page = get(f"{relay.url}/{code}")
        check("window.pwned=1</script>" not in page, "uploads cannot inject markup")
        trace = embedded_trace(page)
        check(trace is not None and trace["note"] == hostile["note"], "escaping keeps the text")
        # That upload sent no summary; the next one sends markup in its summary.
        summary = {"kernels": 2, "events": 3, "roots": 1, "program": "<script>window.pwned=2</script>",
                   "entries": [{"id": 7, "title": "<b>bold</b>", "backend": "C"}]}
        _, summarized = post(relay.url + "/traces", b"{}", {"X-Viz-Summary": json.dumps(summary)})
        _, _, page = get(relay.url + "/")
        check(f'href="{code}"' in page, "a run uploaded without a summary is listed by its code")
        check(f'href="{summarized}#k=7"' in page and "2 kernels &middot; 3 events" in page,
              "the relay lists what the summary says")
        check("window.pwned=2" not in page.replace("&lt;script&gt;window.pwned=2", "") and "<b>bold</b>" not in page,
              "a summary cannot inject markup into the list")

        # viz::serve() returns after uploading, and VIZ=1 does not upload again.
        result = run_exit_upload(exe, relay.url, "--serve")
        check(result is not None and result.returncode == 0, "viz::serve() returns after uploading")
        if result is not None:
            uploads = result.stderr.count("viz: uploaded")
            check(uploads == 1, f"viz::serve() with VIZ=1 uploads once, not {uploads} times: {result.stderr!r}")


def check_limits(cli):
    with Relay(cli, "--max-mb", "1") as relay:
        status, _ = post(relay.url + "/traces", b'"' + b"x" * (3 << 19) + b'"')
        check(status == 413, f"a trace over --max-mb is refused: {status}")
        piece = b'"' + b"x" * (600 << 10) + b'"'
        _, first = post(relay.url + "/traces", piece)
        _, second = post(relay.url + "/traces", piece)
        check(get(f"{relay.url}/{first}")[0] == 404, "the oldest trace goes when space runs out")
        check(get(f"{relay.url}/{second}")[0] == 200, "the newest trace stays")
        listing = get(relay.url + "/")[2]
        check(f'href="{second}"' in listing and first not in listing, "the list drops a trace with it")
    with Relay(cli, "--private") as relay:
        _, code = post(relay.url + "/traces", b"{}")
        status, _, page = get(relay.url + "/")
        check(status == 200 and code not in page and 'id="runs"' not in page and 'action="open"' in page,
              "a private relay asks for a code and lists nothing")
        check(get(f"{relay.url}/{code}")[0] == 200, "a private relay still opens a run by its code")


def check_unreachable(cli, exe):
    with Relay(cli) as relay:
        closed = relay.url
    result = run_exit_upload(exe, closed)
    check(result is not None and result.returncode == 0, "an unreachable relay does not hang the run")
    if result is None:
        return
    match = re.search(r"saved the viewer to (.+) instead", result.stderr)
    check("cannot connect to the relay" in result.stderr and match is not None,
          f"a failed upload saves the viewer: {result.stderr!r}")
    if match:
        path = match.group(1).strip()
        with open(path, encoding="utf-8") as file:
            check(embedded_trace(file.read()) is not None, "the saved viewer has the trace")
        os.remove(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", required=True)
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    check_upload(args.cli, args.exe)
    check_limits(args.cli)
    check_unreachable(args.cli, args.exe)
    if failures:
        print(f"{failures} failure(s)")
        return 1
    print("relay OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
