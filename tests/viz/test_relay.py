"""Runs `intellect relay`, uploads a VIZ=1 trace to it, and opens it by code.

Usage: test_relay.py --cli intellect --exe intellect_viz_tests
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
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


def merged(chunks):
    """The trace a run's chunks add up to, as the viewer merges them."""
    trace = {"kernels": [], "events": [], "metrics": {}, "rollups": {}}
    for chunk in chunks:
        for kernel in chunk.get("kernels", []):
            trace["kernels"] = [k for k in trace["kernels"] if k["id"] != kernel["id"]] + [kernel]
        trace["events"] += chunk.get("events", [])
        for name, metric in chunk.get("metrics", {}).items():
            # A metric's buckets from `from` on.
            points = trace["metrics"].setdefault(name, [])
            del points[metric["from"]:]
            points.extend(metric["points"])
        if chunk.get("bin_us") != trace.get("bin_us"):
            for rollup in trace["rollups"].values():
                rollup["bins"] = {}
        for rollup in chunk.get("rollups", []):
            # A rollup's numbers as they are now, and its changed bins.
            key = (rollup["cat"], rollup["lane"], rollup.get("kernel", 0), rollup.get("label", ""))
            bins = trace["rollups"].get(key, {"bins": {}})["bins"]
            bins.update({b[0]: b for b in rollup["bins"]})
            trace["rollups"][key] = {**rollup, "bins": bins}
        trace.update({k: v for k, v in chunk.items() if k not in ("kernels", "events", "metrics", "rollups")})
    return trace


def embedded_trace(page):
    """The trace in a viewer page; a relay's page holds it as chunks."""
    start = page.find(TRACE_TAG)
    if start < 0:
        return None
    start += len(TRACE_TAG)
    data = json.loads(page[start:page.find("</script>", start)])
    return merged(data["chunks"]) if "chunks" in data else data


def chunks(relay, code, first=0):
    status, _, text = get(f"{relay.url}/{code}/chunks?from={first}")
    return json.loads(text) if status == 200 else {"state": status, "chunks": []}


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


def check_live_protocol(cli):
    """A live run takes chunks from its token's holder until it is done."""
    with Relay(cli) as relay:
        first = {"version": 1, "kernels": [{"id": 1, "name": "a"}], "events": [{"cat": "run", "ts": 0}]}
        second = {"version": 1, "kernels": [{"id": 1, "name": "a2"}, {"id": 2, "name": "b"}],
                  "events": [{"cat": "run", "ts": 5}]}
        status, text = post(relay.url + "/traces", json.dumps(first).encode(), {"X-Viz-Live": "1"})
        check(status == 201 and len(text.split()) == 2, f"a live run answers its code and token: {status} {text!r}")
        if status != 201 or len(text.split()) != 2:
            return
        code, token = text.split()
        add = lambda body, **headers: post(f"{relay.url}/traces/{code}", body,
                                           {"X-Viz-Token": token, **headers})
        check(chunks(relay, code) == {"state": "live", "chunks": [first]}, "a live run starts with its first chunk")
        check('class="state live"' in get(relay.url + "/")[2], "the list marks a live run")
        page = get(f"{relay.url}/{code}")[2]
        check(embedded_trace(page) is not None and '"state":"live"' in page, "a live run's page says it is live")

        body = json.dumps(second).encode()
        status, _ = post(f"{relay.url}/traces/{code}", body, {"X-Viz-Token": "wrong", "X-Viz-Seq": "1"})
        check(status == 403, f"a chunk needs the run's token: {status}")
        check(add(body)[0] == 400, "a chunk needs its number")
        check(add(body, **{"X-Viz-Seq": "3"})[0] == 409, "a chunk cannot skip ahead")
        check(add(body, **{"X-Viz-Seq": "1"})[0] == 200, "the next chunk is stored")
        check(add(body, **{"X-Viz-Seq": "1"})[0] == 200, "a repeated chunk is accepted")
        check(chunks(relay, code, 1) == {"state": "live", "chunks": [second]},
              "a repeated chunk is stored once, and chunks are served from a number on")
        trace = embedded_trace(get(f"{relay.url}/{code}")[2])
        check([k["name"] for k in trace["kernels"]] == ["a2", "b"] and len(trace["events"]) == 2,
              f"the chunks add up to the trace: {trace}")
        check(add(b"")[0] == 200 and len(chunks(relay, code)["chunks"]) == 2, "an empty chunk stores nothing")

        check(add(b"", **{"X-Viz-Done": "1"})[0] == 200, "the sender ends the run")
        check(chunks(relay, code)["state"] == "done", "an ended run is done")
        check('class="state live"' not in get(relay.url + "/")[2], "the list stops marking an ended run")
        check(add(body, **{"X-Viz-Seq": "2"})[0] == 409, "an ended run takes no more chunks")

        _, plain = post(relay.url + "/traces", b"{}")
        status, _ = post(f"{relay.url}/traces/{plain}", b"{}", {"X-Viz-Token": "", "X-Viz-Seq": "1"})
        check(status == 403, f"a run uploaded whole takes no chunks: {status}")
        check(get(f"{relay.url}/{code}/")[0] == 404 and get(f"{relay.url}/{code}/other")[0] == 404,
              "a run has no other pages")


def check_live_run(cli, exe):
    """VIZ=1 with VIZ_RELAY shows a run on the relay while it is still going."""
    with Relay(cli) as relay, tempfile.TemporaryDirectory() as scratch:
        gate = os.path.join(scratch, "gate")
        env = dict(os.environ, VIZ="1", VIZ_RELAY=relay.url, VIZ_BROWSER="0",
                   INTELLECT_VIZ_COMMAND="intellect train.cpp --viz")
        env.pop("VIZ_PATH", None)
        proc = subprocess.Popen([exe, "--live", gate], env=env, stderr=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, text=True)
        try:
            lines = []
            reader = threading.Thread(target=lambda: lines.extend(iter(proc.stderr.readline, "")), daemon=True)
            reader.start()
            deadline = time.monotonic() + 30
            match = None
            while not match and time.monotonic() < deadline:
                match = re.search(r"viz: live at " + re.escape(relay.url) + r"/([2-9A-Z]{4}-[2-9A-Z]{4})\n",
                                  "".join(lines))
                time.sleep(0.05)
            check(match is not None, f"a running program announces its live run: {lines}")
            if not match:
                return
            code = match.group(1)
            during = chunks(relay, code)
            so_far = merged(during["chunks"])
            check(during["state"] == "live" and len(so_far["kernels"]) == 1,
                  f"the relay shows the run while it is going: {during['state']}")
            check([v for _, v in so_far["metrics"].get("progress", [])] == [1],
                  f"the relay has the run's metrics so far: {so_far['metrics']}")
            check(so_far.get("run", {}).get("command") == "intellect train.cpp --viz" and "ended" not in so_far.get("run", {}),
                  f"a live run has its details and has not ended: {so_far.get('run')}")
            listing = get(relay.url + "/")[2]
            check('class="state live"' in listing and "1 kernel &middot;" in listing,
                  "the list shows the live run with what it has so far")
            open(gate, "w").close()
            check(proc.wait(60) == 0, "the program ends normally")
            reader.join(10)
            after = chunks(relay, code)
            whole = merged(after["chunks"])
            ids = [k["id"] for k in whole["kernels"]]
            check(after["state"] == "done" and len(ids) == 2 and len(whole["events"]) == 2,
                  f"the run ends on the relay with each kernel and event once: {after['state']} {ids} "
                  f"{len(whole['events'])} events")
            check([v for _, v in whole["metrics"].get("progress", [])] == [1, 2],
                  f"each metric point reaches the relay once: {whole['metrics']}")
            check(whole.get("run", {}).get("ended") == "finished", f"a run that exits says it finished: {whole.get('run')}")
            counts = [r["count"] for r in whole["rollups"].values()]
            binned = [sum(b[1] for b in r["bins"].values()) for r in whole["rollups"].values()]
            check(sum(counts) == whole.get("event_count") == 2 and binned == counts,
                  f"the rollups on the relay count each event once: {counts}, {binned}, {whole.get('event_count')}")
            output = "".join(lines)
            check(f"viz: uploaded 2 kernels and 2 events; open {relay.url}/{code}\n" in output,
                  f"the program reports the finished run under the same code: {output!r}")
            check("2 kernels &middot;" in get(relay.url + "/")[2], "the list shows the finished run's counts")
        finally:
            proc.kill()
            proc.wait()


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
    check_live_protocol(args.cli)
    check_live_run(args.cli, args.exe)
    check_limits(args.cli)
    check_unreachable(args.cli, args.exe)
    if failures:
        print(f"{failures} failure(s)")
        return 1
    print("relay OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
