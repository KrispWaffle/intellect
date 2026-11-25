"""Runs `intellect relay`, uploads a VIZ=1 trace to it, and opens it by code.
Every relay gets a directory of its own, so no run outlives the test.

Usage: test_relay.py --cli intellect --exe intellect_viz_tests
"""
import argparse
import http.client
import http.server
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

failures = 0
skipped = []
TRACE_TAG = '<script id="trace" type="application/json">'


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print("FAIL", what)


class Relay:
    """An `intellect relay` on loopback, stopped on exit. It keeps its runs in
    `directory`, or in a directory of its own that goes with it."""

    def __init__(self, cli, *options, directory=None, key=None):
        self.scratch = None if directory else tempfile.TemporaryDirectory()
        self.directory = directory or self.scratch.name
        env = dict(os.environ)
        env.pop("INTELLECT_RELAY_KEY", None)
        if key:
            env["INTELLECT_RELAY_KEY"] = key
        self.proc = subprocess.Popen([cli, "relay", "--host", "127.0.0.1", "--port", "0",
                                      "--dir", self.directory, *options], env=env,
                                     stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        self.log = []
        threading.Thread(target=lambda: self.log.extend(iter(self.proc.stderr.readline, "")),
                         daemon=True).start()
        deadline = time.monotonic() + 30
        match = None
        while not match and time.monotonic() < deadline and self.proc.poll() is None:
            match = re.search(r"listening on 127\.0\.0\.1:(\d+)", "".join(self.log))
            time.sleep(0.01)
        if not match:
            self.stop()
            raise SystemExit(f"FAIL the relay announces its port: {self.log}")
        self.port = int(match.group(1))
        self.url = f"http://127.0.0.1:{self.port}"

    def logged(self, pattern):
        """The log once pattern matches it, or after 10 s. The relay writes a line
        before it answers, but this script's thread reads it from the pipe later."""
        deadline = time.monotonic() + 10
        while not re.search(pattern, "".join(self.log)) and time.monotonic() < deadline:
            time.sleep(0.01)
        return "".join(self.log)

    def stop(self):
        self.proc.kill()
        self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        if self.scratch:
            self.scratch.cleanup()


def get(url, headers={}):
    """(status, final URL, body) for a GET, following redirects."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as response:
            return response.status, response.url, response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, url, e.read().decode("utf-8")


def post(url, body, headers={}):
    try:
        request = urllib.request.Request(url, data=body, method="POST",
                                         headers={"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(request, timeout=30) as r:
            return r.status, r.read().decode("utf-8").strip()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8").strip()


def merged(chunks):
    """The trace a run's chunks add up to, as the viewer merges them."""
    trace = {"kernels": [], "events": [], "metrics": {}, "rollups": {}}
    for chunk in chunks:
        if chunk.get("reset"):
            trace = {"kernels": [], "events": [], "metrics": {}, "rollups": {}}
        for kernel in chunk.get("kernels", []):
            trace["kernels"] = [k for k in trace["kernels"] if k["id"] != kernel["id"]] + [kernel]
        trace["events"] += chunk.get("events", [])
        for name, metric in chunk.get("metrics", {}).items():
            points = trace["metrics"].setdefault(name, [])
            del points[metric["from"]:]
            points.extend(metric["points"])
        if chunk.get("bin_us") != trace.get("bin_us"):
            for rollup in trace["rollups"].values():
                rollup["bins"] = {}
        for rollup in chunk.get("rollups", []):
            key = (rollup["cat"], rollup["lane"], rollup.get("kernel", 0), rollup.get("label", ""))
            bins = trace["rollups"].get(key, {"bins": {}})["bins"]
            bins.update({b[0]: b for b in rollup["bins"]})
            trace["rollups"][key] = {**rollup, "bins": bins}
        for search in chunk.get("searches", []):
            trace["searches"] = [q for q in trace.get("searches", []) if q["id"] != search["id"]] + [search]
        for key in ("lines", "sources"):
            if key in chunk:
                del trace.setdefault(key, [])[chunk.get(key + "_from", 0):]
                trace[key].extend(chunk[key])
        trace.update({k: v for k, v in chunk.items()
                      if k not in ("kernels", "events", "metrics", "rollups", "searches", "lines", "sources", "lines_from", "sources_from")})
    return trace


def plan_sources(trace):
    lines, sources = trace.get("lines", []), trace.get("sources", [])
    try:
        return ["\n".join(lines[i] for i in sources[p["source"]])
                for q in trace.get("searches", []) for b in q["batches"] for p in b["plans"]]
    except (IndexError, KeyError):
        return None


def embedded_trace(page):
    """The trace in a viewer page; a relay's page holds it as chunks."""
    start = page.find(TRACE_TAG)
    if start < 0:
        return None
    start += len(TRACE_TAG)
    data = json.loads(page[start:page.find("</script>", start)])
    return merged(data["chunks"]) if "chunks" in data else data


def chunks(relay, code, first=0, headers={}):
    status, _, text = get(f"{relay.url}/{code}/chunks?from={first}", headers)
    try:
        return json.loads(text) if status == 200 else {"state": status, "chunks": []}
    except ValueError:
        return {"state": "not JSON", "chunks": []}


def program_env(relay_url, extra):
    """The environment of a program that sends its trace to a relay."""
    env = dict(os.environ, VIZ="1", VIZ_RELAY=relay_url, VIZ_BROWSER="0")
    for name in ("VIZ_PATH", "VIZ_RELAY_KEY", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        env.pop(name, None)
    env.update(extra)
    return env


def run_exit_upload(exe, relay_url, mode="--exit-serve", **extra):
    env = program_env(relay_url, extra)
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
        for name, text in (("list", page), ("run", get(f"{relay.url}/{code}")[2])):
            head = text.split("<body", 1)[0]
            check("localStorage.getItem('intellect-viz-theme')" in head and "dataset.theme" in head,
                  f"the relay's {name} page picks its theme before its body")
        check(f'href="{code}"' in page and f'href="{code}#k=1"' in page and "1 kernel &middot;" in page,
              "the relay lists the run with its counts and a link to its kernel")
        status, _, page = get(relay.url + "/ZZZZ-ZZZZ")
        check(status == 404 and "No trace has code ZZZZ-ZZZZ" in page, f"unknown codes are 404: {status}")
        status, _, page = get(relay.url + "/open?code=nope")
        check(status == 404 and "is not a code" in page, f"malformed codes are 404: {status}")

        hostile = {"kernels": [], "events": [], "note": "</script><script>window.pwned=1</script>"}
        status, code = post(relay.url + "/traces", json.dumps(hostile).encode())
        check(status == 201, f"the relay stores JSON: {status}")
        status, _, page = get(f"{relay.url}/{code}")
        check("window.pwned=1</script>" not in page, "uploads cannot inject markup")
        trace = embedded_trace(page)
        check(trace is not None and trace["note"] == hostile["note"], "escaping keeps the text")
        summary = {"kernels": 2, "events": 3, "roots": 1, "program": "<script>window.pwned=2</script>",
                   "command": "intellect <i>x</i>.cpp", "commit": "<u>0123456", "branch": "<s>main",
                   "device": "<em>GPU</em>", "seconds": 125, "finished": True,
                   "entries": [{"id": 7, "title": "<b>bold</b>", "backend": "C"}]}
        _, summarized = post(relay.url + "/traces", b"{}", {"X-Viz-Summary": json.dumps(summary)})
        _, _, page = get(relay.url + "/")
        check(f'href="{code}"' in page, "a run uploaded without a summary is listed by its code")
        check(f'href="{summarized}#k=7"' in page and "2 kernels &middot; 3 events" in page,
              "the relay lists what the summary says")
        check(page.count('<li class="run"') == page.count('class="expand" data-do="more" hidden>Show more</button>')
              and "grid-template-columns: minmax(0, 1fr)" in page,
              "every row has a Show more for the page to offer when a line of it is cut, and none can widen the list")
        check("window.pwned=2" not in page.replace("&lt;script&gt;window.pwned=2", "") and "<b>bold</b>" not in page
              and not any(tag in page for tag in ("<i>", "<u>", "<s>", "<em>")),
              "a summary cannot inject markup into the list")
        status, _, compared = get(f"{relay.url}/compare?a={summarized.lower()}&b={code}")
        check(status == 200 and '"note"' not in compared and embedded_trace(compared) is not None and 'data-do="compare"' in page,
              f"the compare page shows the first run it names, and the list offers it: {status}")
        check(get(f"{relay.url}/compare?a={summarized}&b=ZZZZ-ZZZZ")[0] == 404 and get(f"{relay.url}/compare?a={code}")[0] == 404,
              "comparing takes two runs the relay has")
        check("<code>intellect &lt;i&gt;x&lt;/i&gt;.cpp</code> &middot; &lt;u&gt;01234 on &lt;s&gt;main &middot; &lt;em&gt;GPU&lt;/em&gt;" in page
              and "took 2 min 5 s &middot;" in page,
              "the list shows a run's command line, commit, branch, device and how long it took")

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
        check(chunks(relay, code) == {"state": "live", "next": 1, "chunks": [first]}, "a live run starts with its first chunk")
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
        check(chunks(relay, code, 1) == {"state": "live", "next": 2, "chunks": [second]},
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


class LiveProgram:
    def __init__(self, exe, base, checkpoint_every=None, mode="--live", **extra):
        self.scratch = tempfile.TemporaryDirectory()
        self.gate = os.path.join(self.scratch.name, "gate")
        self.base = base
        words = [str(checkpoint_every)] if checkpoint_every else []
        self.proc = subprocess.Popen([exe, mode, self.gate, *words], env=program_env(base, extra),
                                     stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        self.lines = []
        self.reader = threading.Thread(target=lambda: self.lines.extend(iter(self.proc.stderr.readline, "")),
                                       daemon=True)
        self.reader.start()

    def code(self):
        """The code of the live run, once the program announces it; None if it does not."""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            match = re.search(r"viz: live at " + re.escape(self.base) + r"/([2-9A-Z]{4}-[2-9A-Z]{4})\n",
                              "".join(self.lines))
            if match:
                return match.group(1)
            time.sleep(0.05)
        return None

    def second_kernel(self):
        """Lets the program record its second kernel."""
        open(self.gate, "w").close()

    def finish(self):
        """Lets the program record its second kernel and end; its exit code and output."""
        self.second_kernel()
        open(self.gate + ".end", "w").close()
        status = self.proc.wait(60)
        self.reader.join(10)
        return status, "".join(self.lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.proc.kill()
        self.proc.wait()
        self.scratch.cleanup()


def check_live_run(cli, exe):
    """VIZ=1 with VIZ_RELAY shows a run on the relay while it is still going."""
    with Relay(cli) as relay, LiveProgram(exe, relay.url, INTELLECT_VIZ_COMMAND="intellect train.cpp --viz") as program:
        code = program.code()
        check(code is not None, f"a running program announces its live run: {program.lines}")
        if not code:
            return
        during = chunks(relay, code)
        so_far = merged(during["chunks"])
        check(during["state"] == "live" and len(so_far["kernels"]) == 1,
              f"the relay shows the run while it is going: {during['state']}")
        check([v for _, v in so_far["metrics"].get("progress", [])] == [1],
              f"the relay has the run's metrics so far: {so_far['metrics']}")
        check(plan_sources(so_far) == ["void k() {\n  a;\n}\n"], f"the relay has the plan sources so far: {so_far.get('lines')}")
        check(so_far.get("run", {}).get("command") == "intellect train.cpp --viz" and "ended" not in so_far.get("run", {}),
              f"a live run has its details and has not ended: {so_far.get('run')}")
        check("<code>intellect train.cpp --viz</code>" in get(relay.url + "/")[2],
              "the list shows the live run's command line")
        listing = get(relay.url + "/")[2]
        check('class="state live"' in listing and "1 kernel &middot;" in listing,
              "the list shows the live run with what it has so far")
        status, output = program.finish()
        check(status == 0, "the program ends normally")
        after = chunks(relay, code)
        whole = merged(after["chunks"])
        ids = [k["id"] for k in whole["kernels"]]
        check(after["state"] == "done" and len(ids) == 2 and len(whole["events"]) == 2,
              f"the run ends on the relay with each kernel and event once: {after['state']} {ids} "
              f"{len(whole['events'])} events")
        check([v for _, v in whole["metrics"].get("progress", [])] == [1, 2],
              f"each metric point reaches the relay once: {whole['metrics']}")
        check(plan_sources(whole) == ["void k() {\n  a;\n}\n", "void k() {\n  b;\n}\n"] and len(whole["lines"]) == 5
              and any(c.get("lines_from") == 4 and c.get("sources_from") == 1 for c in after["chunks"]),
              f"a later chunk sends only the new source lines and sources: {whole.get('lines')}, {whole.get('sources')}")
        check(whole.get("run", {}).get("ended") == "finished", f"a run that exits says it finished: {whole.get('run')}")
        if sys.platform == "linux":
            last = [c for c in after["chunks"] if "host memory (MiB)" in c.get("metrics", {})]
            memory = whole["metrics"].get("host memory (MiB)", [])
            check(last and last[-1]["metrics"]["host memory (MiB)"]["kind"] == "sample" and memory
                  and all(1 < mib < 1 << 20 for _, mib in memory), f"a run's memory is sampled: {memory}")
        counts = [r["count"] for r in whole["rollups"].values()]
        binned = [sum(b[1] for b in r["bins"].values()) for r in whole["rollups"].values()]
        check(sum(counts) == whole.get("event_count") == 2 and binned == counts,
              f"the rollups on the relay count each event once: {counts}, {binned}, {whole.get('event_count')}")
        check(f"viz: uploaded 2 kernels and 2 events; open {relay.url}/{code}\n" in output,
              f"the program reports the finished run under the same code: {output!r}")
        check("2 kernels &middot;" in get(relay.url + "/")[2], "the list shows the finished run's counts")


def check_clear(cli, exe):
    with Relay(cli) as relay, LiveProgram(exe, relay.url, mode="--live-clear",
                                          INTELLECT_VIZ_COMMAND="intellect train.cpp --viz") as program:
        code = program.code()
        check(code is not None, f"the program announces its live run: {program.lines}")
        if not code:
            return
        program.second_kernel()
        deadline = time.monotonic() + 30
        while not any(c.get("reset") for c in chunks(relay, code)["chunks"]) and time.monotonic() < deadline:
            time.sleep(0.2)
        whole = merged(chunks(relay, code)["chunks"])
        check([k["id"] for k in whole["kernels"]] == [2], f"the relay has only what came after the clear: {whole['kernels']}")
        check(plan_sources(whole) == ["void k() {\n  b;\n}\n"] and len(whole["lines"]) == 4,
              f"a clear starts the source tables over: {whole.get('lines')}")
        check("<code>intellect train.cpp --viz</code>" in get(relay.url + "/")[2],
              "after a clear the list still shows the run's command line")
        program.finish()


def check_checkpoint(cli, exe):
    """A checkpoint takes the place of a live run's earlier chunks, and later chunks keep their numbers."""
    a = {"version": 1, "kernels": [{"id": 1, "name": "a"}], "events": []}
    b = {"version": 1, "kernels": [{"id": 2, "name": "b"}], "events": []}
    whole = {"reset": True, "version": 1, "kernels": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}], "events": []}
    c = {"version": 1, "kernels": [{"id": 3, "name": "c"}], "events": []}
    record = lambda chunk: len(json.dumps(chunk).encode()) + len(str(len(json.dumps(chunk).encode()))) + 2
    with tempfile.TemporaryDirectory() as directory:
        with Relay(cli, directory=directory) as relay:
            _, text = post(relay.url + "/traces", json.dumps(a).encode(), {"X-Viz-Live": "1"})
            code, token = text.split()
            add = lambda body, seq, **headers: post(f"{relay.url}/traces/{code}", json.dumps(body).encode(),
                                                    {"X-Viz-Token": token, "X-Viz-Seq": str(seq), **headers})[0]
            point = {"X-Viz-Checkpoint": "1"}
            check(add(b, 1) == 200 and add(whole, 2, **point) == 200, "a checkpoint is stored like a chunk")
            now = {"state": "live", "next": 3, "chunks": [whole]}
            check(chunks(relay, code) == now, f"a checkpoint replaces the chunks before it: {chunks(relay, code)}")
            check(chunks(relay, code, 1) == now and chunks(relay, code, 2) == now,
                  "a viewer that has earlier chunks gets the checkpoint, which tells it to start over")
            check(chunks(relay, code, 3) == {"state": "live", "next": 3, "chunks": []}, "a viewer that has it gets nothing new")
            check(add(whole, 2, **point) == 200 and chunks(relay, code) == now, "a repeated checkpoint is stored once")
            check(add(c, 3) == 200 and chunks(relay, code, 3) == {"state": "live", "next": 4, "chunks": [c]},
                  "chunks after a checkpoint keep their numbers")
            size = os.path.getsize(os.path.join(directory, "runs", code, "chunks"))
            check(size == record(whole) + record(c), f"the chunks before a checkpoint leave the disk: {size} bytes")
            check([k["name"] for k in merged(chunks(relay, code)["chunks"])["kernels"]] == ["a", "b", "c"],
                  "the checkpoint and what follows add up to the trace")
        with Relay(cli, directory=directory) as relay:
            check(chunks(relay, code) == {"state": "stopped", "next": 4, "chunks": [whole, c]},
                  f"a restarted relay keeps the numbers: {chunks(relay, code)}")
            check(post(f"{relay.url}/traces/{code}", json.dumps(c).encode(), {"X-Viz-Token": token, "X-Viz-Seq": "4"})[0] == 200
                  and chunks(relay, code)["next"] == 5, "and takes the next chunk under its number")

    with Relay(cli) as relay, LiveProgram(exe, relay.url, checkpoint_every=1) as program:
        code = program.code()
        check(code is not None, f"the program announces its live run: {program.lines}")
        if not code:
            return
        program.second_kernel()
        deadline = time.monotonic() + 30
        held = chunks(relay, code)
        while not (held["chunks"] and held["chunks"][0].get("reset")) and time.monotonic() < deadline:
            time.sleep(0.2)
            held = chunks(relay, code)
        check(held["chunks"][0].get("reset") is True and held["next"] > len(held["chunks"]),
              f"a live run replaces its chunks with a checkpoint: next {held['next']}, {len(held['chunks'])} held")
        status, output = program.finish()
        whole = merged(chunks(relay, code)["chunks"])
        check(status == 0 and [k["id"] for k in whole["kernels"]] == [1, 2] and len(whole["events"]) == 2
              and [v for _, v in whole["metrics"].get("progress", [])] == [1, 2]
              and sum(r["count"] for r in whole["rollups"].values()) == 2 and whole.get("run", {}).get("ended") == "finished"
              and plan_sources(whole) == ["void k() {\n  a;\n}\n", "void k() {\n  b;\n}\n"],
              f"after a checkpoint the run still adds up to the whole trace: {status}, "
              f"{[k['id'] for k in whole['kernels']]}, {whole['metrics']}")
        listing = get(relay.url + "/")[2]
        check("2 kernels &middot; 2 events" in listing, "the list still counts the run once")


class Sink:
    """A local HTTP listener that keeps what is POSTed to it: the URL a relay is given as --notify."""

    def __init__(self):
        posts = self.posts = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
                posts.append({"path": self.path, "title": self.headers.get("Title"), "body": body,
                              "type": self.headers.get("Content-Type"), "headers": {k.lower() for k in self.headers}})
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/topic"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def titles(self, wait_for=0):
        """The titles POSTed so far, after waiting up to ten seconds for wait_for of them."""
        deadline = time.monotonic() + 10
        while len(self.posts) < wait_for and time.monotonic() < deadline:
            time.sleep(0.1)
        return [post["title"] for post in self.posts]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def check_notify(cli, exe):
    """--notify is told when a run finishes, stops without finishing, or has a value that is not finite."""
    said = lambda **summary: {"X-Viz-Summary": json.dumps({"kernels": 1, "events": 1, "roots": 1, **summary})}
    with Sink() as sink, Relay(cli, "--notify", sink.url, "--stop-after", "2") as relay:
        def begin(**summary):
            _, text = post(relay.url + "/traces", b"{}", {"X-Viz-Live": "1", **said(**summary)})
            code, token = text.split()
            return code, lambda **headers: post(f"{relay.url}/traces/{code}", b"", {"X-Viz-Token": token, **headers})[0]

        short, more = begin(program="short.cpp", seconds=1)
        check(more(**{"X-Viz-Done": "1"}, **said(program="short.cpp", seconds=3)) == 200, "a short run ends")
        long, more = begin(program="long.cpp\r\nX-Evil: 1", seconds=2, command="intellect long.cpp --viz")
        more(**{"X-Viz-Done": "1"}, **said(program="long.cpp\r\nX-Evil: 1", seconds=75, command="intellect long.cpp --viz"))
        check(sink.titles(1) == ["finished: long.cpp  X-Evil: 1"], f"a run of ten seconds or more is announced once it ends: {sink.titles()}")
        if sink.posts:
            first = sink.posts[0]
            check(first["path"] == "/topic" and first["type"].startswith("text/plain") and "x-evil" not in first["headers"]
                  and "x-viz-key" not in first["headers"]
                  and first["body"] == f"Run {long} finished after 1 min 15 s.\nintellect long.cpp --viz",
                  f"the notice is text for the URL given, with no header of the run's making: {first}")
        sick, more = begin(program="sick.cpp", seconds=4, bad="#3 kernel_stage_1_log_4")
        more(**said(program="sick.cpp", seconds=6, bad="#3 kernel_stage_1_log_4"))
        check(sink.titles(2)[1:] == ["not finite: sick.cpp"] and "first in #3 kernel_stage_1_log_4" in sink.posts[-1]["body"],
              f"a run with a value that is not finite is announced: {sink.titles()}")
        check('class="state bad"' in get(relay.url + "/")[2], "the list marks that run")
        check(sink.titles(3)[2:] == ["stopped: sick.cpp"] and "without finishing" in sink.posts[-1]["body"],
              f"a live run that goes quiet is announced as stopped: {sink.titles()}")
        time.sleep(2.5)
        check(len(sink.titles()) == 3, f"each is said once: {sink.titles()}")
        post(relay.url + "/traces", b"{}", said(program="whole.cpp", seconds=40))
        check(sink.titles(4)[3:] == ["finished: whole.cpp"], f"a run uploaded at its end is announced: {sink.titles()}")

    with Sink() as sink, Relay(cli, "--notify", sink.url) as relay, LiveProgram(exe, relay.url) as program:
        code = program.code()
        status, _ = program.finish()
        check(code is not None and status == 0 and sink.titles(1) == ["not finite: run " + (code or "")]
              and "first in probe" in sink.posts[0]["body"], f"a program's own check reaches the notice: {sink.titles()}")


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
        check(not os.path.exists(os.path.join(relay.directory, "runs", first)),
              "a dropped trace leaves the disk")
    with Relay(cli, "--max-mb", "1") as relay:
        piece = b'"' + b"x" * (400 << 10) + b'"'
        _, pinned = post(relay.url + "/traces", piece)
        _, plain = post(relay.url + "/traces", piece)
        check(manage(relay, pinned, "pin")[0] == 200, "a run is pinned")
        _, newest = post(relay.url + "/traces", piece)
        check([get(f"{relay.url}/{code}")[0] for code in (pinned, plain, newest)] == [200, 404, 200],
              "space goes from the oldest run that is not pinned")
        manage(relay, newest, "pin")
        status, why = post(relay.url + "/traces", piece)
        check(status == 413 and "pinned runs leave no room" in why,
              f"an upload that only pinned runs stand in the way of is refused, and says so: {status} {why!r}")
        check([get(f"{relay.url}/{code}")[0] for code in (pinned, newest)] == [200, 200],
              "a refused upload drops nothing")
    with Relay(cli, "--private") as relay:
        _, code = post(relay.url + "/traces", b"{}")
        status, _, page = get(relay.url + "/")
        check(status == 200 and code not in page and 'id="runs"' not in page and 'action="open"' in page,
              "a private relay asks for a code and lists nothing")
        check(get(f"{relay.url}/{code}")[0] == 200, "a private relay still opens a run by its code")


def manage(relay, code, action, body=b"", headers={"X-Viz-Action": "1"}):
    """What the relay's page sends to pin, unpin, name or delete a run."""
    return post(f"{relay.url}/runs/{code}/{action}", body, headers)


def listed(relay):
    """The codes on the relay's page, in its order."""
    return re.findall(r'<li class="run" data-code="([^"]+)"', get(relay.url + "/")[2])


def check_manage(cli):
    """The relay's page pins, names and deletes runs."""
    summary = {"X-Viz-Summary": json.dumps({"kernels": 1, "events": 1, "roots": 0, "program": "train.cpp"})}
    with Relay(cli) as relay:
        _, first = post(relay.url + "/traces", b"{}", summary)
        _, second = post(relay.url + "/traces", b"{}")
        check(listed(relay) == [second, first], "runs list newest first")
        status, why = manage(relay, first, "pin", headers={})
        check(status == 403 and "X-Viz-Action" in why and listed(relay) == [second, first],
              f"an action without X-Viz-Action is refused: {status} {why!r}")
        check(manage(relay, first, "pin")[0] == 200 and listed(relay) == [first, second],
              "a pinned run lists first")
        page = get(relay.url + "/")[2]
        check(page.count('<span class="state pinned">') == 1 and page.count('data-do="unpin"') == 1
              and page.count('data-do="pin"') == 1, "the list marks a pinned run and offers to unpin it")
        check(manage(relay, first, "unpin")[0] == 200 and listed(relay) == [second, first],
              "an unpinned run lists by its age again")

        check(manage(relay, first, "name", "<i>wide</i> run".encode())[0] == 200, "a run takes a name")
        page = get(relay.url + "/")[2]
        check('<span class="run-title">&lt;i&gt;wide&lt;/i&gt; run</span>' in page and "<i>wide" not in page,
              "a name is the run's title, with its markup escaped")
        check("<span>train.cpp &middot; 1 kernel &middot;" in page, "a named run keeps its program in the meta line")
        check(manage(relay, first, "name", ("x" + "é" * 60).encode())[0] == 200
              and f'data-name="x{"é" * 39}"' in get(relay.url + "/")[2],
              "a name over 80 bytes is cut between characters")
        check(manage(relay, first, "name")[0] == 200
              and '<span class="run-title">train.cpp</span>' in get(relay.url + "/")[2],
              "an empty name clears it")
        check(manage(relay, "ZZZZ-ZZZZ", "pin")[0] == 404 and manage(relay, first, "explode")[0] == 404,
              "an unknown run or action is 404")

        check(manage(relay, second, "delete", headers={})[0] == 403 and get(f"{relay.url}/{second}")[0] == 200,
              "a delete without X-Viz-Action deletes nothing")
        check(manage(relay, second, "delete")[0] == 200 and listed(relay) == [first]
              and get(f"{relay.url}/{second}")[0] == 404, "a deleted run is gone")
        check(not os.path.exists(os.path.join(relay.directory, "runs", second)), "a deleted run leaves the disk")
    with Relay(cli, "--private") as relay:
        _, code = post(relay.url + "/traces", b"{}")
        check(manage(relay, code, "delete")[0] == 403 and get(f"{relay.url}/{code}")[0] == 200,
              "a private relay's runs are not managed")


def check_restart(cli, exe):
    """Runs are kept on disk: a new relay on the same directory has them, and a
    live run goes on with its token."""
    first = {"version": 1, "kernels": [{"id": 1, "name": "a"}], "events": []}
    second = {"version": 1, "kernels": [{"id": 2, "name": "b <"}], "events": []}
    third = {"version": 1, "kernels": [{"id": 3, "name": "c"}], "events": []}
    with tempfile.TemporaryDirectory() as directory:
        with Relay(cli, directory=directory) as relay:
            result = run_exit_upload(exe, relay.url)
            match = re.search(r"open http://\S+/([2-9A-Z]{4}-[2-9A-Z]{4})\n", result.stderr if result else "")
            check(match is not None, "a run is uploaded before the relay stops")
            if not match:
                return
            code = match.group(1)
            before = chunks(relay, code)
            manage(relay, code, "pin")
            manage(relay, code, "name", b"kept")
            _, text = post(relay.url + "/traces", json.dumps(first).encode(), {"X-Viz-Live": "1"})
            live, token = text.split()
            post(f"{relay.url}/traces/{live}", json.dumps(second).encode(), {"X-Viz-Token": token, "X-Viz-Seq": "1"})

            try:
                said = subprocess.run([cli, "relay", "--host", "127.0.0.1", "--port", "0", "--dir", directory],
                                      stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                                      timeout=10).stderr
            except subprocess.TimeoutExpired:
                said = "it kept running"
            check("another relay is using" in said, f"a second relay on the same directory does not start: {said!r}")

        body = json.dumps(third).encode()
        with open(os.path.join(directory, "runs", live, "chunks"), "ab") as file:
            file.write(str(len(body)).encode() + b"\n" + body[:len(body) // 2])

        with Relay(cli, directory=directory) as relay:
            check("2 runs in " in relay.logged("2 runs in "), f"a relay says how many runs it found: {relay.log}")
            page = get(relay.url + "/")[2]
            check(f'href="{code}"' in page and f'href="{code}#k=1"' in page and "1 kernel &middot; " in page,
                  "a new relay on the same directory lists the run with its summary")
            check(listed(relay) == [code, live] and '<span class="run-title">kept</span>' in page,
                  "a run keeps its name and pin")
            after = chunks(relay, code)
            check(after == before and len(merged(after["chunks"])["kernels"]) == 1, "and opens it as it was")
            check(embedded_trace(get(f"{relay.url}/{code}")[2]) == merged(before["chunks"]),
                  "its page has the trace")

            check(chunks(relay, live) == {"state": "stopped", "next": 2, "chunks": [first, second]},
                  f"a live run is stopped after a restart, without the chunk that was cut short: {chunks(relay, live)}")
            add = lambda body, seq, token=token: post(f"{relay.url}/traces/{live}", json.dumps(body).encode(),
                                                      {"X-Viz-Token": token, "X-Viz-Seq": str(seq)})
            check(add(third, 2, "0" * 32)[0] == 403, "a restarted relay still asks for the run's token")
            check(add(second, 1)[0] == 200 and add(third, 2)[0] == 200, "the program goes on with its run")
            check(chunks(relay, live) == {"state": "live", "next": 3, "chunks": [first, second, third]},
                  f"the run is live again with every chunk once: {chunks(relay, live)}")

        with Relay(cli, directory=directory) as relay:
            check(chunks(relay, live)["chunks"] == [first, second, third],
                  "a chunk added after one was cut short reads back")
            status, _ = post(f"{relay.url}/traces/{live}", b"", {"X-Viz-Token": token, "X-Viz-Done": "1"})
            check(status == 200, "the program ends its run on the restarted relay")
        with Relay(cli, directory=directory) as relay:
            check(chunks(relay, live)["state"] == "done", "an ended run stays ended")


def check_live_run_restart(cli, exe):
    """A running program goes on with its live run when the relay comes back."""
    with tempfile.TemporaryDirectory() as directory:
        with Relay(cli, directory=directory) as relay:
            program = LiveProgram(exe, relay.url)
            code = program.code()
        with program:
            check(code is not None, f"a running program announces its live run: {program.lines}")
            if not code:
                return
            with Relay(cli, "--port", str(relay.port), directory=directory) as again:
                check(chunks(again, code)["state"] == "stopped", "the restarted relay has the run, stopped")
                status, output = program.finish()
                check(status == 0, "the program ends normally")
                after = chunks(again, code)
                ids = [k["id"] for k in merged(after["chunks"])["kernels"]]
                check(after["state"] == "done" and len(ids) == 2,
                      f"the run ends on the restarted relay with both kernels: {after['state']} {ids}")
                check(f"viz: uploaded 2 kernels and 2 events; open {again.url}/{code}\n" in output,
                      f"the program reports the run under the same code: {output!r}")


def check_expiry(cli):
    """A run goes --keep-days after its last chunk, unless it is pinned."""
    def age(directory, code, days):
        path = os.path.join(directory, "runs", code, "meta.json")
        with open(path, encoding="utf-8") as file:
            meta = json.load(file)
        meta["updated"] = int(time.time()) - days * 86400
        with open(path, "w", encoding="utf-8") as file:
            json.dump(meta, file)

    with tempfile.TemporaryDirectory() as directory:
        with Relay(cli, directory=directory) as relay:
            old, pinned, recent = [post(relay.url + "/traces", b"{}")[1] for _ in range(3)]
            manage(relay, pinned, "pin")
        age(directory, old, 31)
        age(directory, pinned, 31)
        age(directory, recent, 29)
        with Relay(cli, directory=directory) as relay:
            check([get(f"{relay.url}/{code}")[0] for code in (old, pinned, recent)] == [404, 200, 200],
                  "a run goes 30 days after its last chunk, unless it is pinned")
            check(not os.path.exists(os.path.join(directory, "runs", old)), "an expired run leaves the disk")
            check("kept 30 days" in get(relay.url + "/")[2], "the list says how long runs are kept")
        age(directory, recent, 400)
        with Relay(cli, "--keep-days", "0", directory=directory) as relay:
            check(get(f"{relay.url}/{recent}")[0] == 200 and not re.search(r"kept \d+ days?", get(relay.url + "/")[2]),
                  "--keep-days 0 keeps a run however old, and the list names no limit")
        with Relay(cli, "--keep-days", "500", directory=directory) as relay:
            check(get(f"{relay.url}/{recent}")[0] == 200, "--keep-days sets how long a run stays")
        with Relay(cli, "--keep-days", "399", directory=directory) as relay:
            check(get(f"{relay.url}/{recent}")[0] == 404 and get(f"{relay.url}/{pinned}")[0] == 200,
                  "a run older than --keep-days goes")


def saved_instead(result, why, what):
    """Checks that a run whose upload failed said `why` and saved its viewer with the trace."""
    check(result is not None and result.returncode == 0, f"{what}: the run does not hang or fail")
    if result is None:
        return
    match = re.search(r"saved the viewer to (.+) instead", result.stderr)
    check(why in result.stderr and match is not None, f"{what}: {result.stderr!r}")
    if match:
        path = match.group(1).strip()
        with open(path, encoding="utf-8") as file:
            check(embedded_trace(file.read()) is not None, f"{what}: the saved viewer has the trace")
        os.remove(path)
        os.rmdir(os.path.dirname(path))


def check_unreachable(cli, exe):
    with Relay(cli) as relay:
        closed = relay.url
    saved_instead(run_exit_upload(exe, closed), "cannot connect to the relay", "a failed upload saves the viewer")


KEY = "correct horse battery staple"
FORM = {"Content-Type": "application/x-www-form-urlencoded"}


def request(port, method, path, body=None, headers={}, tls=None):
    """One request to a loopback port, redirects not followed: (status, headers, body)."""
    if tls:
        connection = http.client.HTTPSConnection("127.0.0.1", port, timeout=30, context=tls)
    else:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.headers, response.read().decode("utf-8")
    finally:
        connection.close()


def login(port, key, next="", headers={}, tls=None):
    """Posts the login form as a browser does."""
    return request(port, "POST", "/login", urllib.parse.urlencode({"key": key, "next": next}),
                   {**FORM, **headers}, tls)


def session(relay, key=KEY):
    """The Cookie header of a browser that logged in with the key."""
    _, headers, _ = login(relay.port, key)
    return {"Cookie": (headers["Set-Cookie"] or "").split(";")[0]}


def check_key(cli, exe):
    """A relay with a key takes uploads that carry it and shows pages to browsers that logged in with it."""
    first = {"version": 1, "kernels": [{"id": 1, "name": "a"}], "events": []}
    with Relay(cli, key=KEY) as relay:
        log = relay.logged("can be read on the network")
        check("asks for its key" in log and "VIZ_RELAY_KEY" in log and "can be read on the network" in log,
              f"a relay with a key says so, and that plain HTTP shows the key: {log!r}")

        status, why = post(relay.url + "/traces", b"{}")
        check(status == 401 and "VIZ_RELAY_KEY" in why, f"an upload without the key is refused: {status} {why!r}")
        started = time.monotonic()
        status, why = post(relay.url + "/traces", b"{}", {"X-Viz-Key": KEY[:-1] + "x"})
        check(status == 401 and time.monotonic() - started > 0.9,
              f"an upload with a wrong key is refused after a second: {status} in {time.monotonic() - started:.2f} s")
        status, text = post(relay.url + "/traces", json.dumps(first).encode(), {"X-Viz-Key": KEY, "X-Viz-Live": "1"})
        check(status == 201 and len(text.split()) == 2, f"an upload with the key is stored: {status} {text!r}")
        if status != 201:
            return
        code, token = text.split()
        chunk = {"X-Viz-Token": token, "X-Viz-Seq": "1"}
        check(post(f"{relay.url}/traces/{code}", b"{}", chunk)[0] == 401, "a chunk needs the key as well as its token")
        check(post(f"{relay.url}/traces/{code}", b"{}", {**chunk, "X-Viz-Key": KEY})[0] == 200,
              "a chunk with both is stored")

        result = run_exit_upload(exe, relay.url, VIZ_RELAY_KEY=KEY)
        match = re.search(r"viz: uploaded .*; open " + re.escape(relay.url) + r"/([2-9A-Z]{4}-[2-9A-Z]{4})\n",
                          result.stderr if result else "")
        check(match is not None, f"a program with VIZ_RELAY_KEY uploads: {result and result.stderr!r}")
        saved_instead(run_exit_upload(exe, relay.url), "needs its key; set VIZ_RELAY_KEY",
                      "a program without the key names VIZ_RELAY_KEY and saves the viewer")
        saved_instead(run_exit_upload(exe, relay.url, VIZ_RELAY_KEY="not the key at all"),
                      "did not accept VIZ_RELAY_KEY", "a program with a wrong key says so and saves the viewer")

        for path, action, next in (("/", "login", ""), (f"/{code}", "login", code),
                                   (f"/{code}/chunks?from=0", "../login", f"{code}/chunks?from=0")):
            status, _, page = get(relay.url + path)
            check(status == 401 and 'type="password" name="key"' in page and f'<form action="{action}"' in page
                  and f'name="next" value="{next}"' in page and '"kernels"' not in page and 'id="runs"' not in page,
                  f"{path} shows only the login page without a cookie: {status}")
        check(get(relay.url + "/", {"X-Viz-Key": KEY})[0] == 401, "the key as a header opens no page")
        check(manage(relay, code, "delete")[0] == 401, "an action needs the cookie")
        check(get(relay.url + "/login")[0] == 200, "the login page itself is not an error")

        started = time.monotonic()
        status, headers, page = login(relay.port, KEY + "x", code)
        check(status == 401 and headers["Set-Cookie"] is None and "not this relay's key" in page
              and f'name="next" value="{code}"' in page and time.monotonic() - started > 0.9,
              f"a wrong key logs nobody in, after a second: {status} {headers['Set-Cookie']}")
        status, headers, _ = login(relay.port, KEY, code + "#k=1")
        cookie = headers["Set-Cookie"] or ""
        check(status == 303 and headers["Location"] == code + "#k=1", f"the key logs in and goes on: {status} {headers['Location']}")
        check(re.fullmatch(r"viz_session=[0-9a-f]{64}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Strict", cookie)
              is not None, f"logging in sets the session cookie: {cookie!r}")
        browser = {"Cookie": cookie.split(";")[0]}
        status, _, page = get(relay.url + "/", browser)
        check(status == 200 and f'href="{code}"' in page, "the cookie opens the list")
        status, _, page = get(f"{relay.url}/{code}", {"Cookie": "theme=dark; " + browser["Cookie"] + "; other=1"})
        check(status == 200 and embedded_trace(page) is not None, "the cookie opens a run, among other cookies")
        check(chunks(relay, code, headers=browser)["chunks"] == [first, {}], "the cookie reads a run's chunks")
        check(manage(relay, code, "pin", headers=browser)[0] == 403
              and manage(relay, code, "pin", headers={**browser, "X-Viz-Action": "1"})[0] == 200,
              "an action needs the cookie and X-Viz-Action")
        check(post(relay.url + "/traces", b"{}", browser)[0] == 401, "the cookie does not upload")

        _, headers, _ = login(relay.port, KEY, headers={"X-Forwarded-Proto": "https"})
        check((headers["Set-Cookie"] or "").endswith("; Secure"),
              f"the cookie is Secure when a proxy took the login over HTTPS: {headers['Set-Cookie']}")
        for elsewhere in ("//example.com", "https://example.com/", "/\\example.com", "a\r\nX-Injected: 1", "../x"):
            _, headers, _ = login(relay.port, KEY, elsewhere)
            check(headers["Location"] == "." and headers["X-Injected"] is None,
                  f"a login goes on to this relay's pages only: {elsewhere!r} -> {headers['Location']!r}")

        with Relay(cli, key=KEY) as same:
            check(get(same.url + "/", browser)[0] == 200, "a session outlasts the relay that began it")
        with tempfile.TemporaryDirectory() as scratch:
            path = os.path.join(scratch, "key")
            with open(path, "w", encoding="utf-8") as file:
                file.write("another key, from a file\nand a second line\n")
            with Relay(cli, "--key-file", path) as other:
                check(get(other.url + "/", browser)[0] == 401, "a cookie from another key is refused")
                check(get(other.url + "/", session(other, "another key, from a file"))[0] == 200,
                      "--key-file takes the key from the file's first line")
            with open(path, "w", encoding="utf-8") as file:
                file.write("fifteen chars..\n")
            for options, env in ((["--key-file", path], {}), ([], {"INTELLECT_RELAY_KEY": "fifteen chars.."})):
                try:
                    result = subprocess.run([cli, "relay", "--host", "127.0.0.1", "--port", "0", "--dir", scratch,
                                             *options], env=dict(os.environ, **env), stderr=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL, text=True, timeout=10)
                    said = f"{result.returncode} {result.stderr}"
                except subprocess.TimeoutExpired:
                    said = "it kept running"
                check(said.startswith("2 ") and "at least 16 characters" in said,
                      f"a key under 16 characters does not start a relay: {said!r}")
    with Relay(cli) as relay:
        check("open to anyone who can reach it" in relay.logged("open to anyone"), "a relay without a key says it is open")


class Proxy:
    def __init__(self, port, certificate=None, key=None, intercept=None):
        self.target = port
        self.context = None
        if certificate:
            self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.context.load_cert_chain(certificate, key)
        self.intercept = intercept
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.requests = 0
        self.seen = []
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            try:
                raw, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self.carry, args=(raw,), daemon=True).start()

    def carry(self, raw):
        try:
            with self.context.wrap_socket(raw, server_side=True) if self.context else raw as client:
                data = b""
                while b"\r\n\r\n" not in data:
                    data += client.recv(65536) or b"\r\n\r\n"
                head, _, body = data.partition(b"\r\n\r\n")
                length = re.search(rb"(?i)\r\ncontent-length: *(\d+)", head)
                while length and len(body) < int(length.group(1)):
                    more = client.recv(65536)
                    if not more:
                        return
                    body += more
                self.seen.append((time.monotonic(), head.split(b"\r\n")[0].decode()))
                answer = self.intercept(head) if self.intercept else None
                if answer:
                    client.sendall(answer)
                    return
                scheme = b"https" if self.context else b"http"
                with socket.create_connection(("127.0.0.1", self.target)) as relay:
                    relay.sendall(head + b"\r\nX-Forwarded-Proto: " + scheme +
                                  b"\r\nX-Forwarded-For: 203.0.113.7\r\n\r\n" + body)
                    self.requests += 1
                    while answer := relay.recv(65536):
                        client.sendall(answer)
        except (OSError, ssl.SSLError):
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.listener.close()


def check_requests(cli):
    with Relay(cli) as relay:
        _, code = post(relay.url + "/traces", b"{}")
        for typed in (code.lower(), code.replace("-", "")):
            status, final, _ = get(f"{relay.url}/{typed}")
            check(status == 200 and final == f"{relay.url}/{code}",
                  f"a run's URL typed as {typed} goes to its code, where the page follows the run: {status} {final}")
        status, why = post(relay.url + "/traces", b"")
        check(status == 400, f"an empty upload is refused: {status} {why!r}")
        status, _ = post(relay.url + "/traces", b"{}", {"Content-Type": "text/plain"})
        check(status == 415, f"an upload is JSON, which a form on another site cannot send: {status}")
        with Proxy(relay.port) as proxy:
            post(proxy.url + "/traces", b"{}")
        sender = r"relay: stored \S+ \(1 KiB\) from 203\.0\.113\.7\n"
        check(re.search(sender, relay.logged(sender)),
              f"behind a proxy on the relay's machine, the log names the sender: {relay.log[-1:]}")
        with socket.create_connection(("127.0.0.1", relay.port)) as slow:
            slow.sendall(b"POST /traces HTTP/1.0\r\nContent-Type: application/json\r\n"
                         b"Content-Length: 1099511627776\r\n\r\n")
            slow.settimeout(0.5)
            began, answer, closed = time.monotonic(), b"", False
            while not closed and time.monotonic() - began < 20:
                try:
                    slow.sendall(b"x")
                    more = slow.recv(65536)
                    answer += more
                    closed = not more
                except socket.timeout:
                    pass
                except OSError:
                    closed = True
            took = time.monotonic() - began
            check(answer.startswith(b"HTTP/1.0 413") and closed and took < 10,
                  f"a refused upload that trickles in is cut off: {answer[:12]!r} after {took:.1f} s")
    with Relay(cli, key=KEY) as relay, Proxy(relay.port) as proxy:
        post(proxy.url + "/traces", b"{}", {"X-Viz-Key": "not the key"})
        check("relay: wrong key from 203.0.113.7\n" in relay.logged("wrong key from 203"),
              f"a wrong key through the proxy names the sender: {relay.log[-1:]}")


def check_busy(cli, exe):
    busy = []

    def intercept(head):
        if head.startswith(b"POST /traces/") and not busy:
            busy.append(head)
            return b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 16\r\n\r\nbusy; try again\n"

    with Relay(cli) as relay, Proxy(relay.port, intercept=intercept) as proxy, \
            LiveProgram(exe, proxy.url) as program:
        code = program.code()
        check(code is not None, f"the program announces its live run: {program.lines}")
        if not code:
            return
        program.second_kernel()
        deadline = time.monotonic() + 30
        while len(merged(chunks(relay, code)["chunks"])["kernels"]) < 2 and time.monotonic() < deadline:
            time.sleep(0.2)
        status, output = program.finish()
        after = chunks(relay, code)
        check(busy and status == 0 and after["state"] == "done" and len(merged(after["chunks"])["kernels"]) == 2
              and "live viewing ended" not in output,
              f"after a 503 the program sends the rest of the run live: {after['state']} {output!r}")


def check_heartbeat(cli, exe):
    held = []

    def intercept(head):
        if head.startswith(b"POST /traces/") and b"X-Viz-Seq" in head and not held:
            held.append(time.monotonic())
            time.sleep(2)

    with Relay(cli) as relay, Proxy(relay.port, intercept=intercept) as proxy, \
            LiveProgram(exe, proxy.url) as program:
        code = program.code()
        check(code is not None, f"the program announces its live run: {program.lines}")
        if not code:
            return
        program.second_kernel()
        deadline = time.monotonic() + 40
        while not (held and [t for t, _ in proxy.seen if t > held[0] + 1]) and time.monotonic() < deadline:
            time.sleep(0.2)
        later = [t - held[0] for t, _ in proxy.seen if held and t > held[0] + 1]
        check(later and later[0] <= 11, f"a send that took 2 s is followed by another within 10 s: {later[:1]}")
        program.finish()


def check_https(cli, exe):
    """An https:// VIZ_RELAY goes through curl to a proxy that ends TLS in front of the relay."""
    with tempfile.TemporaryDirectory() as scratch:
        saved_instead(run_exit_upload(exe, "https://127.0.0.1:9", PATH=scratch), "curl command, which was not found",
                      "without curl an https relay names it and the run saves the viewer")

        certificate, key = os.path.join(scratch, "cert.pem"), os.path.join(scratch, "key.pem")
        missing = [tool for tool in ("openssl", "curl") if not shutil.which(tool)]
        made = None if missing else subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", certificate,
             "-days", "2", "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"],
            capture_output=True, text=True)
        if missing or made.returncode != 0:
            skipped.append("uploads over HTTPS: " + (f"no {' or '.join(missing)}" if missing else
                                                    f"openssl made no certificate: {made.stderr.strip()[-200:]}"))
            return
        with Relay(cli, key=KEY) as relay, Proxy(relay.port, certificate, key) as proxy:
            base = f"https://127.0.0.1:{proxy.port}"
            trusted = dict(VIZ_RELAY_KEY=KEY, CURL_CA_BUNDLE=certificate)
            browser = session(relay)

            result = run_exit_upload(exe, base + "/", **trusted)
            match = re.search(r"viz: uploaded .*; open " + re.escape(base) + r"/([2-9A-Z]{4}-[2-9A-Z]{4})\n",
                              result.stderr if result else "")
            check(match is not None, f"a program uploads to an https relay: {result and result.stderr!r}")
            if not match:
                return
            trace = merged(chunks(relay, match.group(1), headers=browser)["chunks"])
            check(proxy.requests == 1 and len(trace["kernels"]) == 1,
                  f"the upload reached the relay through the proxy: {proxy.requests} requests")

            saved_instead(run_exit_upload(exe, base, VIZ_RELAY_KEY=KEY), "did not answer: curl:",
                          "a certificate that is not trusted stops the upload")
            check(proxy.requests == 1, "and nothing is sent to it")

            with LiveProgram(exe, base, **trusted) as program:
                code = program.code()
                check(code is not None, f"a running program announces its live run over HTTPS: {program.lines}")
                if not code:
                    return
                check(chunks(relay, code, headers=browser)["state"] == "live", "the run is live on the relay")
                status, output = program.finish()
                after = chunks(relay, code, headers=browser)
                ids = [k["id"] for k in merged(after["chunks"])["kernels"]]
                check(status == 0 and after["state"] == "done" and len(ids) == 2,
                      f"the live run ends over HTTPS with both kernels: {status} {after['state']} {ids}")
                check(f"viz: uploaded 2 kernels and 2 events; open {base}/{code}\n" in output,
                      f"the program reports the run under the same code: {output!r}")

            tls = ssl.create_default_context(cafile=certificate)
            status, headers, _ = login(proxy.port, KEY, tls=tls)
            check(status == 303 and (headers["Set-Cookie"] or "").endswith("; Secure"),
                  f"a login through the proxy sets a Secure cookie: {status} {headers['Set-Cookie']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", required=True)
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    check_upload(args.cli, args.exe)
    check_live_protocol(args.cli)
    check_live_run(args.cli, args.exe)
    check_checkpoint(args.cli, args.exe)
    check_clear(args.cli, args.exe)
    check_notify(args.cli, args.exe)
    check_limits(args.cli)
    check_manage(args.cli)
    check_restart(args.cli, args.exe)
    check_live_run_restart(args.cli, args.exe)
    check_expiry(args.cli)
    check_key(args.cli, args.exe)
    check_https(args.cli, args.exe)
    check_requests(args.cli)
    check_busy(args.cli, args.exe)
    check_heartbeat(args.cli, args.exe)
    check_unreachable(args.cli, args.exe)
    if failures:
        print(f"{failures} failure(s)")
        return 1
    if skipped:
        print("relay OK, but skipped " + "; ".join(skipped))
        return 77
    print("relay OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
