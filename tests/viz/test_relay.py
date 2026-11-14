"""Runs `intellect relay`, uploads a VIZ=1 trace to it, and opens it by code.
Every relay gets a directory of its own, so no run outlives the test.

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
    """An `intellect relay` on loopback, stopped on exit. It keeps its runs in
    `directory`, or in a directory of its own that goes with it."""

    def __init__(self, cli, *options, directory=None):
        self.scratch = None if directory else tempfile.TemporaryDirectory()
        self.directory = directory or self.scratch.name
        self.proc = subprocess.Popen([cli, "relay", "--host", "127.0.0.1", "--port", "0",
                                      "--dir", self.directory, *options],
                                     stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        # The log, read to its end so the relay never blocks writing it.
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
        self.url = f"http://127.0.0.1:{match.group(1)}"

    def stop(self):
        self.proc.kill()
        self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        if self.scratch:
            self.scratch.cleanup()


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
    try:
        return json.loads(text) if status == 200 else {"state": status, "chunks": []}
    except ValueError:
        return {"state": "not JSON", "chunks": []}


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

        # The relay stopped while it was writing a chunk: half of its record is there.
        body = json.dumps(third).encode()
        with open(os.path.join(directory, "runs", live, "chunks"), "ab") as file:
            file.write(str(len(body)).encode() + b"\n" + body[:len(body) // 2])

        with Relay(cli, directory=directory) as relay:
            check("2 runs in " in "".join(relay.log), f"a relay says how many runs it found: {relay.log}")
            page = get(relay.url + "/")[2]
            check(f'href="{code}"' in page and f'href="{code}#k=1"' in page and "1 kernel &middot; " in page,
                  "a new relay on the same directory lists the run with its summary")
            check(listed(relay) == [code, live] and '<span class="run-title">kept</span>' in page,
                  "a run keeps its name and pin")
            after = chunks(relay, code)
            check(after == before and len(merged(after["chunks"])["kernels"]) == 1, "and opens it as it was")
            check(embedded_trace(get(f"{relay.url}/{code}")[2]) == merged(before["chunks"]),
                  "its page has the trace")

            check(chunks(relay, live) == {"state": "stopped", "chunks": [first, second]},
                  f"a live run is stopped after a restart, without the chunk that was cut short: {chunks(relay, live)}")
            add = lambda body, seq, token=token: post(f"{relay.url}/traces/{live}", json.dumps(body).encode(),
                                                      {"X-Viz-Token": token, "X-Viz-Seq": str(seq)})
            check(add(third, 2, "0" * 32)[0] == 403, "a restarted relay still asks for the run's token")
            check(add(second, 1)[0] == 200 and add(third, 2)[0] == 200, "the program goes on with its run")
            check(chunks(relay, live) == {"state": "live", "chunks": [first, second, third]},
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
        gate = os.path.join(directory, "gate")
        with Relay(cli, directory=directory) as relay:
            env = dict(os.environ, VIZ="1", VIZ_RELAY=relay.url, VIZ_BROWSER="0")
            env.pop("VIZ_PATH", None)
            proc = subprocess.Popen([exe, "--live", gate], env=env, stderr=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, text=True)
            lines = []
            reader = threading.Thread(target=lambda: lines.extend(iter(proc.stderr.readline, "")), daemon=True)
            reader.start()
            deadline = time.monotonic() + 30
            match = None
            while not match and time.monotonic() < deadline:
                match = re.search(r"viz: live at \S+/([2-9A-Z]{4}-[2-9A-Z]{4})\n", "".join(lines))
                time.sleep(0.05)
        try:
            check(match is not None, f"a running program announces its live run: {lines}")
            if not match:
                return
            code = match.group(1)
            # The same address, as a relay restarted in place has.
            with Relay(cli, "--port", relay.url.rsplit(":", 1)[1], directory=directory) as again:
                check(chunks(again, code)["state"] == "stopped", "the restarted relay has the run, stopped")
                open(gate, "w").close()
                check(proc.wait(60) == 0, "the program ends normally")
                reader.join(10)
                after = chunks(again, code)
                ids = [k["id"] for k in merged(after["chunks"])["kernels"]]
                check(after["state"] == "done" and len(ids) == 2,
                      f"the run ends on the restarted relay with both kernels: {after['state']} {ids}")
                output = "".join(lines)
                check(f"viz: uploaded 2 kernels and 2 events; open {again.url}/{code}\n" in output,
                      f"the program reports the run under the same code: {output!r}")
        finally:
            proc.kill()
            proc.wait()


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
            check(get(f"{relay.url}/{recent}")[0] == 200 and "kept" not in get(relay.url + "/")[2],
                  "--keep-days 0 keeps a run however old")
        with Relay(cli, "--keep-days", "500", directory=directory) as relay:
            check(get(f"{relay.url}/{recent}")[0] == 200, "--keep-days sets how long a run stays")
        with Relay(cli, "--keep-days", "399", directory=directory) as relay:
            check(get(f"{relay.url}/{recent}")[0] == 404 and get(f"{relay.url}/{pinned}")[0] == 200,
                  "a run older than --keep-days goes")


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
    check_manage(args.cli)
    check_restart(args.cli, args.exe)
    check_live_run_restart(args.cli, args.exe)
    check_expiry(args.cli)
    check_unreachable(args.cli, args.exe)
    if failures:
        print(f"{failures} failure(s)")
        return 1
    print("relay OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
