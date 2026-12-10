"""Runs intellect_viz_tests and checks the traces it writes, as the viewer
reads them.

Usage: test_viz.py --exe intellect_viz_tests --out DIR [--cc CC]
"""
import argparse
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

failures = 0


LANGUAGES = {"C": "c", "LLVM": "llvm", "ASM": "asm", "CUDA": "cuda", "WGSL": "wgsl"}


def check_exit_server(exe):
    """VIZ=1 serves the page at exit; fetch it over HTTP, then stop it."""
    env = dict(os.environ, VIZ="1", VIZ_PORT="0", VIZ_BROWSER="0")
    env.pop("VIZ_PATH", None)
    proc = subprocess.Popen([exe, "--exit-serve"], env=env, stderr=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, text=True)
    lines = []
    reader = threading.Thread(target=lambda: lines.append(proc.stderr.readline()), daemon=True)
    reader.start()
    reader.join(60)
    try:
        match = re.search(r"http://127\.0\.0\.1:\d+/", lines[0] if lines else "")
        check(match is not None, f"VIZ=1 announces its server: {lines}")
        if not match:
            return
        url = match.group(0)
        page = urllib.request.urlopen(url, timeout=10).read().decode("utf-8")
        check('<script id="trace" type="application/json">{' in page, "the server sends the page with its trace")
        check('<html lang="en" data-source="local">' in page, "the program's own server labels its viewer local")
        trace = json.loads(urllib.request.urlopen(url + "trace.json", timeout=10).read())
        check(len(trace["kernels"]) == 1, "the server sends the trace as JSON")
        try:
            urllib.request.urlopen(url + "missing", timeout=10)
            check(False, "unknown paths are 404")
        except urllib.error.HTTPError as e:
            check(e.code == 404, f"unknown paths are 404, got {e.code}")
        port = int(url.rsplit(":", 1)[1].strip("/"))
        with socket.create_connection(("127.0.0.1", port), timeout=10) as rebound:
            rebound.sendall(f"GET /trace.json HTTP/1.1\r\nHost: rebound.example:{port}\r\n\r\n".encode())
            status = rebound.recv(64).split(b"\r\n", 1)[0]
        check(status.endswith(b" 403 Forbidden"), f"another host name is refused: {status}")
        with socket.create_connection(("127.0.0.1", port), timeout=10) as stalled:
            stalled.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n".encode())
            time.sleep(0.2)
            under_server_client_timeout = 2
            try:
                fetched = urllib.request.urlopen(url + "trace.json", timeout=under_server_client_timeout).read()
            except OSError:
                fetched = b""
            check(len(fetched) > 0, "a client that never finishes its request holds up no other")
        check(proc.poll() is None, "the server keeps running until stopped")
    finally:
        proc.kill()
        proc.wait()


def check_thread_limit(exe, out):
    if sys.platform != "linux" or resource is None or not hasattr(resource, "prlimit") or os.geteuid() == 0:
        print("SKIP thread_limit: requires non-root Linux resource.prlimit")
        return
    temp = out / "thread-limit"
    temp.mkdir(exist_ok=True)
    env = dict(os.environ, VIZ="1", VIZ_PORT="0", VIZ_BROWSER="0", TMPDIR=str(temp))
    for name in ("VIZ_PATH", "VIZ_RELAY"):
        env.pop(name, None)
    proc = subprocess.Popen([exe, "--exit-serve-large"], env=env, stderr=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, text=True)
    lines = []
    reader = threading.Thread(target=lambda: lines.append(proc.stderr.readline()), daemon=True)
    reader.start()
    reader.join(60)
    inflight = None
    rejected = None
    try:
        match = re.search(r"http://127\.0\.0\.1:(\d+)/", lines[0] if lines else "")
        check(match is not None, f"VIZ=1 announces its large-page server: {lines}")
        if not match:
            return
        port = int(match.group(1))
        url = match.group(0)
        inflight = socket.socket()
        inflight.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        inflight.settimeout(10)
        inflight.connect(("127.0.0.1", port))
        inflight.sendall(f"GET / HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
        peek = inflight.recv(1, socket.MSG_PEEK)
        check(peek == b"H", f"the in-flight handler started sending the page: {peek!r}")

        soft, hard = resource.prlimit(proc.pid, resource.RLIMIT_NPROC)
        resource.prlimit(proc.pid, resource.RLIMIT_NPROC, (1, hard))
        try:
            rejected = socket.create_connection(("127.0.0.1", port), timeout=10)
        except OSError as e:
            check(False, f"the server stayed up when a connection thread could not start: {e}")

        head = b""
        try:
            while b"\r\n\r\n" not in head:
                chunk = inflight.recv(4096)
                if not chunk:
                    break
                head += chunk
        except OSError:
            pass
        header_bytes, _, tail = head.partition(b"\r\n\r\n")
        length_match = re.search(rb"(?im)^Content-Length:\s*(\d+)\r?$", header_bytes)
        expected_len = int(length_match.group(1)) if length_match else -1
        got = len(tail)
        last_bytes = tail[-64:]
        try:
            while True:
                chunk = inflight.recv(1 << 20)
                if not chunk:
                    break
                got += len(chunk)
                last_bytes = (last_bytes + chunk)[-64:]
        except OSError:
            pass
        check(header_bytes.startswith(b"HTTP/1.0 200 OK") and expected_len > 30_000_000 and got == expected_len,
              f"the in-flight reader received the whole page: {got}/{expected_len} ({header_bytes.splitlines()[:1]})")
        check(b"</html>" in last_bytes, f"the in-flight page ended intact: {last_bytes!r}")

        if rejected is not None:
            try:
                reply = b""
                while True:
                    chunk = rejected.recv(4096)
                    if not chunk:
                        break
                    reply += chunk
                status = reply.split(b"\r\n", 1)[0]
                check(status == b"HTTP/1.0 503 Service Unavailable",
                      f"a connection whose thread cannot start gets 503: {status!r}")
            except OSError as e:
                check(False, f"a rejected connection failed cleanly: {e}")

        if proc.poll() is None:
            try:
                resource.prlimit(proc.pid, resource.RLIMIT_NPROC, (soft, hard))
            except ProcessLookupError:
                pass
        check(proc.poll() is None, "the server keeps running after thread creation fails")
        if proc.poll() is None:
            try:
                trace = json.loads(urllib.request.urlopen(url + "trace.json", timeout=10).read())
                check(len(trace.get("run", {}).get("params", {}).get("blob", "")) == (30 << 20),
                      "the server answers normally again once threads can start")
            except OSError as e:
                check(False, f"the server answers normally again once threads can start: {e}")
    finally:
        if rejected is not None:
            rejected.close()
        if inflight is not None:
            inflight.close()
        proc.kill()
        proc.wait()
        stderr_rest = proc.stderr.read()
        check("AddressSanitizer" not in stderr_rest and "runtime error:" not in stderr_rest,
              f"no sanitizer report during thread-limit handling: {stderr_rest[:300]!r}")


def check_busy_ports(exe, out):
    held = []
    for base in range(47000, 60000, 20):
        try:
            for port in range(base, base + 20):
                s = socket.socket()
                held.append(s)
                s.bind(("127.0.0.1", port))
                s.listen(1)
            break
        except OSError:
            for s in held:
                s.close()
            held = []
    check(len(held) == 20, "found 20 free ports to hold")
    temp = out / "busy-ports"
    temp.mkdir(exist_ok=True)
    env = dict(os.environ, VIZ="1", VIZ_PORT=str(base), VIZ_BROWSER="0", TMPDIR=str(temp), TEMP=str(temp),
               TMP=str(temp))
    env.pop("VIZ_PATH", None)
    try:
        run = subprocess.run([exe, "--exit-serve"], env=env, capture_output=True, text=True, timeout=60)
    finally:
        for s in held:
            s.close()
    saved = re.search(r"viz: saved the viewer to (.+) instead", run.stderr)
    check(run.returncode == 0 and saved is not None, f"busy ports save the viewer: {run.stderr}")
    if saved:
        page = Path(saved.group(1)).read_text(encoding="utf-8")
        check('<html lang="en" data-source="file">' in page and '"kernels":[{' in page,
              "the saved viewer holds the trace")
        check(Path(saved.group(1)).parent.parent == temp, "the viewer is saved under the temporary directory")


FAKE_OPENER = r"""#!/bin/sh
printf '%s\n' "$$" "$@" > "$0.args"
: > "$0.ready"
echo browser-noise
echo browser-noise >&2
[ -e "$0.block" ] && exec /bin/sleep 60
exit 0
"""


def fake_opener(directory):
    directory.mkdir(parents=True, exist_ok=True)
    opener = directory / ("open" if sys.platform == "darwin" else "xdg-open")
    opener.write_text(FAKE_OPENER)
    opener.chmod(0o755)
    return opener


def opened(opener):
    ready = Path(f"{opener}.ready")
    for _ in range(400):
        if ready.exists():
            pid, *argv = Path(f"{opener}.args").read_text().split("\n")[:-1]
            return int(pid), argv
        time.sleep(0.05)
    return None


def check_browser(exe, out):
    if sys.platform == "win32":
        print("SKIP open_url: ShellExecuteW opens the real browser")
        return
    bin_dir = out / "browser"
    opener = fake_opener(bin_dir)
    marker = bin_dir / "ran"
    url = f"http://127.0.0.1:9/a\"b';: >'{marker}';'"
    env = dict(os.environ, PATH=str(bin_dir))

    subprocess.run(["/bin/sh", "-c", f"{opener.name} '{url}' >/dev/null 2>&1"], env=env, timeout=30)
    check(marker.exists(), "control: the URL runs a command when a shell reads it")
    for leftover in (marker, Path(f"{opener}.ready")):
        leftover.unlink(missing_ok=True)

    run = subprocess.run([exe, "--open", url], env=env, capture_output=True, text=True, timeout=60)
    got = opened(opener)
    check(run.returncode == 0 and got is not None and got[1] == [url],
          f"the opener gets the URL as its only argument: {got} {run.stderr!r}")
    check(not marker.exists(), "a URL holding quotes runs no command")
    check("browser-noise" not in run.stdout + run.stderr, f"the opener's output is discarded: {run.stderr!r}")

    missing = out / "no-browser"
    missing.mkdir(exist_ok=True)
    run = subprocess.run([exe, "--open", "http://127.0.0.1:9/"], env=dict(os.environ, PATH=str(missing)),
                         capture_output=True, text=True, timeout=60)
    check(run.returncode == 0 and "viz: could not open a browser; visit http://127.0.0.1:9/" in run.stderr,
          f"a missing opener names the URL to visit: {run.stderr!r}")

    Path(f"{opener}.ready").unlink()
    Path(f"{opener}.block").touch()
    env = dict(env, VIZ="1", VIZ_PORT="0")
    for name in ("VIZ_BROWSER", "VIZ_PATH", "VIZ_RELAY"):
        env.pop(name, None)
    proc = subprocess.Popen([exe, "--exit-serve"], env=env, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            text=True)
    got = None
    try:
        line = proc.stderr.readline()
        match = re.search(r"http://127\.0\.0\.1:\d+/", line)
        got = opened(opener)
        check(match is not None and got is not None and got[1] == [match.group(0)],
              f"VIZ=1 opens the served URL: {line!r} {got}")
        if not match or not got:
            return
        check(os.getpgid(got[0]) != os.getpgid(proc.pid), "the opener runs outside the server's process group")
        page = urllib.request.urlopen(match.group(0), timeout=10).read()
        check(b'<script id="trace"' in page, "the server answers while the opener still runs")
    finally:
        proc.kill()
        proc.wait()
        if got:
            try:
                os.kill(got[0], 9)
            except ProcessLookupError:
                pass
        Path(f"{opener}.block").unlink()
    check("browser-noise" not in proc.stderr.read(), "the server's stderr holds none of the opener's output")


def check_child_releases_port(exe, out):
    """A child the serving program starts holds neither viz's port nor a connection it accepted."""
    if sys.platform == "win32":
        print("SKIP child_releases_port: the program starts its child with /bin/sh")
        return
    gate = out / "spawn-gate"
    pid_file = Path(f"{gate}.pid")
    for leftover in (gate, pid_file):
        leftover.unlink(missing_ok=True)
    env = dict(os.environ, VIZ="1", VIZ_PORT="0", VIZ_BROWSER="0")
    env.pop("VIZ_PATH", None)
    proc = subprocess.Popen([exe, "--exit-serve-spawn", str(gate)], env=env, stderr=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, text=True)
    pending, child = None, None
    try:
        line = proc.stderr.readline()
        match = re.search(r"http://127\.0\.0\.1:(\d+)/", line)
        check(match is not None, f"VIZ=1 announces its server: {line!r}")
        if not match:
            return
        port = int(match.group(1))
        pending = socket.create_connection(("127.0.0.1", port), timeout=10)
        pending.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n".encode())
        time.sleep(0.5)
        gate.touch()
        for _ in range(400):
            if pid_file.exists() and pid_file.read_text().strip():
                child = int(pid_file.read_text())
                break
            time.sleep(0.05)
        check(child is not None, "the program starts its child")
        if child is None:
            return
        proc.kill()
        proc.wait()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5):
                held = True
        except OSError:
            held = False
        check(not held, "a child the program started does not keep viz's port after viz stops")
        pending.settimeout(5)
        try:
            closed = pending.recv(1) == b""
        except socket.timeout:
            closed = False
        except OSError:
            closed = True
        check(closed, "a child the program started does not keep a connection viz accepted open")
    finally:
        proc.kill()
        proc.wait()
        if pending:
            pending.close()
        if child:
            try:
                os.kill(child, 9)
            except ProcessLookupError:
                pass


def check_child_releases_relay_connection(exe, out):
    if sys.platform == "win32":
        print("SKIP child_releases_relay_connection: the program starts its child with /bin/sh")
        return
    gate = out / "upload-gate"
    pid_file = Path(f"{gate}.pid")
    for leftover in (gate, pid_file):
        leftover.unlink(missing_ok=True)
    relay = socket.create_server(("127.0.0.1", 0))
    relay.settimeout(60)
    env = dict(os.environ, VIZ="1", VIZ_BROWSER="0", VIZ_RELAY=f"http://127.0.0.1:{relay.getsockname()[1]}")
    for name in ("VIZ_PATH", "VIZ_RELAY_KEY"):
        env.pop(name, None)
    proc = subprocess.Popen([exe, "--exit-serve-spawn", str(gate)], env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    upload, child = None, None
    try:
        try:
            upload, _ = relay.accept()
        except socket.timeout:
            pass
        check(upload is not None, "the program uploads its trace to VIZ_RELAY at exit")
        if upload is None:
            return
        upload.settimeout(5)
        upload.recv(65536)
        gate.touch()
        for _ in range(400):
            if pid_file.exists() and pid_file.read_text().strip():
                child = int(pid_file.read_text())
                break
            time.sleep(0.05)
        check(child is not None, "the program starts its child during the upload")
        if child is None:
            return
        proc.kill()
        proc.wait()
        closed = False
        try:
            while not closed:
                closed = upload.recv(65536) == b""
        except socket.timeout:
            pass
        except OSError:
            closed = True
        check(closed, "a child the program started does not keep its connection to the relay open")
    finally:
        proc.kill()
        proc.wait()
        relay.close()
        if upload:
            upload.close()
        if child:
            try:
                os.kill(child, 9)
            except ProcessLookupError:
                pass


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print("FAIL", what)


def validate_kernel(k):
    """Structural invariants every kernel in a trace must hold."""
    name = f"kernel #{k['id']} ({k['scope']})"
    nodes = k["nodes"]
    for i, n in enumerate(nodes):
        check(all(0 <= s < len(nodes) for s in n["src"]), f"{name}: node {i} sources in range")
    for st in k["steps"]:
        where = f"{name} step {st['name']}"
        if "root" in st:
            listed = set(st["nodes"])
            check(st["root"] in listed, f"{where}: root is listed")
            check(len(listed) == len(st["nodes"]), f"{where}: nodes listed once")
            for i in st["nodes"]:
                check(set(nodes[i]["src"]) <= listed, f"{where}: node {i} sources are in the graph")
            seen = set()
            for i in st["nodes"]:
                check(set(nodes[i]["src"]) <= seen, f"{where}: node {i} listed after its sources")
                seen.add(i)
        if st["name"] == "lowered":
            tensors = next((set(s["nodes"]) for s in k["steps"] if s["name"] == "tensor graph"), set())
            check(isinstance(st.get("changes"), list), f"{where}: lists what lowering changed")
            for change in st.get("changes", []):
                check(change["rule"] and change["node"] in tensors and change["into"] in set(st["nodes"]),
                      f"{where}: {change} names a Tensor and the node it lowered to")
        if st["kind"] == "partition":
            listed = set(st["nodes"])
            for stage in st["stages"]:
                check(set(stage["nodes"]) <= listed, f"{where}: stage {stage['index']} nodes in graph")
                check(stage["value"] in stage["nodes"], f"{where}: stage {stage['index']} computes its value")
            fused = next((s for s in k["steps"] if s["kind"] == "schedule" or (s["kind"], s["name"]) == ("partition", "stages")), None)
            check(fused is not None and (st["root"], st["nodes"]) == (fused["root"], fused["nodes"]),
                  f"{where}: the partition and the stages made of it are of one graph")
            computed = lambda step: set().union(set(), *(set(stage["nodes"]) for stage in step["stages"]))
            check(fused is not None and computed(st) == computed(fused), f"{where}: fusion moves nodes between stages and loses none")
        if st["kind"] == "schedule":
            listed = set(st["nodes"])
            for stage in st["stages"]:
                check(set(stage["nodes"]) <= listed, f"{where}: stage {stage['index']} nodes in graph")
                check(stage["value"] in stage["nodes"], f"{where}: stage {stage['index']} computes its value")
            roles = [b["role"] for b in st["buffers"]]
            check(roles and roles[-1] == "output", f"{where}: output buffer last")
            for stage in st["stages"]:
                check(re.fullmatch(r"[a-z_]+_(scalar|\d+(x\d+)*)", stage.get("summary", "")),
                      f"{where}: stage {stage['index']} summary {stage.get('summary')}")
            entries = [s["entry"] for s in st["stages"] if "entry" in s]
            code = next((s for s in k["steps"] if s["kind"] == "code"), None)
            if code and k["backend"] in ("C", "CUDA", "WGSL"):
                defined = re.findall(rf"^\S.*?\b({re.escape(k['name'])}_stage_\d+)\(",
                                     code["source"], re.M)
                check(entries and entries == defined,
                      f"{where}: entries {entries} are the stage definitions {defined}")
                if code["launches"]:
                    check([l["entry"] for l in code["launches"]] == entries,
                          f"{where}: launches run the entries")
            else:
                check(not entries, f"{where}: no entries without per-stage functions")
        if st["kind"] == "linear":
            ids = set()
            for line in st["lines"]:
                check(set(line["src"]) <= ids, f"{where}: %{line['id']} reads defined values")
                ids.add(line["id"])
            code = next((s for s in k["steps"] if s["kind"] == "code"), None)
            if k["backend"] == "C" and code and "note" not in st:
                loops = sum(line["op"] == "LOOP" for line in st["lines"])
                fors = code["source"].count("for (")
                check(loops == fors, f"{where}: the IR has the C source's {fors} loops, not {loops}")
        if st["kind"] == "code":
            check(st["source"] and st["bindings"], f"{where}: source and bindings")
            check(st["lang"] == LANGUAGES[k["backend"]],
                  f"{where}: {k['backend']} source is labeled {st['lang']}")


def check_run(run, args):
    """The run's details: what viz_tests.cpp set, and what git and the system say."""
    check(run.get("params") == {"lr": "0.01", "steps": "123456789", "optimizer": "sgd"},
          f"params keep their latest value, and numbers read as written: {run.get('params')}")
    check("ended" not in run, "a trace saved while the program runs is not finished")
    check(abs(run.get("started", 0) - time.time()) < 3600, f"the run says when it started: {run.get('started')}")
    check(run.get("directory") == os.getcwd(), f"the run names its directory: {run.get('directory')}")
    check(run.get("version", "").count(".") == 2 and run.get("built_with"), f"the build is named: {run.get('version')}, {run.get('built_with')}")
    git = lambda *words: subprocess.run(["git", *words], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    if head.returncode == 0:
        branch = git("symbolic-ref", "--short", "-q", "HEAD").stdout.strip()
        check(run.get("commit") == head.stdout.strip() and run.get("branch", "") == branch,
              f"the commit and branch are git's: {run.get('commit')} on {run.get('branch')}")
    else:
        check("commit" not in run, "outside a repository there is no commit")
    if sys.platform == "linux":
        check("intellect_viz_tests" in run.get("command", "") and "--out" in run.get("command", ""),
              f"the command line is the program's: {run.get('command')}")
        check(run.get("devices", {}).get("CPU"), f"the CPU is named: {run.get('devices')}")
    if args.cc:
        check(run.get("compilers", {}).get("C") == args.cc, f"the compiler the JIT ran is named: {run.get('compilers')}")
        if sys.platform == "linux" and platform.machine() == "x86_64":
            check(run.get("loaders", {}).get("C") == "in memory", f"the C module loads in memory: {run.get('loaders')}")


def plan_source(trace, plan):
    return "\n".join(trace["lines"][i] for i in trace["sources"][plan["source"]]) if "source" in plan else None


def check_source_tables(trace):
    lines, sources = trace.get("lines", []), trace.get("sources", [])
    plans = [p for q in trace.get("searches", []) for b in q["batches"] for p in b["plans"]]
    check(all(isinstance(line, str) for line in lines) and len(set(lines)) == len(lines), "each source line is listed once")
    check(all(isinstance(i, int) and 0 <= i < len(lines) for s in sources for i in s)
          and {i for s in sources for i in s} == set(range(len(lines))), "a source's lines are the ones the trace lists, and each is some source's")
    check(all(sources) and len({tuple(s) for s in sources}) == len(sources), "each source is listed once")
    used = [p["source"] for p in plans if "source" in p]
    check(all(isinstance(i, int) and 0 <= i < len(sources) for i in used) and set(used) == set(range(len(sources))),
          f"each plan's source is listed, and each listed source is a plan's: {len(set(used))} of {len(sources)}")
    check(all("source" in p or p.get("rejected") for p in plans), "a plan without a source was rejected, and says why")
    check(all("rejected" not in p for p in plans if p["ms"] is not None), "a timed plan has no reason to reject it")


def check_search(trace, said, selected_source):
    measured, rejected, rounds, requested_ms, selected_ms, complete = (float(word) for word in said)
    check_source_tables(trace)
    searches = [q for q in trace.get("searches", []) if "stage" not in q]
    check(len(searches) == 1, f"one schedule search is recorded: {len(searches)}")
    if len(searches) != 1:
        return
    q = searches[0]
    names = {k["id"]: k for k in trace["kernels"]}
    check(q["kernel"] in names and q["done"] and not q["cache_hit"], "the search names its kernel and has ended")
    check((q["measured"], q["rejected"], q["rounds"], q["complete"]) == (measured, rejected, rounds, bool(complete)),
          f"its counts are the search's: {q['measured']}, {q['rejected']}, {q['rounds']}")
    close = lambda a, b: abs(a - b) <= 1e-5 * max(abs(a), abs(b), 1e-9)
    check(close(q["requested_ms"], requested_ms) and close(q["selected_ms"], selected_ms),
          f"its times are the search's: {q['requested_ms']}, {q['selected_ms']}")
    batches = [b for b in q["batches"] if not b.get("confirms")]
    confirming = [b for b in q["batches"] if b.get("confirms")]
    check(len(confirming) == 1 and q["batches"][-1] is confirming[0],
          "a last batch confirms the selection the search found")
    first = batches[0]["plans"][0]["schedules"]
    stages = names[q["kernel"]]["stages"]
    plans = {tuple(p["schedules"]) for b in batches for p in b["plans"]}
    check(batches and all(b["plans"][0]["schedules"] == first and b["plans"][0]["ms"] is not None for b in batches),
          "every batch starts with the requested plan, timed")
    check(all(len(p["schedules"]) == stages for b in batches for p in b["plans"]) and all(0 <= b["stage"] < stages for b in batches),
          "a plan has a schedule per stage")
    check(len(plans) == measured + rejected, f"each plan compiled is listed: {len(plans)} of {measured + rejected}")
    check(all("source" in p for b in q["batches"] for p in b["plans"] if p["ms"] is not None), "every timed plan has its source")
    code = next((s for s in names[q["kernel"]]["steps"] if s["kind"] == "code"), {})
    check(all(b["plans"][0].get("source") == q["batches"][0]["plans"][0].get("source") for b in q["batches"])
          and plan_source(trace, q["batches"][0]["plans"][0]) == code.get("source"),
          "the requested plan's source is the kernel's source step, the one generate() gave it")
    check([b["round"] for b in batches] == sorted(b["round"] for b in batches) and batches[0]["round"] == 1
          and batches[-1]["round"] == rounds, "batches are in round order")
    for b in batches:
        kept = [p for p in b["plans"] if p.get("kept")]
        timed = sorted(p["ms"] for p in b["plans"] if p["ms"] is not None)
        check(kept and all(p["ms"] is not None for p in kept) and max(p["ms"] for p in kept) <= timed[len(kept) - 1],
              "a batch keeps its fastest plans")
    last = batches[-1]["plans"]
    best = min(p["ms"] for p in last if p["ms"] is not None)
    if confirming:
        requested, chosen = confirming[0]["plans"]
        check(chosen["schedules"] == min((p for p in last if p["ms"] is not None), key=lambda p: p["ms"])["schedules"]
              and best <= 0.98 * last[0]["ms"],
              "the confirming batch times the last batch's fastest plan, which gained 2% there")
        kept = chosen if chosen.get("kept") else requested
        selected = kept
        check(close(requested["ms"], requested_ms) and close(kept["ms"] if kept is chosen else requested["ms"], selected_ms)
              and (kept is requested or chosen["ms"] <= 0.98 * requested["ms"]),
              "the selection is the confirmed plan, or the requested plan when the confirming batch did not confirm it")
    else:
        check(close(last[0]["ms"], requested_ms) and close(best if best <= 0.98 * last[0]["ms"] else last[0]["ms"], selected_ms),
              "the selection is the last batch's fastest, or the requested plan when that gained under 2%")
        selected = min((p for p in last if p["ms"] is not None), key=lambda p: p["ms"]) if best <= 0.98 * last[0]["ms"] else last[0]
    check(plan_source(trace, selected) == selected_source, "the selected plan's source is the kernel search_schedule returned")


def check_timeouts(trace, said):
    rejected = int(said[0])
    searches = trace.get("searches", [])
    check(len(searches) == 1, f"one schedule search is recorded: {len(searches)}")
    if len(searches) != 1:
        return
    check_source_tables(trace)
    batches = searches[0]["batches"]
    moved = {tuple(p["schedules"]): p for b in batches for p in b["plans"][1:]}
    check(searches[0]["rejected"] == rejected == len(moved) and all(p["ms"] is None for p in moved.values()),
          f"each moved plan is listed once, rejected: {len(moved)} of {rejected}")
    reasons = [p.get("rejected", "") for p in moved.values()]
    check(reasons and all("timed out after 1 ms" in reason for reason in reasons),
          f"each rejected plan says its compile timed out: {reasons[:1]}")
    check(all(plan_source(trace, p) for p in moved.values()), "each timed-out plan keeps the source it rendered to")
    check(all(b["plans"][0]["ms"] is not None and "rejected" not in b["plans"][0] for b in batches),
          "the requested plan, compiled before the search held compiles to 1 ms, is timed")


def check_interrupted(trace, said):
    measured, rejected = (int(word) for word in said)
    searches = trace.get("searches", [])
    check(len(searches) == 1, f"one schedule search is recorded: {len(searches)}")
    if len(searches) != 1:
        return
    check_source_tables(trace)
    q = searches[0]
    check((q["measured"], q["rejected"], q["complete"]) == (measured, rejected, False),
          f"its counts are the search's: {q['measured']}, {q['rejected']}, {q['complete']}")
    batches = q["batches"]
    check(len(batches) == 1 and batches[0].get("interrupted") and not batches[0].get("confirms"),
          f"the batch the budget ended is recorded, marked as interrupted: {[sorted(b) for b in batches]}")
    if len(batches) != 1:
        return
    plans = batches[0]["plans"]
    check(len({tuple(p["schedules"]) for p in plans}) == len(plans) == measured + rejected,
          f"each plan the batch compiled or rejected is listed once: {len(plans)} of {measured + rejected}")
    check(all(p["ms"] is None and not p.get("kept") for p in plans), "no plan of the batch is timed or kept")
    check(all(plan_source(trace, p) for p in plans), "each listed plan keeps its source")
    check(sum("rejected" in p for p in plans) == rejected, "the plans it rejected say why")


def check_staged_search(trace, said, running):
    """Kernel::compile's search of a kernel of several stages (viz_tests.cpp), against the tally it added to (staged.txt)."""
    kernel, searched, measured = (int(word) for word in said)
    k = next((k for k in trace["kernels"] if k["id"] == kernel), None)
    check(k is not None and k["stages"] > 1, f"the searched kernel #{kernel} is recorded with its stages")
    if k is None:
        return
    staged = [q for q in trace.get("searches", []) if q["kernel"] == kernel]
    stages = [q.get("stage") for q in staged]
    check(staged and all(q["done"] for q in staged) and None not in stages and len(set(stages)) == len(stages)
          and all(0 <= s < k["stages"] for s in stages),
          f"each stage's search is recorded once under the kernel, labeled by its stage: {stages}")
    counted = [q for q in staged if q["measured"] or q["cache_hit"]]
    check(len(counted) == searched and sum(q["measured"] for q in staged) == measured,
          f"the recorded stage searches are the ones the tally counted: {len(counted)} of {searched}, "
          f"{sum(q['measured'] for q in staged)} of {measured} plans")
    code = next((s for s in k["steps"] if s["kind"] == "code"), {})
    check(code.get("source") == running, "the kernel's source step is the source the search selected")
    schedule = next((s for s in k["steps"] if s["kind"] == "schedule"), {"stages": []})
    graph = next((s for s in k["steps"] if s["name"] == "stage graph"), {"nodes": []})
    drawn = [k["nodes"][i]["arg"] for i in graph["nodes"] if k["nodes"][i]["op"] == "STAGE"]
    check(drawn == [f"S{s['index']} {s['schedule']}" for s in schedule["stages"]],
          f"the stage graph draws the schedules the schedule step lists: {drawn}")


def check_values(trace, args):
    """viz::check under a name, and with --cc every stage's output of two training steps (viz_tests.cpp)."""
    values = trace.get("values", [])
    named = [v for v in values if v.get("name") == "some values"]
    check(len(named) == 1 and {k: named[0].get(k) for k in ("checks", "bad", "min", "max", "mean")} ==
          {"checks": 2, "bad": 2, "min": -4, "max": 3, "mean": -2} and named[0].get("first_bad", {}).get("check") == 1,
          f"a named check keeps its range, its latest mean and when it first was not finite: {named}")
    outputs = [v for v in values if "kernel" in v]
    if not args.cc:
        check(not outputs, "kernel outputs are checked only when asked")
        return
    names = {k["id"]: k["name"] for k in trace["kernels"]}
    check(outputs and all(v["kernel"] in names and v["checks"] == 3 for v in outputs),
          f"each stage's output is checked at each of its three runs: {[(names.get(v['kernel']), v['checks']) for v in outputs]}")
    bad = sorted((v for v in outputs if v["bad"]), key=lambda v: v["first_bad"]["ts"])
    fine = [v for v in outputs if not v["bad"]]
    check(fine and all(v["min"] <= v["mean"] <= v["max"] for v in fine), "finite outputs have a range around their mean")
    check(bad and "_log_" in names[bad[0]["kernel"]] and bad[0]["first_bad"]["check"] == 2,
          f"the first output that is not finite is the log stage's, at its second run: {[names[v['kernel']] for v in bad]}")


def series_key(e):
    return (e["cat"], e["lane"], e.get("kernel", 0), e.get("label", ""))


def check_rollups(trace):
    """While every event is listed, the rollups must be what the events add up to."""
    events, rollups, width = trace["events"], trace["rollups"], trace["bin_us"]
    check(trace["event_count"] == len(events) and trace["dropped_events"] == 0,
          f"this trace lists every event it recorded: {trace['event_count']} of {len(events)}")
    by_key = {}
    for e in events:
        by_key.setdefault(series_key(e), []).append(e)
    check(sorted(by_key) == sorted(series_key(r) for r in rollups), "one rollup per kind of event")
    end = max((e["ts"] + e["dur"] for e in events), default=0)
    check(end < width * 512 and (width == 1000 or end >= width * 256),
          f"bins are as narrow as 512 of them covering the run allow: {width} for {end}")
    for r in rollups:
        mine = by_key.get(series_key(r), [])
        durs = [e["dur"] for e in mine]
        where = f"rollup {series_key(r)}"
        check(r["count"] == len(mine), f"{where}: counts its events")
        if not mine:
            continue
        close = lambda a, b, slack=0.002: abs(a - b) <= slack * max(1, len(mine))
        check(close(r["total"], sum(durs)) and close(r["min"], min(durs)) and close(r["max"], max(durs)),
              f"{where}: total, shortest and longest")
        check(close(r["end"], max(e["ts"] + e["dur"] for e in mine)), f"{where}: its last event's end")
        check(r.get("failed", 0) == sum(e.get("failed", False) for e in mine), f"{where}: failures")
        bins = r["bins"]
        check([b[0] for b in bins] == sorted({b[0] for b in bins}) and all(0 <= b[0] < 512 for b in bins),
              f"{where}: bins in order, each once")
        check(sum(b[1] for b in bins) == len(mine), f"{where}: every event starts in one bin")
        check(close(sum(b[2] for b in bins), sum(durs), 0.002 * max(1, len(bins))), f"{where}: busy time adds up to its total")
        starts = {}
        for e in mine:
            starts.setdefault(int(e["ts"] // width), []).append(e["dur"])
        check({b[0]: b[1] for b in bins if b[1]} == {i: len(d) for i, d in starts.items()},
              f"{where}: each event counted in the bin it starts in")
        check(all(close(b[3], max(starts[b[0]])) for b in bins if b[1]), f"{where}: a bin's longest event")
        for name, value in r.get("details", {}).items():
            check(close(value, sum(e.get("details", {}).get(name, 0) for e in mine)), f"{where}: {name} adds up")


def check_long_run(trace):
    """1,200 "tick" scopes, 3 "rare" ones and 10,000 steps of "ramp" (viz_tests.cpp)."""
    kept = {}
    for e in trace["events"]:
        kept[e.get("label")] = kept.get(e.get("label"), 0) + 1
    check(kept == {"tick": 500, "rare": 3}, f"a kind of event keeps its first 500 one by one: {kept}")
    check(trace["event_count"] == 1203 and trace["dropped_events"] == 0,
          f"every event is counted and none is dropped: {trace['event_count']}, {trace['dropped_events']}")
    rollups = {r.get("label"): r for r in trace["rollups"]}
    tick = rollups.get("tick", {"count": 0, "bins": [], "total": 0, "min": 0, "max": 0})
    check(tick["count"] == 1200 and rollups.get("rare", {}).get("count") == 3, "rollups count every event")
    check(sum(b[1] for b in tick["bins"]) == 1200, "the bins hold every event, kept or not")
    check(0 <= tick["min"] <= tick["max"] <= tick["total"] and
          abs(sum(b[2] for b in tick["bins"]) - tick["total"]) <= 0.002 * max(1, len(tick["bins"])),
          "the rollup's times cover every event")
    ramp = trace.get("metrics", {}).get("ramp", {})
    check((ramp.get("stride"), ramp.get("steps"), len(ramp.get("points", []))) == (4, 10000, 2500),
          f"a metric past 4,096 steps keeps buckets of several steps: {ramp.get('stride')}, {ramp.get('steps')}")
    check(all(p[1:] == [4 * i + 1.5, 4 * i, 4 * i + 3, 0] for i, p in enumerate(ramp.get("points", []))),
          "each bucket holds the mean, lowest and highest of its steps")


def check_programs(kernels, events, backends):
    programs = [k for k in kernels if k["root_op"] == "program"]
    check(sorted(p["backend"] for p in programs) == backends,
          f"one entry per program: {[p['backend'] for p in programs]}")
    check(any(len(p["steps"]) > 1 for p in programs), "a planned program records its passes")
    for p in programs:
        where = f"program #{p['id']} ({p['backend']})"
        children = [k for k in kernels if k.get("parent") == p["id"]]
        names = [s["name"] for s in p["steps"]]
        check(names[:1] == ["program graph"], f"{where}: opens on its program graph: {names}")
        if len(names) > 1:
            rewrites = [s["name"] for s in p["steps"] if s["kind"] == "rewrite"]
            check(names == ["program graph", "tensor graph", "lowered", *rewrites, "partition", "stages"],
                  f"{where}: the program's passes in order: {names}")
            check([name for name, _ in p.get("passes", [])] == ["lower", "optimize", "plan", "stages"],
                  f"{where}: compiler passes: {p.get('passes')}")
            first, fused = (next(s for s in p["steps"] if s["name"] == name) for name in ("partition", "stages"))
            check(len(first["stages"]) >= len(fused["stages"]) > 0 and len(fused["stages"]) <= p["stages"],
                  f"{where}: {len(first['stages'])} stages before fusion, {len(fused['stages'])} after, {p['stages']} kernels")
        graph = p["steps"][0] if p["steps"] else {"nodes": []}
        stages = [p["nodes"][i] for i in graph["nodes"] if p["nodes"][i]["op"] == "STAGE"]
        check(p["stages"] == len(children) == len(stages) > 0,
              f"{where}: {p['stages']} stages, {len(children)} children, {len(stages)} STAGE nodes")
        check([n["arg"] for n in stages] == [c["name"] for c in children],
              f"{where}: STAGE nodes name the children in order")
        language = "CUDA" if p["backend"] == "CUDA" else "C"
        for i, c in enumerate(children):
            at = f"{where} stage {i}"
            check([s["name"] for s in c["steps"]] ==
                  ["schedule", "stage graph", "linearized IR", f"{language} source"],
                  f"{at}: steps {[s['name'] for s in c['steps']]}")
            rows = next((s["stages"] for s in c["steps"] if s["kind"] == "schedule"), [])
            check(len(rows) == 1 and rows[0]["schedule"] and rows[0]["reason"],
                  f"{at}: one schedule row with its kind and reason")
            if rows:
                check(c["name"] == f"kernel_stage_{i}_{rows[0].get('summary')}",
                      f"{at}: {c['name']} is named by its row's summary")
            code = next((s for s in c["steps"] if s["kind"] == "code"), {"launches": []})
            if language == "CUDA":
                check(code["launches"] and
                      all(l["grid"] > 0 and l["block"] > 0 for l in code["launches"]),
                      f"{at}: launches with their dimensions")
            else:
                check(any(e["cat"] == "run" and e.get("kernel") == c["id"] for e in events),
                      f"{at}: its runs land on it")
        if language == "C":
            check(any(e["cat"] == "compile" and e.get("kernel") == p["id"] for e in events),
                  f"{where}: its compile lands on it")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cc")
    args = parser.parse_args()
    out = Path(args.out)
    command = [str(Path(args.exe).resolve()), "--out", str(out)]
    if args.cc:
        command += ["--cc", args.cc, "--work-root", str(out / "jit")]
    run = subprocess.run(command, capture_output=True, text=True, timeout=600)
    print(run.stdout, end="")
    print(run.stderr, end="", file=sys.stderr)
    check(run.returncode == 0, f"intellect_viz_tests exited {run.returncode}")
    if not (out / "trace.json").exists():
        print("FAILED: no trace was written")
        return 1

    trace = json.loads((out / "trace.json").read_text(encoding="utf-8"))
    check(trace["version"] == 1, "trace version")
    kernels = trace["kernels"]
    by_scope = {}
    for k in kernels:
        validate_kernel(k)
        by_scope.setdefault(k["scope"].split("/")[-1], []).append(k)

    weird = '</script><b>"quoted"/inner'
    traced = [k for k in kernels if k["scope"] == weird]
    check(len(traced) == 3, f"three kernels under the escaped scope, got {len(traced)}")
    if traced:
        k = traced[0]
        names = [s["name"] for s in k["steps"]]
        check(names == ["tensor graph", "lowered", "const_fold", "const_fold",
                        "partition", "schedule", "stage graph", "linearized IR", "C source"],
              f"step sequence: {names}")
        steps = {s["name"]: s for s in k["steps"]}
        rewrites = [s for s in k["steps"] if s["kind"] == "rewrite"]
        check(k["rewrites"] == 2 and all("root" in s and "focus" in s for s in rewrites),
              "every rewrite has a snapshot and a focus node")
        check(rewrites[-1]["root"] == steps["schedule"]["root"] and
              set(rewrites[-1]["nodes"]) == set(steps["schedule"]["nodes"]),
              "the last rewrite snapshot equals the scheduled graph")
        folds = [k["nodes"][s["focus"]] for s in rewrites]
        check([(n["op"], n.get("arg")) for n in folds] == [("CONST", "1"), ("CONST", "2")],
              f"const_fold produced {folds}")
        check(k["status"] == "ok" and k["backend"] == "C", "kernel metadata")
        check(all(re.fullmatch(r"compiler/graph\.cpp:\d+", s.get("where", "")) and "CONST" in s.get("pattern", "")
                  for s in rewrites), f"a rewrite names its rule's place and pattern: {rewrites[0].get('where')}")
        passes = k.get("passes", [])
        check([name for name, _ in passes] == ["lower", "optimize", "plan", "render"], f"compiler passes in order: {passes}")
        check(all(us >= 0 for _, us in passes) and 0 < sum(us for _, us in passes) <= k["dur"],
              f"pass times fit in the kernel's {k['dur']}: {passes}")
        merged = [(c["rule"], k["nodes"][c["node"]].get("arg"), k["nodes"][c["into"]].get("arg"))
                  for c in steps["lowered"]["changes"]]
        check(merged == [("duplicate", "0.5", "0.5")] * 2, f"lowering merged the repeated constants: {merged}")

    fusion = by_scope.get("fusion", [])
    check(len(fusion) == 1, "one kernel for fusion")
    if fusion:
        k = fusion[0]
        stages = lambda kind: [sorted(k["nodes"][i]["op"] for i in stage["nodes"])
                               for stage in next(s for s in k["steps"] if s["kind"] == kind)["stages"]]
        check(stages("partition") == [["MATMUL"], ["ADD", "CONST", "MAXIMUM"]],
              f"the planner starts from the matmul and its epilogue apart: {stages('partition')}")
        check(stages("schedule") == [["ADD", "CONST", "MATMUL", "MAXIMUM"]],
              f"and fuses them into one stage: {stages('schedule')}")
        scalar = [stage for stage in next(s for s in k["steps"] if s["kind"] == "schedule")["stages"] if stage["schedule"] == "scalar"]
        check(all("nests" not in stage and "transforms" not in stage for stage in scalar),
              "a stage without transformations lists no nests")

    lowering = by_scope.get("lowering", [])
    check(len(lowering) == 1, "one kernel for lowering")
    if lowering:
        k = lowering[0]
        lowered = next(s for s in k["steps"] if s["name"] == "lowered")
        changes = [(c["rule"], k["nodes"][c["node"]]["op"], k["nodes"][c["into"]]["op"]) for c in lowered["changes"]]
        check(sorted(changes) == [("detach", "DETACH", "MATMUL"), ("duplicate", "MATMUL", "MATMUL")],
              f"lowering drops the detach and merges the second matmul: {changes}")
        check(len({c["into"] for c in lowered["changes"]}) == 1, "both lowered to the first matmul's node")
        kept = {k["nodes"][i]["id"] for i in lowered["nodes"]}
        check(all(k["nodes"][c["node"]]["id"] not in kept for c in lowered["changes"]),
              "a Tensor lowering changed has no node of its own in the lowered graph")

    cuda = by_scope.get("cuda", [])
    check(len(cuda) == 1, "one CUDA kernel")
    if cuda:
        sched = next(s for s in cuda[0]["steps"] if s["kind"] == "schedule")
        tiled = sched["stages"][0]
        names, nests = tiled.get("transforms", []), [n.splitlines() for n in tiled.get("nests", [])]
        check("+".join(names) == tiled["schedule"] and len(nests) == len(names) + 1,
              f"a stage lists its transformations and a nest for each: {names}, {len(nests)} nests")
        check(nests[:1] == [["loop    extent 262144  stride 1", "reduce  extent 512  stride 1"]],
              f"the untransformed nest is one loop over outputs and one over steps: {nests[:1]}")
        check(names[:1] == ["split(0,512)"] and nests[1:2] == [["loop    extent 512  stride 512", "loop    extent 512  stride 1",
                                                                "reduce  extent 512  stride 1"]],
              f"a split cuts the loop in two and leaves the reduce axis its line: {nests[1:2]}")
        check(all(len(after) == len(before) + 1 for before, after in zip(nests, nests[1:])),
              "each transformation of the tile adds one axis")
        check(any(line.startswith("shared") for line in nests[-1]) and not any(line.startswith("shared") for line in nests[-2]),
              f"the last nest is the stage's own, with its shared axis: {nests[-1]}")
        check(any(s["schedule"].startswith("split(0,512)+local(0,16)+unroll(0,4)") and
                  s["schedule"].endswith("share(6,16)") and
                  s["reason"].startswith("strict 64x64x16 register-tiled matmul")
                  for s in sched["stages"]), "the CUDA plan has a tiled matmul stage")
        code = next(s for s in cuda[0]["steps"] if s["kind"] == "code")
        check(code["lang"] == "cuda" and code["launches"], "CUDA source has launches")

    wgsl = by_scope.get("wgsl", [])
    check(len(wgsl) == 1 and wgsl[0]["backend"] == "WGSL", "one WGSL kernel")

    def note(kernels):
        return next(s for s in kernels[0]["steps"] if s["kind"] == "linear").get("note", "")
    tree = by_scope.get("cuda tree", [])
    check(len(tree) == 1, "one CUDA tree kernel")
    if tree and cuda and wgsl:
        sched = next(s for s in tree[0]["steps"] if s["kind"] == "schedule")
        check([s["schedule"] for s in sched["stages"]] == ["group(1,32)+group(1,8)"],
              f"the CUDA tree's schedule is its groups: {sched['stages']}")
        check("Grouped stages" in note(tree), "grouped stages carry the IR note")
        ragged = by_scope.get("cuda ragged", [])
        check(len(ragged) == 1 and note(ragged) == "", "a padded tile is the program the renderer writes out")
        if ragged:
            stages = next(s for s in ragged[0]["steps"] if s["kind"] == "schedule")["stages"]
            check(any(s["schedule"] == "split(0,517)+pad(1,64)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)"
                                       "+unroll(3,4)+share(6,16)" for s in stages),
                  "a tile pads the rows and columns it does not divide")
        check(note(cuda) == "", "a tile of transformations is the program the renderer writes out")
        check(note(wgsl) == "", "a scalar WGSL stage is the program the renderer consumes")

    empty = by_scope.get("empty stage", [])
    check(len(empty) == 1, "one kernel with an empty stage")
    if empty:
        check([name for name, _ in empty[0].get("passes", [])] == ["lower", "plan", "render"],
              f"an unoptimized kernel has no optimize pass: {empty[0].get('passes')}")
        sched = next(s for s in empty[0]["steps"] if s["kind"] == "schedule")
        check([s.get("entry") for s in sched["stages"]] ==
              ["kernel_stage_0", None, "kernel_stage_1", "kernel_stage_2"],
              f"an empty stage has no entry and takes no number: {sched['stages']}")

    nans = by_scope.get("nan payloads", [])
    check(len(nans) == 1, "one kernel with two NaN payloads")
    if nans:
        lowered = next(s for s in nans[0]["steps"] if s["name"] == "lowered")
        consts = {nans[0]["nodes"][i].get("arg") for i in lowered["nodes"]}
        check({"nan(0x7fc00001)", "nan(0x7fc00002)"} <= consts,
              f"NaN constants keep their payloads apart: {sorted(a for a in consts if a)}")

    failing = by_scope.get("failing", [])
    check(len(failing) == 1 and failing[0]["status"] == "failed", "a throwing generate is recorded as failed")

    deep = by_scope.get("deep", [])
    check(len(deep) == 1, "one deep kernel")
    if deep:
        rewrites = [s for s in deep[0]["steps"] if s["kind"] == "rewrite"]
        check(len(rewrites) == 3000 and all(s["name"] == "const_fold" for s in rewrites),
              f"3000 const_fold rewrites, got {len(rewrites)}")
        kept = sum("root" in s for s in rewrites)
        check(0 < kept < len(rewrites), f"snapshots stop at the budget ({kept} kept)")

    events = trace["events"]
    check_programs(kernels, events, ["C", "CUDA"] if args.cc else ["CUDA"])
    ids = {k["id"] for k in kernels}
    check(all(e["kernel"] in ids for e in events if e["cat"] == "codegen"),
          "codegen events name recorded kernels")
    check(any(e["cat"] == "scope" and e["label"] == "cuda" for e in events), "scopes are timed")
    if args.cc:
        jit = by_scope.get("jit", [])
        check(len(jit) == 1, "one JIT kernel")
        if jit:
            mine = [e for e in events if e.get("kernel") == jit[0]["id"]]
            cats = sorted(e["cat"] for e in mine)
            check(cats == ["codegen", "compile", "run", "run"], f"JIT kernel events: {cats}")
            check(all(e["lane"] == "CPU" for e in mine if e["cat"] != "codegen"), "runs on the CPU lane")

    page = (out / "trace.html").read_text(encoding="utf-8")
    match = re.search(r'<script id="trace" type="application/json">(.*?)</script>', page, re.S)
    check(match is not None, "the page embeds the trace")
    if match:
        embedded = json.loads(match.group(1))
        check([k["id"] for k in embedded["kernels"]] == [k["id"] for k in kernels],
              "the page embeds the same kernels")

    check_exit_server(str(Path(args.exe).resolve()))
    check_thread_limit(str(Path(args.exe).resolve()), out)
    check_busy_ports(str(Path(args.exe).resolve()), out)
    check_browser(str(Path(args.exe).resolve()), out)
    check_child_releases_port(str(Path(args.exe).resolve()), out)
    check_child_releases_relay_connection(str(Path(args.exe).resolve()), out)

    limit = json.loads((out / "limit.json").read_text(encoding="utf-8"))
    ids = {k["id"] for k in limit["kernels"]}
    check(len(ids) == 2000 and limit["dropped_kernels"] == 7 + 9 + 1,
          f"{len(ids)} entries kept, {limit['dropped_kernels']} dropped at the limit, "
          "a generate() past it is dropped once, and compiles of dropped stages drop nothing more")
    check(all(k.get("parent", k["id"]) in ids for k in limit["kernels"]),
          "no stage is written without its program")
    last = [k for k in limit["kernels"] if k["root_op"] == "program"][-1]
    check(last["stages"] == 8 and
          sum(k.get("parent") == last["id"] for k in limit["kernels"]) == 1,
          "the program at the limit keeps one of its 8 stages")
    kept = [k for k in limit["kernels"] if k.get("parent") == last["id"]]
    check(len(kept) == 1 and kept[0]["compiled_ids"] == [1],
          f"a compile lands on the stage the limit kept: {[k['compiled_ids'] for k in kept]}")

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8")).get("metrics", {})
    accuracy = metrics.get("accuracy", {}).get("points", [])
    check([v for _, v in accuracy] == [0.25, None, 0.75], f"metric points keep their order, and NaN is null: {accuracy}")
    check([t for t, _ in accuracy] == sorted(t for t, _ in accuracy) and all(t > 0 for t, _ in accuracy),
          "metric points carry the time they were recorded")
    check({k: metrics.get("accuracy", {}).get(k) for k in ("stride", "steps", "from")} == {"stride": 1, "steps": 3, "from": 0},
          f"a short metric keeps every step: {metrics.get('accuracy')}")
    check([v for _, v in metrics.get("tiny", {}).get("points", [])] == [1.25e-06],
          f"a small value keeps its digits: {metrics.get('tiny')}")
    if args.cc:
        losses = [v for _, v in metrics.get("loss", {}).get("points", [])]
        check(len(losses) == 3 and all(abs(a - b) < 1e-4 for a, b in zip(losses, [5, 3.2, 2.048])),
              f"a training step records its loss at each call: {losses}")
    check(sorted(metrics) == (["accuracy", "loss", "loss 2", "tiny"] if args.cc else ["accuracy", "tiny"]),
          f"one series per metric name: {sorted(metrics)}")
    check_values(json.loads((out / "metrics.json").read_text(encoding="utf-8")), args)
    if args.cc:
        check_search(json.loads((out / "metrics.json").read_text(encoding="utf-8")), (out / "search.txt").read_text().split(),
                     (out / "search.c").read_text(encoding="utf-8"))
        check_staged_search(json.loads((out / "metrics.json").read_text(encoding="utf-8")), (out / "staged.txt").read_text().split(),
                            (out / "staged.c").read_text(encoding="utf-8"))
        check_timeouts(json.loads((out / "timeouts.json").read_text(encoding="utf-8")), (out / "timeouts.txt").read_text().split())
        check_interrupted(json.loads((out / "interrupted.json").read_text(encoding="utf-8")),
                          (out / "interrupted.txt").read_text().split())

    check_rollups(trace)
    check_run(trace.get("run", {}), args)
    check_long_run(json.loads((out / "long.json").read_text(encoding="utf-8")))

    for name in ("empty.json", "cleared.json"):
        check(json.loads((out / name).read_text(encoding="utf-8"))["kernels"] == [], f"{name} has no kernels")

    print("PASSED" if not failures else f"FAILED ({failures} failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
