# Why gpt2_chat's worker did not load once in webgpu.pages (#188)

On 2026-11-23 `webgpu.pages` failed once on anja, in a
`ctest --parallel 4 -L '^(webgpu|examples|tools|cuda)$'` run with
`codegen.fuzz.cuda` and `codegen.fuzz.nerve` beside it:

```
AssertionError: gpt2_chat without its files: status 'Error: the worker did not load', expected 'Error: Cannot load'...
```

That is the first case after Chromium starts. The test took 1.94 s, as a pass
does, printed no server traceback, and `chromium.log` was empty. This
directory records the attempts to reproduce it and the experiments that
narrow where it can come from. It did not fail again. `webgpu.pages` now
prints the evidence that names the file and the layer
(`docs/testing.md`, `webgpu.pages`).

## What the page does

`gpt2_chat/index.html` fetches `worker.js`, `intellect-webgpu.js` and
`tokenizer.js` with `cache: 'no-cache'`, ignores the results, and then
starts the module worker. The worker reads `worker.js` and `tokenizer.js` from
Chromium's cache. It asks the server for `intellect-webgpu.js` again, because
the test copies the runtime with `shutil.copy`, which gives it a new
modification time, so the cached copy is stale at once and the server answers
304. A worker whose script or import fails to fetch, parse or link fires a
plain `Event` with no message, and the page prints its fallback "the worker
did not load". An empty or syntactically broken `intellect-webgpu.js` gives
the same event.

## Experiments

`probe.py` loads gpt2_chat alone, one Chromium at a time, while its server
misbehaves in one way (`probes.txt`):

- 30 fault configurations, 3 attempts each: a 404, a close with no
  response, a reset, a body cut in half or a 3 s delay, on each of the three
  files, on the prefetch or on the worker's own request. Every fault on a
  prefetch fired and was absorbed. The worker never asked again for
  `worker.js` or `tokenizer.js`, so those faults never fired. It asked again
  for `intellect-webgpu.js` in 12 of 15 attempts, and each 404, close, reset
  or truncation of that request that fired (10 of 10) gave "the worker did not
  load". A 3 s delay did not.
- A prefetch whose body arrives over 1 s, so that the worker asks for the
  same URL while the first response is still arriving: 15 of 15 loads pass.
- A full garbage collection every millisecond while the page loads, to drop
  the unread prefetch responses: 20 of 20 pass, as 20 of 20 do without it.

`inject.py` runs the real test with one server fault:

- No accept for 2 s before the 3rd, 6th or 7th connection, as a starved
  accept loop would: each passes, about 2 s slower (3.9 s). Chromium opens
  at most 6 connections to one host (`max_sockets_per_group` in its NetLog),
  and Linux queues backlog + 1 = 6 finished connections for the server's
  listen backlog of 5, so Chromium cannot overflow it. With
  `tcp_abort_on_overflow` at 0, an overflow would delay, not fail.
- Closing the worker's request for `/gpt2_chat/intellect-webgpu.js` with no
  response reproduces the failure, and the test now prints
  `gpt2_chat/intellect-webgpu.js ERR_EMPTY_RESPONSE` from the NetLog with no
  matching line in the server's log.
- Serving that file as `text/plain` also reproduces it, with 200 and 304 in
  the server's log and no net error. Chromium's log then names the MIME type
  in a `CONSOLE` line. A runtime with a syntax error, or an empty one, gives
  the same status and leaves no such line.

A headless Chromium left on `about:blank` for 5 minutes with a NetLog logged
no network change while `ip monitor` showed two IPv6 address refreshes on the
Wi-Fi interface, so the routine address events on anja do not make Chromium
drop requests.

## Reproduction

`sitting.sh` runs a page test many times, each with a fresh profile, while
the CUDA and Nerve fuzzers, `webgpu.loader` and the examples run beside it.
`chromium-logged.sh` adds Chromium's log and a NetLog to a test that does not
ask for them. Every attempt here ran the unchanged test from `b8f85e1a`
(`git show b8f85e1a:tests/webgpu/test_pages.py > /tmp/test_pages_b8f85e1a.py`)
on anja (Ryzen 7 7800X3D, RTX 5070, Chromium 141.0.7390.37), under the quiet
lock (shared) and the GPU lock (`sittings.txt`):

| Sitting | Conditions | Attempts | Failed |
| --- | --- | --- | --- |
| S0 | the failing ctest command, Chromium's files evicted from the page cache first | 1 | 0 |
| S1 | load 1: fuzzers, examples, a 2 GB fsync writer, Chromium evicted before each attempt (10 to 49 s each) | 11 | 0 |
| S2 | load 1, stopped at 13 minutes | 32 | 0 |
| S3 | load 2: fuzzers and examples, warm Chromium, as in the failing run (one-minute load 5.2 to 12.6) | 120 | 0 |
| S4 | load 2, 4 copies at once (one-minute load 5.4 to 15.8) | 120 | 0 |

That is 284 attempts with no failure. S1 stopped after 11 attempts for another
thread's timer.

On user1pc (i7-12700, RTX 3060 Ti, driver 575.57.08, Google Chrome
157.0.8103.38), the instrumented test at `8e8c4ece` ran 200 times in 896 s,
each in a fresh scratch directory, with no failure. It ran under the shared
quiet lock but not the GPU lock, beside 251 back-to-back runs of the GPU
fuzzers from PR #324. Those fuzzers failed at their first case on that
machine, so each lasted 3 to 4 s. The test's neighbour was therefore a stream
of short GPU compiles and launches, lighter than full fuzz runs. On both
machines, with two browsers, that makes 484 attempts and no failure.

```sh
export CHROMIUM=~/.cache/ms-playwright/chromium-1194/chrome-linux/chrome
git show b8f85e1a:tests/webgpu/test_pages.py > /tmp/test_pages_b8f85e1a.py
flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
    benchmarks/2026-11-24-pages-worker-load/sitting.sh S3 120 2 /tmp/test_pages_b8f85e1a.py 1
python3 benchmarks/2026-11-24-pages-worker-load/probe.py "$CHROMIUM" 1 fault close intellect-webgpu.js 2
```

## What is left

What the evidence does not rule out is a connection-level failure of the
worker's request for `intellect-webgpu.js` that the server never saw or never
answered, or a failure in Chromium's parse, link or cache of that module.
Nothing in the server explains it: a handler exception or a thread that
could not start prints a traceback (none was printed), each request gets its
own connection (HTTP/1.0), and the files were copied before Chromium started,
with no agent writing them during that run. The next failure prints which of
these it was.
