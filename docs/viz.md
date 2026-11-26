# Visualizing compilation

intellect can record how every kernel is built and when it runs, then show it
in a single HTML page that lets you step through it, like tinygrad's `VIZ=1`.
The page is self-contained, so it also works offline as a saved file.

## Record a program

With the Intellect CLI, add `--viz` to your C++ file or built-in target:

```sh
intellect program.cpp --viz
intellect run matmul --viz
intellect profile program.cpp --viz
```

No source changes or shell environment setup are needed. The option works
before or after the target and overrides the inherited `VIZ` value for that
invocation. Use `--no-viz` to disable environment-driven tracing. Both flags
take no value. To pass these arguments to your program, put
them after `--`. The separator also passes through if it follows the target.
With `emit`, `bench`, `inspect`, or `profile`, the CLI prints the command's
output first and then serves the viewer; set `VIZ_PATH` to save it instead.

Set `VIZ=1` when you run any program that uses intellect. When the program
exits normally, it serves the viewer on a local port and opens your browser:

```sh
VIZ=1 intellect examples/training/mnist.cpp
# viz: serving 9 kernels and 100028 events at http://127.0.0.1:8000/ (Ctrl+C to stop)
```

In PowerShell, set `$env:VIZ = "1"` first. The program keeps serving until you
press Ctrl+C. The server only listens on 127.0.0.1 and answers only requests
addressed to `127.0.0.1` or `localhost`, so a web page cannot read the trace
through a host name of its own. To open the viewer from another computer, use a
[relay](#view-from-another-computer). If the server cannot start, for example
because every port it may take is in use, the program saves the viewer to a
file in a new temporary directory and prints its path. These variables adjust
it:

| Variable | Effect |
| --- | --- |
| `VIZ_PORT` | Port to try first (default 8000). If it is taken, the next free one of the following 19 is used; `0` lets the system pick. |
| `VIZ_BROWSER=0` | Do not open a browser; visit the printed URL yourself. |
| `VIZ_CHECK=1` | Also check every kernel's and CPU stage's output for values that are not finite; see [checked values](#checked-values). |
| `VIZ_RELAY` | Send the trace to this [relay](#view-from-another-computer), such as `http://relay-host:8800` or `https://relay.example.com`, instead of serving it: [live](#live-runs) while the program runs, and complete when it exits. |
| `VIZ_RELAY_KEY` | The key of a relay that [asks for one](#access-and-https). |
| `VIZ_PATH` | Write the page to this file and exit instead of serving. A path ending in `.json` writes the raw trace, which the viewer's **Open trace** button (or drag and drop) can load later. |

`VIZ=0` or an unset `VIZ` leaves tracing off. The server also answers
`/trace.json` with the raw trace.

### View from another computer

When a program runs on a remote server, a relay lets you open its viewer in
your own browser by typing a code. Start one with `intellect relay` on any
machine that both the server and your browser can reach, such as your
desktop with a forwarded port or a small VPS:

```sh
intellect relay
# relay: listening on 0.0.0.0:8800 (Ctrl+C to stop)
# relay: 0 runs in /home/you/.cache/intellect/relay; a run stays 30 days after its last chunk, 1024 MiB in all
# relay: on the machines that run intellect, set VIZ_RELAY to http://192.168.1.20:8800
```

On the server that runs your programs, set `VIZ_RELAY` once, for example in
`~/.bashrc`, and use `--viz` as usual:

```sh
export VIZ_RELAY=http://relay-host:8800
intellect train.cpp --viz
# viz: live at http://relay-host:8800/K7F2-29QX
#      or enter K7F2-29QX at http://relay-host:8800/
# ...
# viz: uploaded 26 kernels and 24080 events; open http://relay-host:8800/K7F2-29QX
#      or enter K7F2-29QX at http://relay-host:8800/
```

The program sends its trace to the relay and returns at exit instead of
serving it. A run that lasts more than a second is **live**: the link is
printed while the program runs, and the viewer adds kernels, runs and
timeline events as they are recorded, every two seconds or so. See
[live runs](#live-runs). A shorter run uploads once, at exit.
Follow the link, or open the relay's address: its page lists every stored
run, pinned runs first and then the rest, each newest first, with the
program's file, its kernel and event counts, how long it took, its size, age
and the address that uploaded it, its command line, commit, branch and GPU
(or CPU), and its first eight top-level kernels. The command line, commit and
device are what tell two runs of one program apart. Every row is one size: a
command line or a list of kernels longer than the row is cut at its edge,
and **Show more** opens that row to all of it. Click a run to open
its viewer, or a kernel to open the viewer on that kernel. In the viewer,
click **intellect viz** to return to the runs. The list updates every five
seconds. The page also takes a code, in any case and with or without the
dash. With `emit`, `bench`, `inspect` or `profile`, the CLI uploads after
printing the command's output. If the upload fails, the run saves the viewer
to a temporary file and prints its path, so the trace is not lost.

Each run in the list has three actions, shown when the pointer is over the
run or the keyboard's focus is in it:

- **Pin** keeps a run: a pinned run is listed first, never expires and is
  never dropped to make room. **Unpin** undoes it.
- **Rename** gives a run a name of up to 80 bytes, which becomes its title;
  the program's file moves to the line below. Saving an empty name removes it.
- **Delete** removes a run and its files from the relay, after asking once.

#### Live runs

While a live run is going, the dot in its viewer's pill is green and pulses,
and its row in the relay's list says **live**. The dot is red for a stopped
run and blue for one that ended. The viewer keeps the selected kernel, step and node as updates
arrive, and redraws the step on screen only when its kernel changes. A
timeline showing the whole run grows with it; a zoomed or panned timeline
stays where it is. When the program exits normally, the run ends under the
same code and link.

- **Crashes:** a live run keeps what it had sent. If the program stops
  without ending the run, as after a crash or `std::quick_exit`, the relay
  marks it **stopped** 30 seconds later.
- **Network trouble:** if the relay cannot be reached, or answers that it
  is busy (503, or 502 or 504 from a proxy in front of it), the program keeps
  recording, says so once, and sends what the relay lacks when it answers
  again.
- **A relay restart:** the relay keeps a live run and its token on disk, so
  a program that is still running goes on with the same run, code and link
  when the relay is back. Until the program sends again the run shows as
  stopped.
- **A lost run:** if the relay no longer has the run, because it was deleted
  or expired, or has no room for it, live viewing ends and the whole trace
  uploads at exit under a new code.
- **What is not live:** `emit`, `bench`, `inspect` and `profile` with `--viz`
  upload once, after the command's output. `viz::serve()` ends a live run, so
  what the program records after it is not sent.
- **Cost:** one background thread sends only what was recorded since its last
  send: new kernels and listed events, and the summaries and metric buckets
  that changed. Recording waits while that is written, so a send that takes long
  makes the next one wait longer, up to 30 seconds; in between, the program
  still tells the relay every 10 seconds that it is running. A large trace is
  redrawn less often in the browser.
- **Space on the relay:** the changed summaries a long run keeps sending would
  add up there, so every 300 sends (ten minutes or more) the program sends its
  whole trace as a checkpoint and the relay drops what it held of the run
  before. A run's space on the relay stays near a few times its trace's size
  however long it lasts.

The relay keeps runs on disk, so they are still there after it restarts.
These options set where and for how long:

| Option | Effect |
| --- | --- |
| `--dir DIR` | Where runs are kept. The default is `relay` in the user cache directory: `~/.cache/intellect/relay` on Linux (or under `$XDG_CACHE_HOME`), `~/Library/Caches/intellect/relay` on macOS, `%LOCALAPPDATA%\intellect\cache\relay` on Windows. One relay uses a directory at a time; a second one refuses to start. |
| `--keep-days N` | A run is removed N days after its last chunk (default 30). `0` keeps runs until they are deleted or space runs out. |
| `--max-mb MB` | Disk space for every run's chunks together (default 1024). When a new chunk would pass it, the oldest runs go first. |
| `--host`, `--port` | Where the relay listens (default `0.0.0.0` and 8800). |
| `--stop-after SEC` | How long a live run may send nothing before it counts as stopped (default 30). A running program sends at least every 10 seconds. |
| `--notify URL` | Where to send a [notice](#notices) about a run. |

Pinned runs are never removed for age or space. If the pinned runs and the
run being written leave no room for a chunk, the relay refuses the upload
with a message that says so, and the program saves its viewer to a file as
for any failed upload.

#### Notices

Start the relay with `--notify URL` and it tells that URL when:

- a run that took ten seconds or more **finishes**. Shorter runs end without
  a word;
- a live run **stops** without finishing: its program sent nothing for
  `--stop-after` seconds, as after a crash or a lost machine;
- a run first has a value that is **not finite**: an output or a name that a
  [check](#checked-values) found one in, or else a training step's loss.

Each is one `POST` whose body is a line or two of text (what happened, the
run's code, and its command line) and whose `Title` header is a short
subject such as `finished: train.cpp`. That is the form
[ntfy](https://ntfy.sh) takes, so a topic URL works as it is and reaches a
phone:

```sh
intellect relay --notify https://ntfy.sh/my-topic-name
```

Each is said once per run, and what a run had come to before the relay
started is not said again. The run's list also marks a run with a value
that is not finite. A notice names the program and its command line, so send
it only where those may be read: an ntfy topic is open to anyone who knows
its name. `https://` URLs are sent with the `curl` command.

Each run is a directory `runs/CODE` under `--dir` with two files.
`meta.json` holds the run's code, the token of a live run, its times, the
uploader's address and summary, and its name and pin. `chunks` holds the
trace as the chunks that arrived, each written as its length in bytes, a
newline, the chunk and a newline. The relay only appends to `chunks`; if it
stops in the middle of writing one, the incomplete chunk is cut off when it
next starts, and the program sends it again. A request gets 10 seconds to
send its headers and 130 seconds in all, so slow senders cannot hold the
relay's 64 connections; an upload at exit that needs longer saves its viewer
to a file instead.

The list shows what each upload says about itself, so another uploader can
mislabel its own run. Only the program that started a live run can add to it.
`VIZ_RELAY` may carry a path prefix, such as a proxy that forwards
`https://proxy/viz` to the relay; open the relay's page there with a trailing
slash, `https://proxy/viz/`.

#### Access and HTTPS

Without a key a relay is open: anyone who can reach it can upload traces,
view every run, including your kernels' generated source, and rename, pin and
delete runs. It says so when it starts. Run an open relay only where every
machine that can reach it is yours. A page on another website cannot upload
through a visitor's browser, because the relay takes only uploads sent as
`application/json`. Such a page can still read and change runs through a
name of its own that it points at the relay's address, so give a key to a
relay that browsers on its network can reach. `intellect relay --private` lists
nothing: a run then opens only by its code or link, and none can be renamed,
pinned or deleted from the page.

To make the relay ask for a key, give it one of 16 characters or more, on the
first line of a file or in its environment. There is no option that takes the
key itself, because other users of the machine can read a command line:

```sh
head -c 24 /dev/urandom | base64 > relay.key && chmod 600 relay.key
intellect relay --key-file relay.key
# or: INTELLECT_RELAY_KEY="$(cat relay.key)" intellect relay
```

- **Programs** send the key from `VIZ_RELAY_KEY`, so set it beside
  `VIZ_RELAY`. An upload without the key, or with a wrong one, is refused: the
  program says that the relay needs `VIZ_RELAY_KEY` or did not accept it, and
  saves its viewer to a file as for any failed upload.
- **Browsers** get a page that asks for the key in place of every page and
  run. Entering it sets a cookie that lasts 30 days, and the browser goes on
  to the page it asked for. The cookie is made from the key, so it still works
  after the relay restarts, and giving the relay another key logs every
  browser out. It is not sent when a link is followed from another website,
  so such a link asks for the key again.
- A wrong key is answered a second late, and the relay's log names the
  address that sent it. Behind a proxy on the relay's machine, that is the
  last address in the `X-Forwarded-For` header the proxy adds; the relay
  reads that header only from its own machine.

The relay itself speaks plain HTTP, where the key, the cookie and every trace
can be read on the network between the machines. Across the internet, let the
relay listen only on its own machine and put a reverse proxy that adds HTTPS
in front of it. With [Caddy](https://caddyserver.com/), which gets the
certificate for a public name itself, this `Caddyfile` is enough:

```
relay.example.com {
	reverse_proxy 127.0.0.1:8800
}
```

```sh
intellect relay --host 127.0.0.1 --key-file relay.key
caddy run --config Caddyfile
```

Then the programs use the proxy's address:

```sh
export VIZ_RELAY=https://relay.example.com
export VIZ_RELAY_KEY="$(cat relay.key)"
```

A proxy that sets `X-Forwarded-Proto: https`, as Caddy does, makes the login
cookie one that browsers send over HTTPS only. intellect links no TLS library:
for an `https://` relay the program runs the `curl` command for each upload,
so `curl` must be installed where the program runs, and the program says so
if it is not. The key and the trace reach `curl` in files only you can read,
not on its command line. `curl`'s environment variables apply, such as
`CURL_CA_BUNDLE` for a certificate your own authority signed and
`https_proxy`; `~/.curlrc` is not read. `http://` relays need no `curl`.

Click **Download** in the viewer to save the loaded trace and viewer together
as `intellect-viz.html`. Open that file in your browser later to inspect the run
without rerunning the program or keeping the server running. The file works
offline and includes the profile when recorded. If you load a different run
with **Open trace** or drag and drop, **Download** saves that run.

To control recording from code instead:

```cpp
#include "intellect.hpp"

viz::enable();                     // start recording
{
  viz::Scope scope("forward");     // labels kernels and times this block
  auto kernel = Kernel::compile(model_output, Device::cpu());
  kernel.run();
}
viz::metric("accuracy", 0.93);     // a point on the Metrics tab's "accuracy" chart
viz::param("lr", 0.002);           // a setting listed in the run's details
viz::save("forward.html");         // or "forward.json"
viz::serve();                      // or serve it: 127.0.0.1:8000 until Ctrl+C
```

`viz::enable()` alone never serves or writes anything; call `viz::serve()` or
`viz::save()`, and `viz::clear()` to drop what was recorded. Scopes nest:
kernels generated inside `Scope("train")` and then `Scope("loss")` are labeled
`train/loss`. `nn::Optimizer::compile` times its compilation as
`optimizer compile`, and every `TrainStep` call is timed as `train step`. With
the LLVM or assembly backend, the step labels its kernels `loss`,
`param 0 grad`, `param 0 update 0` and so on. On CPU with the C backend, and
on CUDA, the step is one [program](#stages-and-programs) instead. The timeline shows one
`compile` event for the program inside `optimizer compile`. Inside
`train step`, the CPU shows a `run` event per stage, named by its stage, and
CUDA shows one `run` event per call, on `CUDA device N`, without per-stage
runs. [viz.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/viz.cpp) records a few kernels
and serves the page, or writes it to FILE with
`intellect examples/basics/viz.cpp FILE`.

## What the page shows

A pill beside the page's name says where the page comes from, and the browser
tab's title repeats it: **local** for the program's own server, **remote** with
its code for a [relay](#view-from-another-computer), and **saved file** for a
saved or downloaded viewer, or a trace loaded with **Open trace**.

The **Kernels** tab lists one entry per `generate()` call, including those made
by `Kernel::compile`, `JitKernel::compile` and `CudaJitKernel::compile`, and
one per [program](#stages-and-programs). Select a kernel to see its steps:

| Step | Shows |
| --- | --- |
| tensor graph | The `Tensor` expression as you built it, one node per `Tensor`. |
| lowered | The IR graph after lowering: identical subexpressions are merged, and `detach`, identity reshapes, permutes, expands and windows, and reductions over no axes disappear. The side panel lists the graph as code, with the Tensor graph's lines that lowering removed marked `-` and the lines it wrote instead marked `+`, and then each Tensor that lost its node with the node it lowered to. |
| *rule name* | One step per optimization rewrite, such as `const_fold`, showing the whole graph after that rewrite. Nodes the rule produced are tagged NEW. The side panel names what the rule matches and where it is written, such as `compiler/graph.cpp:713`, lists the graph as code with the rewrite's lines marked, and shows the matched node and its replacement as a diff. |
| partition | The stages the planner starts from, before it fuses any: one for each operation that needs a loop of its own, and one for each value several of them read. Nodes are labeled by stage, and the side panel lists the stages as code, a line for each with the value it stores and the nodes it computes. |
| schedule | The optimized graph with each node labeled by the stage that computes it (`S2`, or `S2→buf5` for the node a stage writes), plus tables of stages, their schedules and reasons, and buffers. The side panel starts with what fusion did: the stages as code, with the partition's lines that fusion removed marked `-` and the stages it made marked `+`. Under the tables, **Loop transformations** shows how each stage's schedule built its [loop nest](performance.md): the untransformed nest, an axis to a line, then each transformation such as `split(0,512)` with the axes it replaced. Select a stage in the table to see only its own. |
| stage graph | Stages and input buffers as one graph, an edge per buffer a stage reads. |
| linearized IR | The scalar program the renderers consume, grouped by stage. A note says when a GPU stage with groups, or a CUDA tree-row, CUDA scatter or WGSL attention stage, is rendered from the stage plan instead. Hover an instruction to tint its operands and users; click a `%ref` to jump to it. |
| *backend* source | The generated C, LLVM IR, assembly or CUDA, with argument bindings and CUDA launch dimensions. |
| schedule search | For a kernel given to `search_schedule` or searched by the compile search: every plan the search measured. A kernel searched a stage at a time has this step on each stage instead. See [schedule search](#schedule-search). |

A `generate()` entry's side panel has a **Compiler passes** table: the time
lowering, optimization, planning and rendering each took. They add up to less
than the entry's codegen time, which also counts recording the trace; with
rewrites, the optimize row includes recording their snapshots.

When run through the CLI, entries also show **Kernel IDs** from `intellect inspect`
and the **Source** line that compiled them, such as `train.cpp:12`; the kernel
list shows it under each title, and the filter matches it. See
[source locations](cli.md#source-locations).
Those IDs identify compiled instances. A generated graph compiled twice lists
both IDs. They can be searched as `kernel 2` and used with `emit --kernel 2` or
`bench --kernel 2` when the program follows the same compilation order.
Graph IDs prefixed with `#` still identify viewer entries.

### Stages and programs

A C or CUDA `jit()` function, a training step and a resident training step
each compile one program: several stage kernels that run in order and pass
values to each other. A program gets an entry whose **program graph** step
shows its inputs and stages as one graph, an edge per value a stage reads.
Its other steps are the passes that made the program, over all of its outputs
as one graph: the **tensor graph**, **lowered** with what lowering changed,
a step per rewrite, the **partition** the planner started from, and
**stages**, the values the program stores, whose side panel starts with what
fusion did. Its **Compiler passes** table has the time of lowering,
optimization, planning, and of planning and rendering every stage.
Each stage is recorded as its own entry, titled by what it computes, such as
`kernel_stage_17_matmul_16x32`, with its own schedule, stage graph,
linearized IR and source, and its compilation IDs.

A `generate()` kernel with several stages keeps every step above, and the
viewer also cuts out each stage: its subgraph, with what it reads from inputs
and other stages drawn as `BUFFER` nodes, its schedule row with the schedule
kind and reason, and the excerpt of the source that defines its function,
such as `kernel_stage_3`, with its CUDA launch. LLVM and assembly kernels have
no function per stage, so their stages show no source. Traces recorded before
stages were marked in the schedule show no stages.

The kernel list shows only top-level entries. Select a kernel or program with
stages to list them below it, one row per group of identical stages: what they
compute (`matmul_16x32`), `×n` for a group of several, their stage numbers,
and their summed profiled time, or run time without a profile. Stages are
identical when their schedule (kind or transformations, chunk and reason),
subgraph, output shape and CUDA launches match, whatever buffers they read
and write, so repeated layers appear once. Click a row to open its first
stage; the row then lists that stage's steps and links to the others with the
same code. The details of a kernel or program list how many stages it has and
how many are distinct, and rank the groups by time. The filter also matches
stages and shows the groups that match. The URL names a recorded entry by its
ID (`#k=21`) and a stage cut from a kernel by the kernel's ID and the stage
number (`#k=1.13`).

Click the selected entry's title to close it: the list hides its steps and
stages, and the view keeps showing the selected step. Click it again, or move
to another step, to reopen it. With one of its stages selected, the first
click returns to the entry's own steps.

The filter above the kernel list searches more than names. It keeps a kernel
whose title, scope, backend, shape, source location or ID has the text, and,
from two characters on, any kernel with the text in its generated source or
linearized IR, in any case. Such a kernel lists where: `C source: 3 lines`,
and the same for its stages. Click that to open the step with the lines
marked and the first one in view. With a source or IR step open, the marks
follow the text as you type.

Beside each graph, the side panel lists **the graph as code**: a line per
node, sources before users, such as `%8 = MATMUL(%0, %1)  // [2,2]`, with the
names the diagram shows. A node's argument follows its sources, as in
`%4 = REDUCE(%3, Sum axes=[0] keepdims)`, and a reshape or an expand takes the
shape it produces. Each op has the color of its node in the diagram. Hover a
line to outline its node in the diagram and to mark the lines of its sources
(green bar) and of its users (red bar); hover a `%ref` to outline that node
instead. Click a line or a `%ref` to select the node. On a step that changes
nothing, such as the tensor graph, the listing leads the panel and grows as
tall as the panel allows. On a
rewrite step the listing is the whole graph with the rewrite's change in
place: lines it removed are marked `-` and lines it added `+`. A node rebuilt
above a rewrite keeps its name, so only what the rewrite touched is marked.
The matched node and its replacement follow below it.

Graphs flow left to right, from inputs to the output. Node colors group ops:
memory (inputs, buffers, loads, stores), reductions and matmuls, and movement
(reshape, permute, expand); everything else is gray. Click a node for its
shape, argument, input values, sources and users. Drag to pan, scroll to zoom,
and double-click the background or press `f` to fit the whole graph.

With `intellect profile program.cpp --viz`, the page opens on the **Profiler**
tab's **Timeline** view. Switch to **Hotspots** to rank the profile's kernels
by total time, one table per section of the [profile report](cli.md#profiling-normal-execution),
with each row's source location, calls, total, mean, minimum and maximum time,
and share of its section. Click a row to open that kernel's graph, or **code**
for its generated source. The kernel list then shows each profiled kernel's
total, and its details list its profile rows. **Stages** ranks native stages
and the stages of CUDA and Nerve programs that turn on stage timing; a stage row
opens its stage. Program, function, training step and resident rows open the
program. **Timeline** returns to the timeline described next;
traces without a profile show only the timeline.

The **Profiler** tab's timeline has a lane per device: `host` holds
`generate()` calls and scopes, `CPU` and `CUDA device N` hold compiles and
runs. Scroll to zoom (or `W`/`S`), drag to pan (or `A`/`D`), and click an event
for its details. CUDA kernel runs list their allocation, upload, execution and
download times, and CUDA program runs list their execution time. Below the
timeline, a sortable table totals codegen, compile and run time per kernel, which is the quickest way to find the slowest one.

A run of any length stays whole. The trace counts every event of each kind
(one kernel's runs, one scope's passes) with its total, shortest and longest
time, so the tiles, the table and each kernel's details are exact however long
the run is. It lists the first 500 events of each kind one by one; compiles
and other rare events never reach that, so they keep their detail. A lane
with more events than it lists gets a strip per kind, such as `60,000 runs`,
across the whole run: a bar per stretch of time, as tall as the share of that
time the lane was busy. Hover a bar for what ran in it, and click it for the
kernels behind it. A run has at most 512 such stretches, each twice as long
whenever the run outgrows them: 1 ms at first, 8 s for an hour.

### Run details

**Run** in the page's header lists what the trace knows about the run that
made it:

- the command line, when the run started, how long it took, and whether it
  finished, is still running, or stopped without finishing;
- the host and directory it ran in, and the commit and branch checked out
  there, read from the repository's files;
- the intellect version and the compiler it was built with;
- the hardware behind each profiler lane, such as the CPU's and each CUDA
  device's name, and the compiler each JIT backend ran;
- the settings the program recorded with `viz::param`:

```cpp
viz::param("lr", 0.002);
viz::param("optimizer", "Adam");
```

A name keeps its latest value. The command line is the `intellect` command
as typed when the program runs through it; otherwise it is the program's own,
on Linux. The CPU's name is read on Linux only.

### Training metrics

A trace with metrics has a **Metrics** tab: one chart per metric, its values
against its steps, with the latest value, the number of steps and the lowest
value above each chart, and a table of every metric below them in the same
order. The charts fill the width of the window, as many to a row as fit.

Training steps record their loss themselves, so a program that trains needs
no changes: each `TrainStep` or `ResidentTrainStep` call adds a point to
`loss`. A second step compiled in the same program records `loss 2`, and so
on, in the order the steps are first called, so two optimizers' curves stay
apart. Record anything else with `viz::metric`:

```cpp
for (int epoch = 0; epoch < epochs; epoch++) {
  for (auto &batch : batches)
    step();                               // records "loss"
  viz::metric("accuracy", evaluate());    // one point per epoch
}
```

A metric's step is the count of its own points, starting at 0, so metrics
recorded at different rates each have their own step axis. Hover a chart for
the value, step and time of a point. With more points than pixels, a chart
draws a line through the mean of each pixel column over a band from its
lowest to its highest value. A metric keeps every step up to 4,096. Past
that it keeps the mean, lowest and highest of each 2 steps, then of each 4,
and so on, so a run of any length keeps its whole curve; the chart says how
many steps a point covers. **Scale** switches every chart between a linear
and a logarithmic value axis; a metric with a value at or below zero stays
linear. A value that is NaN or infinite leaves a gap, and the chart says how
many there were. On a [live run](#live-runs) the charts grow as the run
records.

Beside each training step's loss, the tab charts its **steps per second**,
worked out from when its steps were recorded, so a slowdown shows next to
the loss it belongs to. With more than 512 points it measures over several
steps at a time; the time between two steps alone is mostly noise.

Under **System**, below the training charts, the tab charts what the
recorder samples once a second while a program runs with `VIZ=1`, against
time:

- `host memory (MiB)`: the process's resident memory;
- `GPU N memory (MiB)` and `GPU N utilization (%)`, once the run has used
  CUDA: each NVIDIA GPU's memory in use, by every process on it, and how
  much of the last second it was busy.

A leak shows as memory that keeps climbing, and a starved GPU as utilization
that drops while steps per second does. These are read on Linux only; GPUs
are read through NVML, the library NVIDIA's driver installs, and are numbered
as it numbers them. A program that enables tracing with `viz::enable()`
instead of `VIZ=1` is not sampled.

### Schedule search

A kernel that was given to
[`search_schedule`](performance.md#schedule-search), or that the
[compile search](performance.md#searching-every-compile) searched, has a
**schedule search** step. The compile search searches a program, and a
`Kernel::compile` kernel of several stages, a stage at a time, so there each
stage has the step instead, under its row in the kernel list. The step shows
what the search did, where the search itself returns only its selection:

- the requested plan's time and the selected plan's, the plans it measured
  and rejected, its rounds, and whether it finished or its budget stopped it;
- each batch in order, with the round and the stage whose moves it tried:
  the requested plan, the plans kept from earlier batches, and the new ones.
  A plan lists the stages it runs differently from the requested plan, its
  time per run with a bar on the batch's scale, its change, and whether it
  was kept, dropped, rejected or, in the last batch, selected;
- when the search found a faster plan, a last batch that times it against
  the requested plan alone, and selects it or keeps the requested plan;
- when the budget ended a batch after it began compiling, that batch,
  marked as ended by the budget, with the plans it had compiled or rejected
  by then. Those are in the counts of plans measured and rejected, and none
  has a time: each is rejected or **not timed**. The selection is the batch
  before it.

A plan's change is against the requested plan's time in the same batch. The
search times the requested plan again with every batch because the machine
drifts between them, so times of two batches do not compare. A search that
took its selection from the schedule cache measured nothing and says so.

Click a plan to open the source it generated below its row: the requested
plan's whole, and any other plan's as a diff against the requested plan's,
with a button for its whole source. A rejected plan also says why, there and
in the tooltip of its **Result** cell. The search tells three reasons apart:

- the plan did not render, or its source did not compile. The reason is the
  error's message; a C or LLVM trial compile that runs past the search's
  `compile_timeout` says it timed out, and one over its memory limit says so.
  A plan that did not render has no source to show;
- an output differs from the requested plan's: by more than the bound its
  reordered sums allow, or by any bit for a plan that adds its sums in the
  requested order. The reason names the first such output and both values;
- an output changes between two runs of the plan.

A trace recorded before plans kept their sources shows the same table, and
its rows do not open.

When the compile search selects other schedules for a kernel, its schedule,
stage graph, linearized IR and source steps show the selected plan, the one
that runs, and a stage the search changed gives `schedule search` as its
reason. A `search_schedule` entry keeps the plan `generate()` gave it.

### Checked values

When a loss turns NaN, the question is which kernel produced the first value
that was not finite. Run with `VIZ_CHECK=1` beside `VIZ=1`, or call
`viz::check_values()`, and the trace checks every kernel's output after each
run, and each stage's output of a CPU program: its lowest, highest and mean,
and how many of its values are not finite.

```sh
VIZ_CHECK=1 intellect train.cpp --viz
```

The Metrics tab then has a **Checked values** table, with the outputs that
held a value not finite first, in the order they first did. The first row is
where it began, and the page's summary line names it too. A kernel with such
an output is marked **not finite** in the kernel list, and its details give
its output's range.

`viz::check` does the same for values the program chooses, such as a
layer's weights after each step, whether or not `VIZ_CHECK` is set:

```cpp
viz::check("layer 1 weights", l1->values());
```

Each check is one pass over the values, so `VIZ_CHECK=1` slows a program by
about as much as reading every output once more. On CUDA and WebGPU, only a
kernel's output is checked: a program there keeps its stages' outputs on the
device, and what it downloads is not checked.

### Compare two runs

To see what a change did, compare the run after it with the run before:

- on a [relay](#view-from-another-computer), click **Compare** on the run
  from before, then **Compare with it** on the run from after;
- in any viewer, click **Compare** in the header and choose the other run's
  saved `.html` or `.json`.

The **Compare** tab then shows this run against the other:

- **The two runs:** their run details and settings side by side, the ones
  that are the same grayed.
- **Times:** total run, compile and codegen time of each, and the change.
- **Metrics:** each metric both runs have on one chart, this run in blue and
  the other in orange, such as the two loss curves or the two steps per
  second. Hover for both values at a step.
- **Kernels by change in run time:** each kernel both runs have, with its
  runs, mean and total in each and the change, the largest change in total
  first. This answers where a run got faster or slower.
- **Schedules and generated code:** the kernels whose schedule or generated
  source differs, each with a diff. Lines marked `-` are the other run's and
  `+` this run's. Kernels only one run has are listed under it.

A change reads as this run against the other: ▼ is lower and ▲ is higher. A
kernel in one run is paired with the kernel in the other that has the same
scope, title (or, for a program's stage, what it computes), backend and
shape, in order when several do. A stage that only changed its number is not
a change.

Keyboard: `↑`/`↓` (or `k`/`j`) move between steps and continue into the next
row of the kernel list, `[`/`]` move between rows, `/` filters the list, `1` to `4` switch
tabs and `?` lists every shortcut. The URL remembers the selected kernel and
step, so reloading keeps your place.

## Costs and limits

- Tracing is off unless `VIZ` is set or `viz::enable()` is called. Off, it
  costs one flag check per `generate()`, compile and run.
- On, `generate()` also serializes each graph, takes a snapshot per rewrite and
  linearizes the plan once more for the trace. Rewrite snapshots stop after
  400,000 node entries per kernel; later rewrites are still listed, and their
  step shows the final graph.
- A schedule search keeps the source of each plan it renders, which makes the
  trace of a searched run larger. The trace lists each distinct line once, and
  each distinct source as the lines it is made of.
- At most 2,000 kernels are kept; the page reports how many were dropped.
  A `generate()` past that costs about what it does with tracing off.
  Events and metric steps are never dropped from the counts and curves, only
  summarized: see the [profiler](#what-the-page-shows) and
  [training metrics](#training-metrics). The limits behind that are 4,096
  kinds of event, 250,000 events listed one by one and 256 metric names;
  only events and metrics past those are dropped, and reported.
- On, each event, each training step call and each `viz::metric` call takes
  the trace's lock to add itself to its summary.
- With `VIZ=1`, one more thread wakes each second to sample memory and GPUs.
- `VIZ_CHECK=1` reads every kernel and CPU stage output once more after it is
  written. At most 4,096 outputs and names are kept.
- `intellect profile FILE` is a separate aggregate report of actual execution.
  It does not use the viewer's event log, so these event limits do not
  truncate its call counts or the Hotspots ranking. See
  [CLI profiling](cli.md#profiling-normal-execution).
- Graphs with more than 2,500 nodes ask before laying out, which can take a few
  seconds in the browser.
- The linearized IR and source listings show 2,000 lines, then offer the next
  2,000 or the rest. A filter match further down shows the lines through it.
- Runs are timed through `Kernel::run` and `Kernel::run_into` on the calling
  thread, so they include host transfers. Calling `JitKernel` or
  `CudaJitKernel` directly records their kernels but not their runs.
- Lowering, optimization and planning called directly, as in
  [ir.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/codegen/ir.cpp), are not recorded; only `generate()` is.
- The exit-time server (or file) comes from a static destructor, so a program
  that crashes or calls `std::quick_exit` shows nothing. Call `viz::serve()` or
  `viz::save()` yourself to be sure. A [live run](#live-runs) on a relay keeps
  what it sent before the crash.
- With `VIZ=1`, a program does not exit until you stop the server, so use
  `VIZ_PATH` or `VIZ_RELAY` in scripts and CI.

[Documentation home](index.md)
