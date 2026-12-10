"""Run `intellect bench --suite` on fixture programs that each break one rule of
benchmarks/suite/bench.hpp, and check what it records, prints and charts."""
import argparse
from datetime import datetime, timezone
import fcntl
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")

FAILURES = {
    "blank.cpp": "blank.sum-1024: output 0 not written by a timed call",
    "doubled.cpp": "doubled.cpp on cpu: printed result lines and a skip line",
    "frozen.cpp": "frozen.step: parameter 0 did not change in the timed steps",
    "silent.cpp": "silent.cpp on cpu: printed no result lines",
    "skips.cpp": "skips.sum-1024: never ran a timed call",
    "unchecked.cpp": "unchecked.sum-1024: never checked a small instance",
}
PROGRAMS = sorted([*FAILURES, "good.cpp", "only.cpp"])
DEVICES = ["cpu", "cuda", "nerve", "webgpu"]
FORBIDDEN_IN_PAGE = ("src=", "href=", "http:", "https:", "@import", "url(")


def machine_name():
    return re.sub(r"[^A-Za-z0-9._-]", "-", socket.gethostname()) or "unknown"


def rehearsal_config(config, directory):
    lines = [line for line in config.read_text().splitlines() if not line.startswith("build_type =")]
    copy = directory / "intellect.toml"
    copy.write_text('build_type = "Debug"\n' + "\n".join(lines) + "\n")
    return copy


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def strict_json_loads(text):
    def reject(constant):
        raise ValueError(f"non-JSON numeric constant: {constant}")
    return json.loads(text, parse_constant=reject)


def page_records(page):
    text = page.read_text()
    for needle in FORBIDDEN_IN_PAGE:
        assert needle not in text, f"the page loads something: {needle}"
    found = re.search(r'<script id="data" type="application/json">(.*?)</script>', text, re.S)
    assert found, "the page has no data"
    return strict_json_loads(found.group(1))


def older_than_the_build(path):
    os.utime(path, (0, 0))


def release_runs_refuse(cli, config, root):
    checkout = root / "release-checkout"
    suite = checkout / "benchmarks" / "suite"
    suite.mkdir(parents=True)
    (checkout / "src").mkdir()
    header = checkout / "src" / "intellect.hpp"
    header.write_text("")
    (suite / "x.cpp").write_text("int main() {}\n")
    git = ["git", "-C", str(checkout), "-c", "user.name=test", "-c", "user.email=test@example.com"]
    for argv in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-q", "-m", "suite"]):
        subprocess.run([*git, *argv], check=True)
    (checkout / "notes.txt").write_text("untracked outside the suite and src/\n")
    older_than_the_build(header)
    lines = [line for line in config.read_text().splitlines() if not line.startswith("build_type =")]
    lines = [line.replace("includes = [", f"includes = [{json.dumps(str(checkout / 'src'))}, ", 1) for line in lines]
    release = root / "release.toml"
    release.write_text('build_type = "Release"\n' + "\n".join(lines) + "\n")
    history, cache = root / "release-history", root / "release-cache"
    environment = dict(os.environ, VIZ="0", INTELLECT_BENCH_HISTORY=str(history), CUDA_VISIBLE_DEVICES="-1")

    def run():
        return subprocess.run([cli, "bench", "--suite", "--config", release, "--cache-dir", cache,
                               "--device", "cpu", suite], env=environment, capture_output=True, text=True, timeout=300)

    with open("/tmp/intellect-quiet.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        result = run()
    assert result.returncode == 75, (result.returncode, result.stdout, result.stderr)
    assert "/tmp/intellect-quiet.lock is held by another process; nothing measured" in result.stderr, result.stderr
    assert not cache.exists() or not any(cache.iterdir()), sorted(cache.rglob("*"))
    assert not (history / "runs").exists() or not any((history / "runs").iterdir())

    subprocess.run([*git, "checkout", "-q", "-b", "feature/test"], check=True)
    result = run()
    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    assert 'the checkout is on branch "feature/test", not "main"' in result.stderr, result.stderr
    assert not (history / "runs").exists() or not any((history / "runs").iterdir())
    subprocess.run([*git, "checkout", "-q", "main"], check=True)

    (suite / "new.cpp").write_text("int main() {}\n")
    result = run()
    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    assert "the checkout has uncommitted changes (benchmarks/suite/new.cpp)" in result.stderr, result.stderr
    assert not (history / "runs").exists() or not any((history / "runs").iterdir())


def shared_history(args, options, root):
    bare, first, second = root / "shared.git", root / "shared-first", root / "shared-second"
    suite = root / "shared-suite"
    suite.mkdir()
    bench = args.suite.resolve().parents[2] / "benchmarks" / "suite" / "bench.hpp"
    (suite / "good.cpp").write_text((args.suite / "good.cpp").read_text())
    (suite / "sum.hpp").write_text((args.suite / "sum.hpp").read_text().replace(
        '"../../../benchmarks/suite/bench.hpp"', json.dumps(str(bench))))
    global_config = root / "gitconfig"
    global_config.write_text("[user]\n\tname = test\n\temail = test@example.com\n")
    environment = dict(os.environ, VIZ="0", CUDA_VISIBLE_DEVICES="-1", GIT_CONFIG_GLOBAL=str(global_config),
                       GIT_CONFIG_NOSYSTEM="1")

    def git(*argv, cwd=root):
        return subprocess.run(["git", *map(str, argv)], cwd=cwd, env=environment, check=True,
                              capture_output=True, text=True).stdout

    git("init", "-q", "--bare", bare)
    git("clone", "-q", bare, first)
    (first / ".gitignore").write_text("index.html\n")
    git("add", ".gitignore", cwd=first)
    git("commit", "-q", "-m", "start", cwd=first)
    git("push", "-q", "-u", "origin", "HEAD", cwd=first)
    git("clone", "-q", bare, second)

    def intellect(*argv, history):
        result = subprocess.run([args.cli, *map(str, argv)], cwd=root, capture_output=True, text=True, timeout=300,
                                env=dict(environment, INTELLECT_BENCH_HISTORY=str(history)))
        assert result.returncode == 0, (argv, result.returncode, result.stdout, result.stderr)
        return result

    ran = intellect("bench", "--suite", *options, "--device", "cpu", suite, history=first)
    [run] = (first / "runs").glob("*.json")
    assert f"committed and pushed runs/{run.name}" in ran.stderr, ran.stderr
    assert git("ls-tree", "-r", "--name-only", "HEAD", cwd=bare).split() == [".gitignore", f"runs/{run.name}"]
    assert git("status", "--porcelain", cwd=first) == ""

    rebuilt = intellect("bench", "--page", history=second)
    assert f"page {second / 'index.html'}" in rebuilt.stderr, rebuilt.stderr
    assert [r["commit"] for r in page_records(second / "index.html")["records"]] == \
        [json.loads(run.read_text())["commit"]]


ALLOWED_PAGE_TAGS = frozenset({
    "h2", "div", "section", "h3", "p", "svg", "line", "text", "polyline",
    "circle", "table", "thead", "tbody", "tr", "th", "td", "span", "i", "b", "br",
})


class PageFragmentChecker(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []
        self.attrs = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.extend(attrs)

    def handle_data(self, data):
        self.text.append(data)


def render_page_script(node, html_text):
    data_match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html_text, re.S)
    script_match = re.search(r'<script>\s*(.*?)</script>', html_text, re.S)
    assert data_match and script_match, "page is missing data or inline script"
    harness = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
function element(textContent = '') {
  return {
    textContent, innerHTML: '', value: '', max: '', hidden: false,
    style: {}, offsetWidth: 0, offsetHeight: 0, listeners: {},
    addEventListener(type, fn) { this.listeners[type] = fn; },
  };
}
const elements = {
  data: element(input.data),
  rows: element(),
  legend: element(),
  summary: element(),
  shown: element(),
  last: element(),
  range: element(),
  tip: element(),
};
const context = vm.createContext({
  document: { getElementById(id) { return elements[id]; } },
  innerWidth: 1024,
});
vm.runInContext(input.script, context);
const circles = [...elements.rows.innerHTML.matchAll(
  /<circle[^>]*data-run="([^"]*)"[^>]*data-value="([^"]*)"[^>]*data-change="([^"]*)"[^>]*data-band="([^"]*)"[^>]*data-word="([^"]*)"/g
)];
const tips = [];
for (const match of circles) {
  const dot = {
    dataset: { run: match[1], value: match[2], change: match[3], band: match[4], word: match[5] },
    closest(selector) {
      if (selector === 'circle') return dot;
      if (selector === '.panel') return { dataset: { panel: '0' } };
      return null;
    },
    getBoundingClientRect() { return { right: 10, top: 10 }; },
  };
  elements.rows.listeners.mouseover({ target: dot });
  tips.push(elements.tip.innerHTML);
}
process.stdout.write(JSON.stringify({
  rows: elements.rows.innerHTML,
  legend: elements.legend.innerHTML,
  summary: elements.summary.textContent,
  tips,
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=json.dumps({"data": data_match.group(1), "script": script_match.group(1)}),
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    return json.loads(proc.stdout)


def assert_safe_fragment(fragment, expected_texts):
    checker = PageFragmentChecker()
    checker.feed(fragment)
    checker.close()
    unexpected_tags = sorted(set(checker.tags) - ALLOWED_PAGE_TAGS)
    assert not unexpected_tags, (unexpected_tags, fragment)
    bad_attrs = [(k, v) for k, v in checker.attrs if k.lower().startswith("on") or k.lower() == "src"]
    assert not bad_attrs, (bad_attrs, fragment)
    combined = "".join(checker.text)
    for expected in expected_texts:
        assert expected in combined, (expected, combined, fragment)
    return checker


def page_validation_and_escaping(cli, config, options, suite, root):
    def make_record(**over):
        base = {
            "format": 1,
            "time": "2026-11-30T03:18:24.858Z",
            "machine": "m",
            "build": "Release",
            "commit": "c" * 40,
            "subject": "s",
            "dirty": False,
            "compiler": "GNU 15",
            "cpu": "cpu",
            "gpu": "",
            "results": [{"name": "kernels.x", "device": "cpu", "unit": "ms", "value": 2.0, "better": "lower"}],
        }
        base.update(over)
        return base

    def run_page(name, files):
        history = root / f"page-{name}"
        runs = history / "runs"
        runs.mkdir(parents=True)
        for index, content in enumerate(files):
            text = content if isinstance(content, str) else json.dumps(content)
            (runs / f"{index:02d}.json").write_text(text)
        result = subprocess.run(
            [cli, "bench", "--page"], cwd=root, capture_output=True, text=True, timeout=120,
            env=dict(os.environ, VIZ="0", INTELLECT_BENCH_HISTORY=str(history), CUDA_VISIBLE_DEVICES="-1"),
        )
        return result, history / "index.html"

    bad_value_cases = [
        ("zero-pair", "01.json", [
            make_record(),
            make_record(time="2026-11-30T04:00:00.000Z",
                        results=[{"name": "kernels.x", "device": "cpu", "unit": "ms", "value": 0, "better": "lower"}]),
        ]),
        ("zero", "00.json", [make_record(results=[{"name": "kernels.x", "device": "cpu", "unit": "ms", "value": 0, "better": "lower"}])]),
        ("neg-zero", "00.json", [json.dumps(make_record()).replace("2.0", "-0.0")]),
        ("negative", "01.json", [
            make_record(),
            make_record(time="2026-11-30T04:00:00.000Z",
                        results=[{"name": "kernels.x", "device": "cpu", "unit": "ms", "value": -4, "better": "lower"}]),
        ]),
        ("huge", "00.json", [json.dumps(make_record()).replace("2.0", "1e999")]),
        ("neg-huge", "00.json", [json.dumps(make_record()).replace("2.0", "-1e999")]),
        ("underflow", "00.json", [json.dumps(make_record()).replace("2.0", "1e-999")]),
        ("band-overflow", None, [
            make_record(results=[{"name": "kernels.x", "device": "cpu", "unit": "ms", "value": 1e308, "better": "lower"}]),
            make_record(time="2026-11-30T04:00:00.000Z",
                        results=[{"name": "kernels.x", "device": "cpu", "unit": "ms", "value": 1e-308, "better": "lower"}]),
        ]),
    ]
    for name, bad_file, files in bad_value_cases:
        result, page = run_page(f"val-{name}", files)
        assert result.returncode == 1, (name, result.returncode, result.stderr)
        assert not page.exists(), (name, "wrote page despite invalid numeric data")
        if bad_file is None:
            assert "00.json" in result.stderr and "01.json" in result.stderr, result.stderr
        else:
            assert '"value"' in result.stderr and bad_file in result.stderr, (name, result.stderr)

    bad_times = [
        "<img src=x",
        "",
        "not-a-timestamp",
        "2026-11-01",
        "2026-11-01 00:00:00.000Z",
        "2026-11-01T00:00:00+00:00",
        "2026-11-01T00:00:00Z",
        "2026-11-01T00:00:00.Z",
        "2026-11-30T03:18:25.5Z",
        "2026-11-30T03:18:25.123456Z",
        "2026-11-01T00:00:00.000Z<img src=x>",
        "<b>x-11-01T00:00:00.000Z",
        "<026-11-01T00:00:00.000Z",
        '"026-11-01T00:00:00.000Z',
        "2026<11-01T00:00:00.000Z",
        "2026-11/01T00:00:00.000Z",
        "2026-1x-01T00:00:00.000Z",
        "2026-11-0xT00:00:00.000Z",
        "2026-11-01T0x:00:00.000Z",
        "2026-11-01T00:0x:00.000Z",
        "2026-11-01T00:00:0x.000Z",
        "2026-11-01T00;00:00.000Z",
        "2026-11-01T00:00;00.000Z",
        "2026-11-01T00:00:00,000Z",
        "2026-11-01T00:00:00.000z",
        "2026-11-01T00:00:00.<00Z",
        '2026-11-01T00:00:00.00"Z',
        "2026-11-01T00:00:00.00aZ",
        "2026-02-29T00:00:00.000Z",
        "2026-04-31T00:00:00.000Z",
        "2026-00-01T00:00:00.000Z",
        "2026-13-01T00:00:00.000Z",
        "2026-11-01T24:00:00.000Z",
        "2026-11-01T00:60:00.000Z",
        "2026-11-01T00:00:60.000Z",
    ]
    for index, bad_time in enumerate(bad_times):
        result, page = run_page(f"time-{index}", [make_record(time=bad_time)])
        assert result.returncode == 1, (bad_time, result.returncode, result.stderr)
        assert '"time"' in result.stderr, (bad_time, result.stderr)
        assert not page.exists(), (bad_time, "wrote page despite invalid timestamp")

    valid_times = [
        "2024-02-29T23:59:59.999Z",
        "2026-11-30T03:18:24.858Z",
        "2026-11-30T03:18:25.000Z",
    ]
    valid_result, valid_page = run_page("valid-times", [make_record(time=t) for t in valid_times])
    assert valid_result.returncode == 0, (valid_result.returncode, valid_result.stderr)
    parsed_valid = page_records(valid_page)
    assert [r["time"] for r in parsed_valid["records"]] == valid_times, parsed_valid["records"]

    cross_commit_history = root / "page-cross-commit"
    cross_runs = cross_commit_history / "runs"
    cross_runs.mkdir(parents=True)
    for index, (stamp, commit, val) in enumerate((
        ("2026-11-20T00:00:00.000Z", "a" * 40, 1.0),
        ("2026-11-21T00:00:00.000Z", "a" * 40, 1.1),
        ("2026-11-22T00:00:00.000Z", "b" * 40, 1e308),
    )):
        (cross_runs / f"{index:02d}.json").write_text(json.dumps(make_record(
            time=stamp, machine=machine_name(), build="Debug", commit=commit,
            results=[{"name": "good.sum-1024", "device": "cpu", "unit": "ms", "value": val, "better": "lower"}],
        )))
    cross_suite = subprocess.run(
        [cli, "bench", "--suite", *options, "--device", "cpu", str(suite)],
        cwd=root, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, VIZ="0", INTELLECT_BENCH_HISTORY=str(cross_commit_history), CUDA_VISIBLE_DEVICES="-1"),
    )
    assert cross_suite.returncode == 1, (cross_suite.returncode, cross_suite.stdout, cross_suite.stderr)
    assert re.search(r"^cpu +good\.sum-1024 .*%  better +\(was .*, bbbbbbb, noise 10\.0%\)$",
                     cross_suite.stdout, re.M), (cross_suite.stdout, cross_suite.stderr)
    assert len(list(cross_runs.glob("*.json"))) == 4, list(cross_runs.glob("*.json"))

    same_checkout = root / "same-commit-checkout"
    same_suite = same_checkout / "benchmarks" / "suite"
    same_suite.mkdir(parents=True)
    (same_checkout / "src").mkdir()
    (same_checkout / "src" / "intellect.hpp").write_text("")
    (same_suite / "fixed.cpp").write_text('#include <cstdio>\nint main() { std::puts("result fixed.v ms 1e308 lower"); }\n')
    git = ["git", "-C", str(same_checkout), "-c", "user.name=test", "-c", "user.email=test@example.com"]
    for argv in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-q", "-m", "fixed"]):
        subprocess.run([*git, *argv], check=True)
    same_commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    same_lines = [line for line in config.read_text().splitlines() if not line.startswith("build_type =")]
    same_lines = [line.replace("includes = [", f"includes = [{json.dumps(str(same_checkout / 'src'))}, ", 1)
                  for line in same_lines]
    same_config = root / "same-commit.toml"
    same_config.write_text('build_type = "Debug"\n' + "\n".join(same_lines) + "\n")
    same_history = root / "same-commit-history"
    same_runs = same_history / "runs"
    same_runs.mkdir(parents=True)
    (same_runs / "00.json").write_text(json.dumps(make_record(
        machine=machine_name(), build="Debug", commit=same_commit,
        results=[{"name": "fixed.v", "device": "cpu", "unit": "ms", "value": 1e-308, "better": "lower"}],
    )))
    same_overflow = subprocess.run(
        [cli, "bench", "--suite", "--config", str(same_config), "--cache-dir", str(root / "same-cache"),
         "--device", "cpu", str(same_suite)],
        cwd=root, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, VIZ="0", INTELLECT_BENCH_HISTORY=str(same_history), CUDA_VISIBLE_DEVICES="-1"),
    )
    assert same_overflow.returncode == 1, (same_overflow.returncode, same_overflow.stdout, same_overflow.stderr)
    assert "noise band" in same_overflow.stderr and "00.json" in same_overflow.stderr, same_overflow.stderr
    assert sorted(p.name for p in same_runs.glob("*.json")) == ["00.json"], list(same_runs.glob("*.json"))
    assert not (same_history / "index.html").exists()

    markup_record = make_record(
        machine='<img src=x onerror=document.title="M">&',
        build='<img src=x onerror=document.title="B">',
        commit="<img src=x>abcdef",
        subject="onerror=document.title='XSS'//<b>s</b>",
        compiler="<u>c</u>",
        cpu="<i>cpu</i>",
        gpu="<em>gpu</em>",
        results=[{"name": "<img src=x>.metric", "device": "<svg onload=1>", "unit": "<b>ms</b>",
                  "value": 2.0, "better": "lower"}],
    )
    markup_result, markup_page = run_page("markup", [markup_record])
    assert markup_result.returncode == 0, (markup_result.returncode, markup_result.stderr)
    markup_html = markup_page.read_text()
    data_match = re.search(r'<script id="data" type="application/json">(.*?)</script>', markup_html, re.S)
    assert data_match and "<" not in data_match.group(1), "embedded JSON left raw '<'"
    strict_json_loads(data_match.group(1))

    node = shutil.which("node") or shutil.which("nodejs")
    if not node:
        assert not os.environ.get("CI"), "node is required in CI to verify bench_page.html rendering"
        return

    rendered = render_page_script(node, markup_html)
    rows_check = assert_safe_fragment(
        rendered["rows"],
        [markup_record["subject"], markup_record["compiler"], markup_record["cpu"], markup_record["gpu"],
         markup_record["results"][0]["name"], markup_record["results"][0]["device"], markup_record["results"][0]["unit"]],
    )
    assert {"svg", "table", "section", "circle", "td", "text"} <= set(rows_check.tags), rows_check.tags
    assert_safe_fragment(rendered["legend"], [markup_record["machine"]])
    assert rendered["tips"], "no chart dots rendered for tooltip check"
    assert_safe_fragment(rendered["tips"][0], [markup_record["subject"], markup_record["results"][0]["unit"]])

    template_html = valid_page.read_text()

    def splice_data(payload):
        encoded = json.dumps(payload).replace("<", "\\u003c")
        return re.sub(
            r'(<script id="data" type="application/json">).*?(</script>)',
            lambda m: m.group(1) + encoded + m.group(2),
            template_html, count=1, flags=re.S,
        )

    tampered_data = {
        "generated": "2026-11-30T03:18:24.858Z",
        "records": [
            {
                **make_record(time="<img src=x", subject="onerror=document.title='XSS'//",
                              results=[{"name": "kernels.x", "device": "cpu", "unit": "ms",
                                        "value": 2.0, "better": "<img src=y>"}]),
                "series": "m",
            },
            {
                **make_record(time="<img src=z", subject="onerror=document.title='XSS'//",
                              results=[{"name": "kernels.x", "device": "cpu", "unit": "ms",
                                        "value": 1.5, "better": "<img src=y>"}]),
                "series": "m",
            },
        ],
        "bands": [{"series": "m", "device": "cpu", "name": "kernels.x", "unit": "ms", "band": 0.1}],
    }
    tampered_rendered = render_page_script(node, splice_data(tampered_data))
    assert_safe_fragment(
        tampered_rendered["rows"],
        ["<img src=x", "<img src=z", "onerror=document.title='XSS'//", "<img src=y>"],
    )
    assert_safe_fragment(tampered_rendered["legend"], ["<img src=z"])
    assert len(tampered_rendered["tips"]) == 2, tampered_rendered["tips"]
    assert_safe_fragment(tampered_rendered["tips"][0], ["<img src=x", "onerror=document.title='XSS'//"])
    assert_safe_fragment(tampered_rendered["tips"][1], ["<img src=z", "onerror=document.title='XSS'//", "noise band"])

    for field_name, payload, bad_payload in (
        ("value", '"><img src=x onerror=document.title="V">', {"records": [{**make_record(results=[{
            "name": "kernels.x", "device": "cpu", "unit": "ms",
            "value": '"><img src=x onerror=document.title="V">', "better": "lower",
        }]), "series": "m"}], "bands": []}),
        ("band", '"><img src=x onerror=document.title="B">', {"records": [{**make_record(), "series": "m"}], "bands": [{
            "series": "m", "device": "cpu", "name": "kernels.x", "unit": "ms",
            "band": '"><img src=x onerror=document.title="B">',
        }]}),
    ):
        attr_rendered = render_page_script(node, splice_data({"generated": "2026-11-30T03:18:24.858Z", **bad_payload}))
        attr_check = assert_safe_fragment(attr_rendered["rows"], [])
        assert (f"data-{field_name}", payload) in attr_check.attrs, (field_name, attr_check.attrs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    assert sorted(p.name for p in args.suite.glob("*.cpp")) == PROGRAMS, "the fixture folder changed"
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory, \
            tempfile.TemporaryDirectory() as outside:
        root = Path(directory)
        config = rehearsal_config(args.config, root)
        history = root / "history"
        runs = history / "runs"
        environment = dict(os.environ, VIZ="0", INTELLECT_BENCH_HISTORY=str(history), CUDA_VISIBLE_DEVICES="-1")
        options = ["--config", str(config), "--cache-dir", str(root / "cache")]

        def run(*argv, code, cwd=root):
            result = subprocess.run([args.cli, *map(str, argv)], cwd=cwd, env=environment,
                                    capture_output=True, text=True, timeout=300)
            assert result.returncode == code, (argv, result.returncode, result.stdout, result.stderr)
            return result

        def suite(*extra, code):
            return run("bench", "--suite", *options, *extra, args.suite, code=code)

        def recorded():
            return sorted(runs.glob("*.json"))

        series = f"{machine_name()} (Debug)"
        first = suite("--device", "cpu", code=1)
        assert f"suite {args.suite.resolve()}: {', '.join(PROGRAMS)}\n" in first.stderr, first.stderr
        for message in FAILURES.values():
            assert first.stderr.count(message) == 1, (message, first.stderr)
        assert f'recording as "{series}"' in first.stderr, first.stderr
        assert "only.cpp has no workload for cpu" in first.stderr, first.stderr
        lines = first.stdout.splitlines()
        assert len(lines) == 1 and re.fullmatch(r"cpu +good\.sum-1024 +\S+ ms +new", lines[0]), first.stdout
        [file] = recorded()
        record = json.loads(file.read_text())
        assert record["format"] == 1 and record["build"] == "Debug" and record["machine"] == machine_name(), record
        assert [(r["name"], r["device"], r["unit"], r["better"]) for r in record["results"]] == [
            ("good.sum-1024", "cpu", "ms", "lower")], record
        assert file.name.endswith(f"-{machine_name()}-{record['commit'][:8]}-Debug.json"), file.name

        second = suite("--device", "cpu", code=1)
        if record["dirty"] or record["commit"] == "unknown":
            expected = r"^cpu +good\.sum-1024 .*%  (better|worse|same) +\(was \S+, \S+\)$"
        else:
            expected = r"^cpu +good\.sum-1024 .*%  (noise|same) +\(was \S+, \S+, noise \S+%\)$"
        assert re.search(expected, second.stdout, re.M), second.stdout
        assert len(recorded()) == 2

        own = dict(record, time=utc_now(), commit="seeded0" * 6,
                   results=[*record["results"], dict(record["results"][0], name="good.gone")])
        own["results"][0] = dict(own["results"][0], value=1e9)
        own_stamp = own["time"].replace("-", "").replace(":", "")
        (runs / f"{own_stamp}-{machine_name()}-seeded-Debug.json").write_text(json.dumps(own))
        other = dict(record, time=utc_now(), machine="other", build="Release",
                     results=[dict(record["results"][0], value=5e8)])
        other_file = runs / "other.json"
        other_file.write_text(json.dumps(other))
        other_bytes = other_file.read_bytes()
        (runs / ".interrupted.json.tmp").write_text("{")
        third = suite("--device", "cpu", code=1)
        assert re.search(r"^cpu +good\.sum-1024 .*%  better +\(was 1000000000, seeded0(, noise \S+%)?\)$", third.stdout,
                         re.M), third.stdout
        assert "missing since the previous run on cpu: good.gone\n" in third.stderr, third.stderr
        assert other_file.read_bytes() == other_bytes

        repeats = [dict(record, time=f"2000-01-0{day}T00:00:00.000Z", commit="a" * 40, dirty=False,
                        results=[dict(record["results"][0], value=value)]) for day, value in ((1, 1.0), (2, 1000.0))]
        for number, repeat in enumerate(repeats):
            (runs / f"repeat{number}.json").write_text(json.dumps(repeat))
        (runs / "dirty.json").write_text(json.dumps(dict(repeats[0], dirty=True, time="2000-01-03T00:00:00.000Z",
                                                         results=[dict(record["results"][0], value=1e-30)])))
        noisy = suite("--device", "cpu", code=1)
        assert re.search(r"^cpu +good\.sum-1024 .*%  (noise|same) +\(was \S+, \S+, noise 99900\.0%\)$",
                         noisy.stdout, re.M), noisy.stdout

        page = page_records(history / "index.html")
        assert page["bands"] == [{"series": series, "device": "cpu", "name": "good.sum-1024", "unit": "ms",
                                  "band": 999}], page["bands"]
        records = page["records"]
        stored = sorted((json.loads(p.read_text()) for p in recorded()), key=lambda r: r["time"])
        assert [{k: v for k, v in r.items() if k != "series"} for r in records] == stored, (records, stored)
        assert [r["series"] for r in records] == [series] * 6 + ["other"] + [series] * 2, records

        broken = runs / "broken.json"
        broken.write_text("{")
        failed = suite("--device", "cpu", code=1)
        assert f"cannot read the recorded run {broken}" in failed.stderr, failed.stderr
        assert not failed.stdout and len(recorded()) == 10
        broken.unlink()

        before = recorded()
        unavailable = suite("--device", "cuda", code=77)
        assert "cuda is unavailable; nothing ran" in unavailable.stderr, unavailable.stderr
        assert not unavailable.stdout and recorded() == before
        mixed = root / "mixed"
        mixed.mkdir()
        (mixed / "early.cpp").write_text((args.suite / "silent.cpp").read_text())
        (mixed / "later.cpp").write_text("int main() { return 77; }\n")
        failed_first = run("bench", "--suite", *options, "--device", "cuda", mixed, code=1)
        assert "early.cpp on cuda: printed no result lines" in failed_first.stderr, failed_first.stderr
        assert "cuda is unavailable; nothing ran" in failed_first.stderr, failed_first.stderr
        nowhere = root / "nowhere"
        nowhere.mkdir()
        (nowhere / "later.cpp").write_text("int main() { return 77; }\n")
        skipped = run("bench", "--suite", *options, nowhere, code=0)
        notes = re.findall(r"^intellect: (\S+) is unavailable; skipped it:$", skipped.stderr, re.M)
        assert notes == DEVICES, skipped.stderr
        assert "nothing recorded" in skipped.stderr and recorded() == before, skipped.stderr

        empty = Path(outside, "empty")
        empty.mkdir()
        checkoutless = Path(outside, "checkoutless")
        (checkoutless / "benchmarks" / "suite").mkdir(parents=True)
        (checkoutless / "benchmarks" / "suite" / "x.cpp").write_text("int main() {}\n")
        for argv, message, cwd in (
                (["bench", "--suite", "--warmups", "3", args.suite], "accepts only --device", root),
                (["bench", "--suite", "--device", "tpu", args.suite],
                 "--device for --suite is cpu, cuda, nerve or webgpu", root),
                (["bench", "--page", args.suite], "bench --page takes nothing else", root),
                (["bench", "--page", "--verbose"], "bench --page takes nothing else", root),
                (["run", "--page"], "--page applies only to bench", root),
                (["bench", "--suite", args.suite, "--device", "cpu"], "put options before it", root),
                (["run", "--suite", args.suite], "--suite applies only to bench", root),
                (["bench", "--suite", "--viz", args.suite], "does not accept --viz", root),
                (["bench", "--suite", *options], "no benchmarks/suite in", empty),
                (["bench", "--suite", *options], "is not inside an intellect checkout", checkoutless)):
            result = run(*argv, code=2, cwd=cwd)
            assert message in result.stderr, (argv, result.stderr)
        assert recorded() == before

        release_runs_refuse(args.cli, args.config, root)
        shared_history(args, options, root)
        page_validation_and_escaping(args.cli, args.config, options, args.suite, root)


if __name__ == "__main__":
    main()
