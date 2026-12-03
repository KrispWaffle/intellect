"""Run `intellect bench --suite` on fixture programs that each break one rule of
benchmarks/suite/bench.hpp, and check what it records, prints and charts."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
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


def page_records(page):
    text = page.read_text()
    for needle in FORBIDDEN_IN_PAGE:
        assert needle not in text, f"the page loads something: {needle}"
    found = re.search(r'<script id="data" type="application/json">(.*?)</script>', text, re.S)
    assert found, "the page has no data"
    return json.loads(found.group(1))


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
        (runs / f"{own['time']}-{machine_name()}-seeded-Debug.json").write_text(json.dumps(own))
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


if __name__ == "__main__":
    main()
