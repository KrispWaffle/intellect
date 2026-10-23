#!/usr/bin/env python3
"""Publish validated benchmark summaries to the repository's results branch."""

import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from report_benchmarks import cell, read_json

BRANCH = "benchmark-results"


def save_history(results, history, repository, run_id, attempt, commit, ref):
    """Write only report data. No downloaded program or Git hook is executed."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("invalid repository")
    if not re.fullmatch(r"[1-9][0-9]*", run_id) or not re.fullmatch(r"[1-9][0-9]*", attempt):
        raise ValueError("invalid run identity")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("invalid source commit")
    # A report exists only after both captures have passed validation.
    summary = (results / "summary.md").read_text(encoding="utf-8")
    machine = read_json(results / "machine.json")
    config = read_json(results / "cpu/results/config.json")
    entry = {"id": f"{run_id}-{attempt}", "run_id": run_id, "attempt": attempt,
             "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "commit": commit, "ref": ref, "suite": config["suite"], "samples": config["samples"],
             "runner": machine["runner"], "url": f"https://github.com/{repository}/actions/runs/{run_id}"}
    destination = history / "runs" / entry["id"]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.md").write_text(summary, encoding="utf-8")
    for name in ("measurements.csv", "machine.json"):
        shutil.copyfile(results / name, destination / name)
    for device in ("cpu", "cuda"):
        shutil.copyfile(results / device / "capture.json", destination / f"{device}-capture.json")
    index = history / "runs.json"
    entries = read_json(index) if index.exists() else []
    entries = [e for e in entries if e["id"] != entry["id"]] + [entry]
    entries.sort(key=lambda e: (int(e["run_id"]), int(e["attempt"])), reverse=True)
    index.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    latest = entries[0]
    latest_path = f"runs/{latest['id']}"
    lines = ["# Intellect benchmark results", "",
             f"[Run a benchmark](https://github.com/{repository}/actions/workflows/benchmarks.yml) | "
             f"[Instructions](https://github.com/{repository}/blob/main/docs/benchmarks.md#manual-local-workflow)", "",
             f"Latest: [run {latest['run_id']}, attempt {latest['attempt']}]({latest['url']}) on "
             f"`{cell(latest['runner'])}`. [Full measurements]({latest_path}/measurements.csv).", "",
             "Summaries and measurements remain here. Raw samples and generated kernels are in each run's",
             "Actions artifact for 90 days. Timing changes are informational; correctness failures fail the workflow.",
             "Only successful runs are published. Failed runs remain visible in Actions.", "",
             "## Run history", "", "Showing the latest 50 runs. [Complete index](runs.json).", "",
             "| Recorded UTC | Report | Branch | Source | Suite | Samples |",
             "| --- | --- | --- | --- | --- | ---: |"]
    for item in entries[:50]:
        lines.append(f"| {item['recorded_utc']} | [{item['id']}](runs/{item['id']}/summary.md) | "
                     f"{cell(item['ref'])} | [{item['commit'][:12]}](https://github.com/{repository}/commit/{item['commit']}) | "
                     f"{cell(item['suite'])} | {item['samples']} |")
    latest_summary = (history / latest_path / "summary.md").read_text(encoding="utf-8")
    lines += ["", "---", "", re.sub(r"^#", "##", latest_summary, flags=re.MULTILINE)]
    (history / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--history", type=Path, required=True, help="new checkout directory")
    args = parser.parse_args()
    repository = os.environ["GITHUB_REPOSITORY"]
    # Authentication is supplied through Git's environment config, never the URL or argv.
    environment = os.environ.copy()
    auth = base64.b64encode(("x-access-token:" + os.environ["GITHUB_TOKEN"]).encode()).decode()
    environment.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                       GIT_CONFIG_VALUE_0="AUTHORIZATION: basic " + auth,
                       GIT_TERMINAL_PROMPT="0")
    args.history.mkdir(parents=True, exist_ok=False)

    def git(*arguments, check=True):
        return subprocess.run(["git", "-C", str(args.history), *arguments], env=environment, check=check)

    git("init", "--quiet")
    git("remote", "add", "origin", f"https://github.com/{repository}.git")
    exists = git("ls-remote", "--exit-code", "origin", f"refs/heads/{BRANCH}", check=False)
    if exists.returncode == 0:
        git("fetch", "--depth=1", "origin", BRANCH)
        git("checkout", "-b", BRANCH, "FETCH_HEAD")
    elif exists.returncode == 2:
        git("checkout", "--orphan", BRANCH)
    else:
        exists.check_returncode()
    save_history(args.results, args.history, repository, os.environ["GITHUB_RUN_ID"],
                 os.environ["GITHUB_RUN_ATTEMPT"], os.environ["GITHUB_SHA"], os.environ["GITHUB_REF_NAME"])
    git("config", "user.name", "github-actions[bot]")
    git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    git("add", "README.md", "runs.json", "runs")
    git("commit", "-m", f"Record benchmark run {os.environ['GITHUB_RUN_ID']} attempt {os.environ['GITHUB_RUN_ATTEMPT']}")
    # A concurrent writer fails normally instead of replacing their history.
    git("push", "origin", f"HEAD:refs/heads/{BRANCH}")
    url = f"https://github.com/{repository}/tree/{BRANCH}"
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        stream.write(f"[View benchmark results and run history]({url})\n")
    print(f"Published {url}")


if __name__ == "__main__":
    main()
