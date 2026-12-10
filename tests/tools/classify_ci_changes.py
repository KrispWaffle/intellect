#!/usr/bin/env python3
"""Decide how much of CI a pull request needs, from the files it changed.

A pull request that changes only documentation does not need the C++ build and
test matrix. It still gets the documentation checks in the `docs` job.

    python3 tests/tools/classify_ci_changes.py
    python3 tests/tools/classify_ci_changes.py --github-output "$GITHUB_OUTPUT"

The mode is one of:

    docs    only documentation or study writeups changed; skip the C++ test matrix
    full    anything else, so CI runs every job

Without --base, the script reads the merge commit that GitHub checks out for a
pull request: HEAD^1 is main and HEAD^2 is the pull request. It needs
`fetch-depth: 2`. If either parent is missing, git fails, or the diff is empty,
the mode is `full`. With --base, it compares that commit to HEAD. Run it from
the repository root.
"""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path, PurePosixPath
import subprocess
import sys


# Files under docs/ that no C++ build or CTest target reads, except the files in
# TESTED_DOC_FILES below. A script or program under docs/ still triggers full CI.
DOCS_SUFFIXES = {
    ".md", ".html", ".xml", ".css", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf", ".txt",
}
DOCS_ONLY_FILES = {
    "zensical.toml",
    "requirements-docs.txt",
    "benchmarks/README.md",
    "LICENSE",
    "CITATION.cff",
}
# tools.suite_policy reads docs/testing.md and requires every registered CTest
# test to be named there in backticks, which needs a configured CMake build.
# (docs/api.md's optimizer helper snippets are checked directly by the `docs` job.)
TESTED_DOC_FILES = {"docs/testing.md"}


class Mode(str, Enum):
    DOCS = "docs"
    FULL = "full"


def is_docs_only_path(path: str) -> bool:
    if not path:
        return False
    pure = PurePosixPath(path.replace("\\", "/"))
    parts = pure.parts
    if not parts or pure.is_absolute() or any(part in ("..", "") for part in parts):
        return False
    normalized = pure.as_posix()
    if normalized.lower() in TESTED_DOC_FILES:
        return False
    if normalized in DOCS_ONLY_FILES:
        return True
    # Root-level markdown files such as README.md, AGENTS.md, CLAUDE.md.
    if len(parts) == 1 and pure.suffix.lower() == ".md":
        return True
    # Top-level study writeups under benchmarks/studies/*.md. Any other path under
    # benchmarks/ (including benchmarks/suite/ or nested/non-.md files that violate
    # suite_policy.check_benchmarks) must run full CI.
    if (len(parts) == 3 and parts[0] == "benchmarks" and parts[1] == "studies"
            and pure.suffix.lower() == ".md"):
        return True
    if parts[0] == "docs" and pure.suffix.lower() in DOCS_SUFFIXES:
        return True
    return False


def classify(paths: list[str] | None) -> Mode:
    if not paths or not all(is_docs_only_path(p) for p in paths):
        return Mode.FULL
    return Mode.DOCS


def git(repo_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True)


def changed_files_from_git(repo_root: Path, base: str | None) -> list[str] | None:
    """Return the files that differ between `base` and HEAD, or None if git cannot tell."""
    if base is None:
        for parent in ("HEAD^1", "HEAD^2"):
            if git(repo_root, "rev-parse", "--verify", "--quiet", parent).returncode != 0:
                return None
        base = "HEAD^1"

    # --no-renames lists both the old and the new path of a moved file, so moving
    # code into docs/ still counts as a code change. -z keeps spaces and newlines intact.
    diff = git(repo_root, "diff", "--no-renames", "--name-only", "-z", base, "HEAD")
    if diff.returncode != 0:
        print(diff.stderr.decode(errors="replace"), file=sys.stderr, end="")
        return None
    try:
        decoded = diff.stdout.decode("utf-8")
    except UnicodeDecodeError as err:
        print(f"warning: non-UTF-8 path in git diff ({err}); falling back to full", file=sys.stderr)
        return None
    return [p for p in decoded.split("\0") if p]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="compare this commit to HEAD (default: HEAD^1 of a merge commit)")
    parser.add_argument("--github-output", metavar="PATH", help="append mode=<mode> to this file")
    args = parser.parse_args(argv)

    paths = changed_files_from_git(Path.cwd(), args.base)
    mode = classify(paths)

    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as out:
            out.write(f"mode={mode.value}\n")
    print(mode.value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
