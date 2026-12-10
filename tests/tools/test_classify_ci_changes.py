"""Tests for classify_ci_changes.py: which CI mode a pull request gets from its changed files.

    python3 tests/tools/test_classify_ci_changes.py

Each test builds a small git repository in a temporary directory and runs the
script in it, as CI does. Needs only python3 and git.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent / "classify_ci_changes.py"

# A git environment that reads no configuration of the user running the tests.
GIT_ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}

PROSE = "# A page\n\nOnly prose.\n"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, env=GIT_ENV, capture_output=True, text=True, check=True
    ).stdout.strip()


def write(repo: Path, files: dict[str, str | None]) -> None:
    """Write `files`, mapping relative path to content. None deletes the file."""
    for path, text in files.items():
        full = repo / path
        if text is None:
            full.unlink()
        else:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text, encoding="utf-8")


def commit(repo: Path, files: dict[str, str | None], message: str = "change") -> str:
    write(repo, files)
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def new_repo(directory: Path, files: dict[str, str | None] | None = None) -> None:
    git(directory, "init", "--quiet", "-b", "main")
    commit(directory, {"README.md": PROSE, "src/main.cpp": "int main() { return 0; }\n", **(files or {})}, "base")


def run(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=repo, env=GIT_ENV, capture_output=True)


def parse_github_output(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        entries[key] = value
    return entries


class OnePullRequestCommit(unittest.TestCase):
    """Compare a single commit against its parent using --base."""

    def classify_after(self, changes: dict[str, str | None], base_files: dict[str, str | None] | None = None) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            new_repo(repo, base_files)
            commit(repo, changes)
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            mode = result.stdout.decode().strip()
            self.assertEqual(parse_github_output(output)["mode"], mode)
            return mode

    def test_docs_and_root_markdown_are_docs(self):
        changes = {
            "docs/api.md": PROSE,
            "docs/cuda.md": PROSE,
            "docs/stylesheets/extra.css": "body {}\n",
            "README.md": PROSE + "More.\n",
            "AGENTS.md": PROSE,
            "CLAUDE.md": "See AGENTS.md\n",
            "zensical.toml": "[project]\n",
            "requirements-docs.txt": "zensical==0.0.73\n",
            "benchmarks/README.md": PROSE,
            "benchmarks/studies/2026-12-10-note.md": PROSE,
        }
        self.assertEqual(self.classify_after(changes), "docs")

    def test_deleted_doc_page_is_docs(self):
        self.assertEqual(self.classify_after({"docs/old.md": None}, base_files={"docs/old.md": PROSE}), "docs")

    def test_docs_testing_md_is_full(self):
        # tools.suite_policy validates every registered test name against docs/testing.md.
        self.assertEqual(self.classify_after({"docs/testing.md": PROSE}), "full")
        self.assertEqual(
            self.classify_after({"docs/testing.md": None}, base_files={"docs/testing.md": PROSE}),
            "full",
        )

    def test_verify_script_and_claude_paths_are_full(self):
        # tools.suite_policy validates PATH_LABELS in scripts/verify.py; non-doc
        # dotfiles such as .claude/ also stay in full mode.
        self.assertEqual(self.classify_after({"scripts/verify.py": PROSE}), "full")
        self.assertEqual(self.classify_after({".claude/settings.json": PROSE}), "full")

    def test_invalid_or_suite_benchmark_paths_are_full(self):
        # benchmarks/suite/* is compiled and run; anything else outside benchmarks/README.md
        # and top-level benchmarks/studies/*.md must trigger full CI so suite_policy rejects it.
        for path in (
            "benchmarks/suite/kernels.cpp",
            "benchmarks/suite/README.md",
            "benchmarks/studies/results.csv",
            "benchmarks/studies/2026-12-10/notes.md",
            "benchmarks/2026-12-10/README.md",
            "benchmarks/notes.md",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.classify_after({path: PROSE}), "full")

    def test_markdown_under_source_and_test_directories_is_full(self):
        # suite_policy checks that every non-empty directory under src/ has a scripts/verify.py row.
        for path in ("src/newdir/README.md", "tests/README.md", "examples/README.md"):
            with self.subTest(path=path):
                self.assertEqual(self.classify_after({path: PROSE}), "full")

    def test_programs_and_scripts_under_docs_are_full(self):
        for path in ("docs/demo.cpp", "docs/script.py", "docs/run.sh"):
            with self.subTest(path=path):
                self.assertEqual(self.classify_after({path: "x\n"}), "full")

    def test_code_moved_into_docs_is_full(self):
        code = "int foo() { return 1; }\n" * 20
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            new_repo(repo, {"src/foo.cpp": code})
            commit(repo, {"src/foo.cpp": None, "docs/foo.md": code})
            # Without --no-renames, git reports only the destination path docs/foo.md.
            self.assertEqual(git(repo, "diff", "--name-only", "HEAD~1", "HEAD"), "docs/foo.md")
            result = run(repo, "--base", "HEAD~1")
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.decode().strip(), "full")

    def test_docs_and_code_together_are_full(self):
        self.assertEqual(
            self.classify_after({"docs/api.md": PROSE, "src/main.cpp": "int main() { return 1; }\n"}),
            "full",
        )

    def test_workflows_build_files_and_scripts_are_full(self):
        for path in (
            ".github/workflows/ci.yml",
            ".github/workflows/docs.yml",
            ".github/workflows/clean-caches.yml",
            "CMakeLists.txt",
            "CMakePresets.json",
            "tests/tools/classify_ci_changes.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.classify_after({path: "x\n"}), "full")

    def test_empty_change_is_full(self):
        self.assertEqual(self.classify_after({}), "full")

    def test_paths_with_spaces_and_newlines_are_kept_whole(self):
        self.assertEqual(
            self.classify_after({"docs/my page.md": PROSE, "docs/line\nbreak.md": PROSE}),
            "docs",
        )

    @unittest.skipIf(os.name == "nt", "Windows paths must be valid UTF-16")
    def test_non_utf8_filename_falls_back_to_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            new_repo(repo)
            raw_path = os.fsencode(repo / "src") + b"/caf\xe9.cpp"
            with open(raw_path, "wb") as fh:
                fh.write(b"int x() { return 0; }\n")
            git(repo, "add", "--all")
            git(repo, "commit", "--quiet", "-m", "non-utf8 path")
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.decode().strip(), "full")
            self.assertEqual(parse_github_output(output)["mode"], "full")

    def test_github_output_appends_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            output.write_text("other=1\n", encoding="utf-8")
            new_repo(repo)
            commit(repo, {"docs/api.md": PROSE})
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(output.read_text(encoding="utf-8"), "other=1\nmode=docs\n")


class MergeCommitOfAPullRequest(unittest.TestCase):
    """CI checks out GitHub's synthetic PR merge commit: HEAD^1 is main, HEAD^2 is the PR."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.origin = Path(self.tmp.name) / "origin"
        self.checkout = Path(self.tmp.name) / "checkout"
        self.origin.mkdir()
        self.checkout.mkdir()
        new_repo(self.origin)

    def make_pull_request(self, pr_changes: dict[str, str | None], main_changes: dict[str, str | None]) -> None:
        git(self.origin, "checkout", "--quiet", "-b", "pr")
        commit(self.origin, pr_changes, "pull request")
        git(self.origin, "checkout", "--quiet", "main")
        commit(self.origin, main_changes, "main moved on")
        git(self.origin, "merge", "--quiet", "--no-ff", "-m", "merge", "pr")
        git(self.origin, "update-ref", "refs/pull/1/merge", "HEAD")

    def fetch(self, depth: int) -> None:
        git(self.checkout, "init", "--quiet")
        git(self.checkout, "fetch", "--quiet", f"--depth={depth}", self.origin.as_uri(), "refs/pull/1/merge")
        git(self.checkout, "checkout", "--quiet", "FETCH_HEAD")

    def mode(self) -> str:
        result = run(self.checkout)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        return result.stdout.decode().strip()

    def test_only_the_pull_request_changes_count(self):
        # main changed C++ after the PR branched; that change is not part of the PR.
        self.make_pull_request({"docs/api.md": PROSE}, {"src/main.cpp": "int main() { return 1; }\n"})
        self.fetch(depth=2)
        self.assertEqual(self.mode(), "docs")

    def test_code_in_the_pull_request_is_full(self):
        self.make_pull_request({"src/main.cpp": "int main() { return 1; }\n"}, {"docs/api.md": PROSE})
        self.fetch(depth=2)
        self.assertEqual(self.mode(), "full")

    def test_shallow_checkout_without_parents_is_full(self):
        self.make_pull_request({"docs/a.md": PROSE}, {"docs/b.md": PROSE})
        self.fetch(depth=1)
        self.assertEqual(self.mode(), "full")

    def test_non_merge_commit_is_full(self):
        commit(self.origin, {"docs/a.md": PROSE})
        result = run(self.origin)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout.decode().strip(), "full")


if __name__ == "__main__":
    unittest.main()
