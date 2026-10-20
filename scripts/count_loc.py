#!/usr/bin/env python3
"""Count physical source lines in Git-tracked and unignored files.

Nonblank lines include comments. This is not a parser-based code-only count.
Paths are relative to the repository root, regardless of the current directory.
"""

import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
LANGUAGES = {
    ".c": "C",
    ".h": "C/C++ headers",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++ headers",
    ".hxx": "C++ headers",
    ".py": "Python",
    ".cmake": "CMake",
}
FILENAMES = {"CMakeLists.txt": "CMake", "Makefile": "Make"}


def source_files(paths):
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z",
         "--", *(paths or ["."])],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    for name in sorted(set(result.stdout.decode("utf-8").split("\0")) - {""}):
        path = ROOT / name
        language = FILENAMES.get(path.name) or LANGUAGES.get(path.suffix.lower())
        if language and not path.is_symlink() and path.is_file():
            yield name, path, language


def print_table(rows, label):
    width = max(len(label), len("Total"), *(len(row[0]) for row in rows))
    print(f"{label:<{width}}  {'Files':>7}  {'Lines':>9}  {'Blank':>9}  {'Nonblank':>9}")
    totals = [0, 0, 0, 0]
    for name, values in rows:
        print(f"{name:<{width}}  {values[0]:7d}  {values[1]:9d}  "
              f"{values[2]:9d}  {values[3]:9d}")
        totals = [a + b for a, b in zip(totals, values)]
    print(f"{'Total':<{width}}  {totals[0]:7d}  {totals[1]:9d}  "
          f"{totals[2]:9d}  {totals[3]:9d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Git pathspecs, e.g. src examples")
    parser.add_argument("--by-file", action="store_true", help="show each file")
    args = parser.parse_args()
    groups = defaultdict(lambda: [0, 0, 0, 0])
    try:
        for name, path, language in source_files(args.paths):
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            blank = sum(not line.strip() for line in lines)
            counts = [1, len(lines), blank, len(lines) - blank]
            key = name if args.by_file else language
            groups[key] = [a + b for a, b in zip(groups[key], counts)]
    except (OSError, UnicodeError, subprocess.CalledProcessError) as error:
        print(f"count_loc: {error}", file=sys.stderr)
        return 1
    print_table(sorted(groups.items()), "File" if args.by_file else "Language")
    print("\nNonblank includes comments. Counts include tests and examples.")
    print("Uses tracked and unignored files; skips symlinks and non-source files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
