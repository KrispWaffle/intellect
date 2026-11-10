#!/usr/bin/env python3
"""Count blank, comment, and code lines in Git-tracked and unignored files.

A code line has at least one character outside comments; a line holding only
comments counts as a comment line. String literals, including C++ raw strings
and Python docstrings, count as code. Paths are relative to the repository
root, regardless of the current directory.
"""

import argparse
import re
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

# Each pattern matches comments (group "comment") and string literals, so that
# finditer skips comment markers inside strings. Unterminated literals and block
# comments end at the line or file end instead of swallowing the rest.
C_SYNTAX = re.compile(r"""
    (?P<comment> //(?:[^\n\\]|\\.)* | /\*.*?(?:\*/|\Z) )
  | \b(?:u8|[uUL])?R"(?P<delim>[^()\\\s]{0,16})\(.*?(?:\)(?P=delim)"|\Z)
  | "(?:[^"\\\n]|\\.)*"?
  | (?:\b(?:u8|[uUL])|(?<!\w))'(?:[^'\\\n]|\\.)*'?
""", re.S | re.X)
PYTHON_SYNTAX = re.compile(r"""
    (?P<comment> \#[^\n]* )
  | '''(?:\\.|.)*?(?:'''|\Z) | \"\"\"(?:\\.|.)*?(?:\"\"\"|\Z)
  | '(?:[^'\\\n]|\\.)*'? | "(?:[^"\\\n]|\\.)*"?
""", re.S | re.X)
CMAKE_SYNTAX = re.compile(r"""
    (?P<comment> \#\[(?P<eq>=*)\[.*?(?:\](?P=eq)\]|\Z) | \#[^\n]* )
  | \[(?P<eq2>=*)\[.*?(?:\](?P=eq2)\]|\Z)
  | "(?:[^"\\]|\\.)*"?
""", re.S | re.X)
MAKE_SYNTAX = re.compile(r"""
    (?P<comment> \#[^\n]* )
  | \\. | '[^'\n]*'? | "(?:[^"\\\n]|\\.)*"?
""", re.S | re.X)
SYNTAX = {
    "C": C_SYNTAX,
    "C/C++ headers": C_SYNTAX,
    "C++": C_SYNTAX,
    "C++ headers": C_SYNTAX,
    "Python": PYTHON_SYNTAX,
    "CMake": CMAKE_SYNTAX,
    "Make": MAKE_SYNTAX,
}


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


def count_lines(text, syntax):
    """Return (lines, blank, comment, code) counts for one file's text."""
    # Replace each comment with its newlines so line numbers stay aligned.
    pieces, last = [], 0
    for match in syntax.finditer(text):
        if match.group("comment") is not None:
            pieces += [text[last:match.start()], " " + "\n" * match.group().count("\n")]
            last = match.end()
    pieces.append(text[last:])
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    code_lines = "".join(pieces).split("\n")[:len(lines)]
    blank = sum(not line.strip() for line in lines)
    code = sum(bool(line.strip()) for line in code_lines)
    return len(lines), blank, len(lines) - blank - code, code


def print_table(rows, label):
    headers = ["Files", "Lines", "Blank", "Comment", "Code"]
    width = max(len(label), len("Total"), *(len(row[0]) for row in rows))
    print(f"{label:<{width}}" + "".join(f"  {header:>9}" for header in headers))
    totals = [0] * len(headers)
    for name, values in rows + [("Total", None)]:
        if values is None:
            values = totals
        else:
            totals = [a + b for a, b in zip(totals, values)]
        print(f"{name:<{width}}" + "".join(f"  {value:9d}" for value in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Git pathspecs, e.g. src examples")
    parser.add_argument("--by-file", action="store_true", help="show each file")
    args = parser.parse_args()
    groups = defaultdict(lambda: [0] * 5)
    try:
        for name, path, language in source_files(args.paths):
            text = path.read_text(encoding="utf-8-sig")
            counts = [1, *count_lines(text, SYNTAX[language])]
            key = name if args.by_file else language
            groups[key] = [a + b for a, b in zip(groups[key], counts)]
    except (OSError, UnicodeError, subprocess.CalledProcessError) as error:
        print(f"count_loc: {error}", file=sys.stderr)
        return 1
    print_table(sorted(groups.items()), "File" if args.by_file else "Language")
    print("\nCode lines have at least one character outside comments; strings count as code.")
    print("Uses tracked and unignored files; skips symlinks and non-source files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
