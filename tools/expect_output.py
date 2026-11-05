#!/usr/bin/env python3
"""Run a test command; pass only if it exits 0 and its output matches a pattern.

    python tools/expect_output.py PATTERN -- COMMAND [ARGS...]

CTest's PASS_REGULAR_EXPRESSION ignores the exit code, so a program that prints
its marker and then fails still passes. This wrapper checks both. A nonzero exit
is returned unchanged, so a test's SKIP_RETURN_CODE still applies. The pattern
is a Python regular expression searched in stdout and stderr together, with `.`
matching newlines.
"""

import re
import subprocess
import sys


def main(argv):
    if len(argv) < 3 or argv[1] != "--":
        sys.exit(__doc__)
    pattern, command = argv[0], argv[2:]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = result.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
    sys.stdout.buffer.write(result.stdout)
    sys.stdout.flush()
    if result.returncode:
        print(f"expect_output: command exited {result.returncode}", file=sys.stderr)
        return result.returncode
    if not re.search(pattern, output, re.DOTALL):
        print(f"expect_output: output does not match {pattern!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
