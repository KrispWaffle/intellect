#!/bin/sh
# The JIT compiler of the clang -march=native rows: clang with the host ISA, as #106 proposes.
exec /usr/bin/clang -march=native "$@"
