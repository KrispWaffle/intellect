#!/bin/bash
# Writes gcc, clang and cxx wrappers into OUT_DIR. Each runs the real compiler
# under GNU time and appends "peak_KB seconds exit name cwd sources" to LOG.
# wait4 reports the largest resident set of the compiler and every subprocess
# it waited for (cc1, as, ld), so the peak covers the whole compile.
#   make_wrappers.sh OUT_DIR LOG [GCC CLANG CXX]
set -eu
out=$1 log=$2
mkdir -p "$out"
for pair in "gcc:${3:-/usr/bin/gcc}" "clang:${4:-/usr/bin/clang}" "cxx:${5:-/usr/bin/c++}"; do
  name=${pair%%:*} real=${pair#*:}
  cat > "$out/$name" <<WRAP
#!/bin/bash
t=\$(mktemp)
/usr/bin/time -o "\$t" -f "%M %e %x" $real "\$@"
rc=\$?
peak=\$(tail -1 "\$t"); rm -f "\$t"
src=""; for a in "\$@"; do case "\$a" in *.c|*.ll|*.s|*.cpp|*.cc) src="\$src \$a";; esac; done
echo "\$peak $name \$PWD\$src" >> $log
exit \$rc
WRAP
  chmod +x "$out/$name"
done
