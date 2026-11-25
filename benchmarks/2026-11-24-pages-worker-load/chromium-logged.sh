#!/bin/sh
# Chromium with its log on stderr and a NetLog next to the profile the test
# names, for a test that starts Chromium without them.
for arg; do case $arg in --user-data-dir=*) dir=${arg#--user-data-dir=};; esac; done
exec "${CHROMIUM:?set CHROMIUM to a Chromium binary}" --enable-logging=stderr --log-net-log="$dir.netlog.json" "$@"
