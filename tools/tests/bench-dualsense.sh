#!/bin/bash
# From the repository root. Optional first argument is a text file of peaks.
set -euo pipefail
work=$(mktemp -d /private/tmp/hayt-measure.XXXXXXXX)
trap 'rm -f "$work"/{pad,settings}; rmdir "$work"' EXIT
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Werror \
    bridge/metal/bench-dualsense.m -framework AppKit -framework QuartzCore \
    -framework CoreHaptics -framework CoreAudio -framework GameController -o "$work/pad"
export CLANG_MODULE_CACHE_PATH="$PWD/target/launcher-cache"
swiftc -O -D BENCH apps/launcher/Bindings.swift apps/launcher/RunConfig.swift apps/launcher/Launch.swift tools/tests/Launcher.swift -o "$work/settings"
# Objective-C columns: name, wall ns/op, CPU ns/op, net bytes and blocks.
# Callback columns: name, median, p95, p99 (ns) and an output checksum.
# Swift columns: name, wall ns/op and a result checksum.
for i in {1..5}; do
    "$work/pad" < "${1:-/dev/null}" 2>/dev/null | sed "s/^/arm64 /"
    "$work/settings" | sed 's/^/settings /'
done
