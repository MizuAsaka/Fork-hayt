#!/bin/sh
# Unified Tier 3 macOS host regression suite for Hayt.
# Runs ARM64 Metal bridge build, Rust<->Obj-C BridgeConfig ABI parity, CLI config resolver,
# clean-room bench unit tests, Swift launcher unit tests + Xcode SwiftUI type-check, and
# synthetic Metal / host regression tests. No Wine, no title files, no network access.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-run-host.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

step() {
    printf '\n==> [tier3] %s\n' "$1"
}

step "Build native hayt host CLI (hayt-cli)"
CARGO_INCREMENTAL=0 cargo build -p hayt-cli
export CLI_BIN="$REPO/target/debug/hayt"

step "Build ARM64 Metal bridge"
sh tools/macos/build-metal-bridge.sh "$TMP/metal-arm64" none
test -f "$TMP/metal-arm64/aarch64-unix/hayt_metal.so"
test -f "$TMP/metal-arm64/arm64-unix/hayt_metal.dylib"
export BRIDGE_DYLIB="$TMP/metal-arm64/arm64-unix/hayt_metal.dylib"

step "Rust <-> Obj-C BridgeConfig ABI 41 parity"
sh tools/tests/bridge-abi-parity.sh

step "CLI config resolver & doctor --json"
sh tools/tests/config-resolver.sh

step "Clean-room benchmark suite unit tests"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/bench -p "test_*.py" -v

step "Bailout-safe live smoke harness self-tests"
PYTHONDONTWRITEBYTECODE=1 python3 tools/tests/live-smoke.py --self-test

step "Swift launcher unit test suites (BindingTests, Updates, CommunityTests, Launcher)"
swiftc tools/macos/launcher/Bindings.swift tools/macos/tests/BindingTests.swift -o "$TMP/binding-tests"
"$TMP/binding-tests"
swiftc tools/macos/launcher/Update.swift tools/macos/tests/Updates.swift -o "$TMP/update-tests"
"$TMP/update-tests"
swiftc tools/macos/launcher/Bindings.swift tools/macos/launcher/Launch.swift tools/macos/launcher/RunConfig.swift \
    tools/macos/launcher/CommunityModel.swift tools/macos/tests/CommunityTests.swift -o "$TMP/community-tests"
"$TMP/community-tests"
swiftc tools/macos/launcher/Bindings.swift tools/macos/launcher/Launch.swift tools/macos/launcher/RunConfig.swift \
    tools/macos/tests/Launcher.swift -o "$TMP/launcher-tests"
"$TMP/launcher-tests"

if [ -d "/Applications/Xcode.app/Contents/Developer" ]; then
    step "Full 12-file SwiftUI launcher type-check (Xcode)"
    DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun swiftc \
        -target arm64-apple-macosx15.0 -typecheck \
        tools/macos/launcher/RunConfig.swift \
        tools/macos/launcher/Launch.swift \
        tools/macos/launcher/Bindings.swift \
        tools/macos/launcher/Controls.swift \
        tools/macos/launcher/Update.swift \
        tools/macos/launcher/Session.swift \
        tools/macos/launcher/Style.swift \
        tools/macos/launcher/SetupGuide.swift \
        tools/macos/launcher/DualSense.swift \
        tools/macos/launcher/App.swift \
        tools/macos/launcher/CommunityModel.swift \
        tools/macos/launcher/Community.swift
else
    printf '==> [tier3] Xcode.app not installed; skipping full SwiftUI macro type-check\n'
fi

for test_script in \
    tools/tests/bridge-config-apply.sh \
    tools/tests/fg-scene-latch.sh \
    tools/tests/residency-teardown.sh \
    tools/tests/visual-shot-roundtrip.sh \
    tools/macos/tests/present-in-turn.sh \
    tools/macos/tests/mtl4-cmd.sh \
    tools/macos/tests/fg-settle.sh \
    tools/macos/tests/fg-settle-hud.sh \
    tools/macos/tests/residency-partition.sh \
    tools/macos/tests/fg-spacing.sh \
    tools/macos/tests/archive-batch.sh \
    tools/macos/tests/msc-pool.sh \
    tools/macos/tests/placed-atomic.sh \
    tools/macos/tests/matmul-dispatch.sh \
    tools/macos/tests/game-app.sh \
    tools/macos/tests/picture-viewport.sh \
    tools/macos/tests/indirect-scratch.sh \
    tools/macos/tests/rt-overlap.sh \
    tools/macos/tests/fg-drawable.sh \
    tools/macos/tests/fg-ui-bindings.sh \
    tools/macos/tests/fg-guard-ui-split.sh \
    tools/macos/tests/fg-ui-split.sh \
    tools/macos/tests/hdr-shadows.sh \
    tools/macos/tests/hud-thermal.sh \
    tools/macos/tests/shadow-backoff.sh \
    tools/macos/tests/tex-census.sh \
    tools/macos/tests/frame-pace.sh \
    tools/macos/tests/saves-folder.sh \
    tools/macos/tests/ambient-smooth.sh \
    tools/macos/tests/mfx-calm.sh \
    tools/macos/tests/single-clamp.sh
do
    step "$test_script"
    sh "$test_script"
done

printf '\n==> [tier3] ALL HOST TESTS PASSED\n'
