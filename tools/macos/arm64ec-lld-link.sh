#!/bin/sh
# Linker wrapper for `arm64ec-pc-windows-msvc` on macOS using LLVM's `lld-link`
# and the cached Microsoft ARM64EC CRT + Windows 11 SDK import libraries
# (see tools/macos/fetch-arm64ec-sdk.sh).
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -n "${HAYT_ARM64EC_SDK:-}" ]; then
    SDK_DIR="$HAYT_ARM64EC_SDK"
elif [ -d "$ROOT/target/arm64ec-sdk/crt/lib/arm64ec" ]; then
    SDK_DIR="$ROOT/target/arm64ec-sdk"
elif [ -d "$HOME/Library/Caches/hayt-macos-arm64/arm64ec-sdk/crt/lib/arm64ec" ]; then
    SDK_DIR="$HOME/Library/Caches/hayt-macos-arm64/arm64ec-sdk"
elif [ -d "$HOME/Library/Caches/winmac-macos-arm64/arm64ec-sdk/crt/lib/arm64ec" ]; then
    SDK_DIR="$HOME/Library/Caches/winmac-macos-arm64/arm64ec-sdk"
elif [ -d "$HOME/Library/Caches/victory-macos-arm64/arm64ec-sdk/crt/lib/arm64ec" ]; then
    SDK_DIR="$HOME/Library/Caches/victory-macos-arm64/arm64ec-sdk"
else
    SDK_DIR="$HOME/Library/Caches/hayt-macos-arm64/arm64ec-sdk"
fi
if [ -n "${HAYT_LLD_LINK:-}" ]; then
    LLD_LINK="$HAYT_LLD_LINK"
elif [ -n "${HAYT_LLVM_MINGW:-}" ] && [ -x "$HAYT_LLVM_MINGW/bin/lld-link" ]; then
    LLD_LINK="$HAYT_LLVM_MINGW/bin/lld-link"
elif [ -x "$ROOT/target/llvm-mingw/bin/lld-link" ]; then
    LLD_LINK="$ROOT/target/llvm-mingw/bin/lld-link"
elif [ -x "$HOME/Library/Caches/hayt-macos-arm64/target/llvm-mingw/bin/lld-link" ]; then
    LLD_LINK="$HOME/Library/Caches/hayt-macos-arm64/target/llvm-mingw/bin/lld-link"
elif [ -x "$HOME/Library/Caches/winmac-macos-arm64/target/llvm-mingw/bin/lld-link" ]; then
    LLD_LINK="$HOME/Library/Caches/winmac-macos-arm64/target/llvm-mingw/bin/lld-link"
elif [ -x "$HOME/Library/Caches/victory-macos-arm64/target/llvm-mingw/bin/lld-link" ]; then
    LLD_LINK="$HOME/Library/Caches/victory-macos-arm64/target/llvm-mingw/bin/lld-link"
elif [ -x /opt/homebrew/opt/lld/bin/lld-link ]; then
    LLD_LINK=/opt/homebrew/opt/lld/bin/lld-link
elif [ -x /opt/homebrew/bin/lld-link ]; then
    LLD_LINK=/opt/homebrew/bin/lld-link
else
    LLD_LINK=lld-link
fi
[ -d "$SDK_DIR/crt/lib/arm64ec" ] || {
    echo "ARM64EC SDK not found at $SDK_DIR: run tools/macos/fetch-arm64ec-sdk.sh first" >&2
    exit 1
}
exec "$LLD_LINK" \
    "/libpath:$SDK_DIR/crt/lib/arm64ec" \
    "/libpath:$SDK_DIR/sdk/lib/ucrt/arm64" \
    "/libpath:$SDK_DIR/sdk/lib/um/arm64" \
    "$@"
