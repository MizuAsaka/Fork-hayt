#!/bin/bash
# Finder can run this independently on an existing Hayt installation.
set -euo pipefail
cd "$(dirname "$0")"
src=tools/macos/launcher
version=$(awk -F'"' '/^version = "/ {print $2; exit}' Cargo.toml)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid Cargo workspace version" >&2; exit 1; }
bundle=Hayt.app/Contents
work=target/launcher
mkdir -p "$bundle/MacOS" "$bundle/Resources" "$work/Hayt.iconset"
export CLANG_MODULE_CACHE_PATH="$PWD/target/launcher-cache"
if [[ -d /Applications/Xcode.app/Contents/Developer ]]; then
    SWIFTC=(env DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun swiftc)
else
    SWIFTC=(swiftc)
fi
"${SWIFTC[@]}" -target arm64-apple-macosx15.0 -O "$src"/{RunConfig,Launch,Bindings,Controls,Update,Session,Style,SetupGuide,DualSense,App,CommunityModel,Community}.swift -o "$work/Hayt"
swift "$src/Icon.swift" "$work/Hayt.iconset"
iconutil -c icns "$work/Hayt.iconset" -o "$bundle/Resources/Hayt.icns"
# Reflect changes to registered switches and documented flags on each build.
LC_ALL=C grep -Eoh 'HAYT_[A-Z0-9_]+|WINEMSYNC' \
    crates/hayt-core/src/run_config.rs \
    tools/macos/launcher/CommunityModel.swift \
    profiles/*.toml docs/{tuning,macos,macos-arm64}.md hayt.example.toml |
    LC_ALL=C sort -u > "$bundle/Resources/switches.txt"
cp "$src"/{update.sh,mirror-update.sh,mirrors.txt,release-signers.txt} "$bundle/Resources/"
cp "$src/Info.plist" "$bundle/"
plutil -replace CFBundleShortVersionString -string "$version" "$bundle/Info.plist"
mv -f "$work/Hayt" "$bundle/MacOS/"
codesign --force --sign - Hayt.app
echo "Open Hayt.app next to setup.sh to play."
