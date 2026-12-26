#!/bin/sh
# Builds Hayt's native ARM64 Mast MBI bridge plugin (`hayt-native`):
#   sh tools/macos/build-mast-native.sh OUTPUT_DIR
# Writes:
#   OUTPUT_DIR/mast-bridges/hayt-native/libhayt_native_mast.dylib
#   OUTPUT_DIR/mast-bridges/hayt-native/bridge.conf
set -eu

out="${1:-}"
[ -n "$out" ] || { echo "usage: $0 OUTPUT_DIR" >&2; exit 2; }
script_dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$script_dir/../.." && pwd)"

CARGO_INCREMENTAL=0 cargo build --release --manifest-path "$root/Cargo.toml" -p hayt-mast-bridge

built="$root/target/release/libhayt_mast_bridge.dylib"
[ -f "$built" ] || { echo "missing built dylib: $built" >&2; exit 1; }

plug="$out/mast-bridges/hayt-native"
mkdir -p "$plug"
tmp="$(mktemp "$plug/libhayt_native_mast.tmp.XXXXXX")"
trap 'rm -f "$tmp"' EXIT

cp -f "$built" "$tmp"
install_name_tool -id @rpath/libhayt_native_mast.dylib "$tmp" 2>/dev/null || true

if [ -n "${WINE_SIGNING_IDENTITY:-}" ] && [ "$WINE_SIGNING_IDENTITY" != "-" ]; then
    codesign --force --options runtime --timestamp=none --identifier hayt_native_mast --sign "$WINE_SIGNING_IDENTITY" "$tmp"
else
    codesign -s - -f "$tmp" 2>/dev/null
fi

nm -gU "$tmp" | grep -q _mbi_bridge_entry || { echo "$built: missing _mbi_bridge_entry" >&2; exit 1; }
mv -f "$tmp" "$plug/libhayt_native_mast.dylib"

cat > "$plug/bridge.conf" <<'EOF'
library libhayt_native_mast.dylib
dll hayt_native_mast.dll
order 11
EOF
