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

has_local_sign_id() {
    [ -n "$1" ] && security find-identity -v -p codesigning 2>/dev/null | grep -Fq "\"$1\""
}
sign_id="${WINE_SIGNING_IDENTITY:-}"
if [ -z "$sign_id" ]; then
    for mast_cand in \
        "${HAYT_MAST_DIR:+$HAYT_MAST_DIR/mast.framework/mast}" \
        "$root/target/mast/mast.framework/mast" \
        "$root/target/mast/mast.framework/Versions/Current/mast"; do
        [ -n "$mast_cand" ] && [ -f "$mast_cand" ] || continue
        cand_id="$(codesign -dvv "$mast_cand" 2>&1 | awk -F= '/^Authority=/{print $2; exit}')"
        if has_local_sign_id "$cand_id"; then
            sign_id="$cand_id"
            break
        fi
    done
fi
if [ -z "$sign_id" ] && [ -f "$out/mast-bridges/hayt-metal/libhayt_metal_mast.dylib" ]; then
    cand_id="$(codesign -dvv "$out/mast-bridges/hayt-metal/libhayt_metal_mast.dylib" 2>&1 \
        | awk -F= '/^Authority=/{print $2; exit}')"
    if has_local_sign_id "$cand_id"; then
        sign_id="$cand_id"
    fi
fi
if [ -n "$sign_id" ] && [ "$sign_id" != "-" ]; then
    codesign --force --options runtime --timestamp=none --identifier hayt_native_mast --sign "$sign_id" "$tmp"
else
    codesign -s - -f "$tmp" 2>/dev/null
fi

nm -gU "$tmp" | grep -q _mbi_bridge_entry || { echo "$built: missing _mbi_bridge_entry" >&2; exit 1; }
mv -f "$tmp" "$plug/libhayt_native_mast.dylib"
chmod 755 "$plug/libhayt_native_mast.dylib"

cat > "$plug/bridge.conf" <<'EOF'
library libhayt_native_mast.dylib
dll hayt_native_mast.dll
order 11
EOF
