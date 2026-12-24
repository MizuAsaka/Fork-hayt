#!/bin/sh
# Capture the launcher defaults without running Wine or changing settings.ini.
set -eu
cd "$(dirname "$0")/../../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp tools/macos/play-main-mac.sh "$dir/"
cat > "$dir/hayt.sh" <<'STUB'
#!/bin/sh
set -u
echo "$HAYT_METALFX_FG/$HAYT_METALFX_FG_EXPLICIT/$HAYT_METALFX_FG_CLEAN/$HAYT_METALFX_FG_CLEAN_EXPLICIT"
STUB
chmod +x "$dir/hayt.sh"
launch() {
    env -i PATH="$PATH" HAYT_GPU=metal RAYS=0 "$@" sh "$dir/play-main-mac.sh" test.exe
}
test "$(launch)" = '1//1/'
test "$(launch HAYT_METALFX_FG=0)" = '0/1/1/'
test "$(launch HAYT_METALFX_FG_CLEAN=0)" = '1//0/1'
test "$(launch HAYT_METALFX_FG=1 HAYT_METALFX_FG_CLEAN=1)" = '1/1/1/1'
