#!/bin/bash
# Called with a verified release ZIP. Stage builds before touching the live install.
set -euo pipefail
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
cd "$1"
zip=$2
tag=$3
# A release from a mirror (mirror-update.sh) names the mirror and the commit whose signed tag it verified.
source=${4:-https://github.com/dartersfloss/hayt.git}
expected=${5:-}
fail() { echo "$*" >&2; exit 1; }
[[ -f .hayt-root && -x setup.sh && -d Hayt.app && ! -L Hayt.app ]] ||
    fail "Keep Hayt.app in its original writable Hayt folder."
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "Invalid release tag."
mkdir .hayt-update || fail "Check folder permissions and any unfinished .hayt-update folder."
work="$PWD/.hayt-update"
backup="$work/previous"
moved=()
installed=()
finished=no
cleanup() {
    set +eu
    if [[ $finished != yes ]]; then
        for path in "${installed[@]}"; do
            mv "$path" "$stage/$path" || return 1
        done
        for path in "${moved[@]}"; do
            mv "$backup/$path" "$path" || return 1
        done
    fi
    rm -rf "$work"
}
trap cleanup EXIT
mkdir -p "$backup/target"
ditto -x -k "$zip" "$work"
stage="$work/Hayt"
app="$stage/Hayt.app"
[[ -f $stage/.hayt-root && -x $stage/setup.sh && -f $stage/apps/hayt-cli/Cargo.toml &&
   $(plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist") == "${tag#v}" &&
   $(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist") == dev.hayt.launcher ]] ||
    fail "The release is incomplete or has the wrong version."
codesign --verify --strict "$app"
paths=(Hayt.app)
if [[ -e .git ]]; then
    changes=$(git status --porcelain --untracked-files=no)
    [[ -z $changes ]] ||
        fail "Commit or stash your changes before updating."
    git fetch --no-tags "$source" "refs/tags/$tag"
    commit=$(git rev-parse 'FETCH_HEAD^{commit}')
    [[ -z $expected || $commit == "$expected" ]] || fail "The mirror changed $tag during the update."
    if git merge-base --is-ancestor "$commit" HEAD; then
        # The checkout holds this release already (it was pulled, or is past it) and only the launcher is older. The
        # release's app and bridges would be older than the sources here, so the launcher is built from these sources
        # and nothing of the release is installed.
        [[ -f "Build Launcher.command" ]] && bash "./Build Launcher.command" > "$work/launcher.log" 2>&1 ||
            fail "This checkout already has $tag, but its launcher could not be built. Run Build Launcher.command."
        finished=yes
        exit 0
    fi
    git merge-base --is-ancestor HEAD "$commit" ||
        fail "This checkout has commits that $tag does not. Update it manually (git pull)."
else
    shopt -s dotglob nullglob
    for entry in "$stage"/*; do
        case ${entry##*/} in
            Hayt.app) continue ;;
            target|bench-logs|hayt.toml|.git|.hayt-update|.hayt-backup-*) fail "Unexpected release contents." ;;
        esac
        paths+=("${entry##*/}")
    done
fi
# Back up any retired optional outputs with the rest of the update.
retire=()
fsr="$HOME/Library/Application Support/fsr4-native-macos"
if [[ ! -L target && ! -L target/metal-arm64-fsr4 && -f target/metal-arm64-fsr4/fsr4-root && ! -L target/metal-arm64-fsr4/fsr4-root ]]; then
    IFS= read -r noted < target/metal-arm64-fsr4/fsr4-root || true
    [[ $noted != /* ]] || fsr=$noted
fi
# Rebuild the Native ARM64 Metal bridge (and optional ARM64 FSR 4 bridge) when installed and llvm-mingw is present.
if [[ -s target/metal-arm64/aarch64-windows/hayt_metal.dll && ! -L target/metal-arm64 &&
      ! -L target/metal-arm64/aarch64-unix && ! -L target/metal-arm64/aarch64-windows ]]; then
    arm64_cc=""
    for cand in "$PWD"/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang \
                "$HOME/Library/Caches/hayt-macos-arm64/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang"; do
        [[ -x $cand ]] && { arm64_cc="$cand"; break; }
    done
    if [[ -n $arm64_cc ]]; then
        mkdir -p "$stage/target"
        if (cd "$stage" && HAYT_BRIDGE_ARCH=arm64 sh tools/macos/build-metal-bridge.sh target/metal-arm64 "$arm64_cc") >/dev/null 2>&1; then
            mkdir -p "$backup/target/metal-arm64/aarch64-unix" "$backup/target/metal-arm64/aarch64-windows" \
                     target/metal-arm64/aarch64-unix target/metal-arm64/aarch64-windows
            paths+=(target/metal-arm64/gpu-family target/metal-arm64/aarch64-unix/hayt_metal.so target/metal-arm64/aarch64-windows/hayt_metal.dll)
        else
            echo "The ARM64 Metal bridge was not rebuilt. Re-run ./setup.sh from System." >&2
        fi
    fi
    if [[ -s target/metal-arm64-fsr4/aarch64-windows/hayt_metal.dll && -d $fsr/src && -n $arm64_cc &&
          ! -L target/metal-arm64-fsr4 && ! -L target/metal-arm64-fsr4/aarch64-unix &&
          ! -L target/metal-arm64-fsr4/aarch64-windows ]]; then
        mkdir -p "$stage/target"
        if (cd "$stage" && HAYT_BRIDGE_ARCH=arm64 HAYT_FSR4_ROOT="$fsr" HAYT_BUILD_FSR4=1 \
                sh tools/macos/build-metal-bridge.sh target/metal-arm64-fsr4 "$arm64_cc") >/dev/null 2>&1; then
            mkdir -p "$backup/target/metal-arm64-fsr4/aarch64-unix" "$backup/target/metal-arm64-fsr4/aarch64-windows" \
                     target/metal-arm64-fsr4/aarch64-unix target/metal-arm64-fsr4/aarch64-windows
            paths+=(target/metal-arm64-fsr4/gpu-family target/metal-arm64-fsr4/aarch64-unix/hayt_metal.so target/metal-arm64-fsr4/aarch64-windows/hayt_metal.dll)
        else
            echo "The ARM64 FSR 4 bridge was not rebuilt. Install FSR 4 again from System." >&2
        fi
    fi
fi
for path in ${retire[@]+"${retire[@]}"}; do
    if [[ -e $path || -L $path ]]; then
        mkdir -p "$backup/${path%/*}"
        mv "$path" "$backup/$path"
        moved+=("$path")
    fi
done
for path in "${paths[@]}"; do
    if [[ -e $path || -L $path ]]; then
        mv "$path" "$backup/$path"
        moved+=("$path")
    fi
    mv "$stage/$path" "$path"
    installed+=("$path")
done
if [[ -e .git ]]; then
    git merge --ff-only --no-overwrite-ignore "$commit"
else
    # Preserve local edits inside replaced source directories.
    saved=$(mktemp -d "$PWD/.hayt-backup-XXXXXX")
    mv "$backup" "$saved/files"
fi
finished=yes
