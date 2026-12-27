#!/bin/sh
# Verifies Mast MBI ABI v1 entry point (`mbi_bridge_entry`) exported by Hayt's
# ARM64 Metal bridge: abi_version, module/export metadata, process_attach,
# hayt_metal_call(Nop), hayt_metal_call(Configure), and (when a Metal device is
# available) hayt_metal_call(Init) + process_detach.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-mast-bridge-abi.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_MAST_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$REPO/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/mast-bridges/hayt-metal/libhayt_metal_mast.dylib"
fi

test -f "$DYLIB" || { echo "missing Mast bridge dylib: $DYLIB" >&2; exit 1; }

cat > "$TMP/mast_abi_test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "bridge-config.h"
#include "mast-abi.h"

typedef uint64_t u64;
struct init_args {
    u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers, flags, host_flags;
    char name[64];
    char err[128];
    char cache[512];
};

static char g_cache_dir[512];

static size_t fake_cache_folder(char *to, size_t room) {
    size_t len = strlen(g_cache_dir) + 1;
    if (to && room >= len) memcpy(to, g_cache_dir, len);
    return len;
}

static size_t fake_mac_path(const uint16_t *path, char *to, size_t room) {
    (void)path;
    return fake_cache_folder(to, room);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    snprintf(g_cache_dir, sizeof(g_cache_dir), "%s", argv[2]);

    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }

    const hayt_mbi_bridge *(*entry)(void) = dlsym(lib, "mbi_bridge_entry");
    assert(entry != NULL);
    const hayt_mbi_bridge *b = entry();
    assert(b != NULL);
    assert(b->abi_version == HAYT_MBI_ABI_VERSION);
    assert(b->size >= sizeof(hayt_mbi_bridge));
    assert(b->module_count == 1);
    assert(b->modules != NULL);
    assert(strcmp(b->modules[0].name, "hayt_metal_mast.dll") == 0);
    assert(b->modules[0].export_count == 1);
    assert(strcmp(b->modules[0].exports[0].name, "hayt_metal_call") == 0);
    assert(strcmp(b->modules[0].exports[0].types, "iIp") == 0);

    int32_t (*metal_call)(uint32_t, void *) = b->modules[0].exports[0].function;
    assert(metal_call != NULL);

    hayt_mbi_host host;
    memset(&host, 0, sizeof(host));
    host.abi_version = HAYT_MBI_ABI_VERSION;
    host.size = (uint32_t)sizeof(host);
    host.cache_folder = fake_cache_folder;
    host.mac_path = fake_mac_path;

    assert(b->process_attach(&host) == HAYT_MBI_OK);

    // Out-of-bounds opcode must fail cleanly.
    assert(metal_call(9999u, NULL) == HAYT_MBI_FAILED);

    // Call::Nop (entry 1)
    assert(metal_call(1u, NULL) == 0);

    // Call::Configure (entry 31)
    struct hayt_bridge_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.version = HAYT_BRIDGE_CONFIG_VERSION;
    cfg.size_bytes = sizeof(cfg);
    assert(metal_call(31u, &cfg) == 0);
    assert(cfg.ok == 1);

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev != nil && [dev supportsFamily:MTLGPUFamilyApple7]) {
            struct init_args init;
            memset(&init, 0, sizeof(init));
            _Atomic uint64_t comp = 0, errs = 0, gns = 0;
            init.abi = HAYT_BRIDGE_ABI_VERSION;
            init.completion = (uint64_t)(uintptr_t)&comp;
            init.errors = (uint64_t)(uintptr_t)&errs;
            init.gpu_ns = (uint64_t)(uintptr_t)&gns;
            init.flags = 1; // skip loading archive
            snprintf(init.cache, sizeof(init.cache), "C:\\hayt\\cache\\metal");
            assert(metal_call(0u, &init) == 0);
            if (!init.ok) {
                fprintf(stderr, "Call::Init failed under Mast ABI: %s\n", init.err);
                return 3;
            }
            printf("mast-bridge-abi: Metal device=%s unified=%llu\n", init.name, (unsigned long long)init.unified);
        } else {
            printf("mast-bridge-abi: no Apple7+ Metal device present; skipped Call::Init GPU check\n");
        }
    }

    if (b->process_detach) b->process_detach();
    dlclose(lib);
    puts("mast-bridge-abi: PASS");
    return 0;
}
OBJC

/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wextra -Werror \
    -iquote "$REPO/bridge/metal" "$TMP/mast_abi_test.m" \
    -framework Foundation -framework Metal -o "$TMP/mast_abi_test"
mkdir -p "$TMP/cache"
"$TMP/mast_abi_test" "$DYLIB" "$TMP/cache"
