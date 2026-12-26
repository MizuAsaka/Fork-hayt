#!/bin/sh
# Verifies Mast MBI ABI v1 entry point (`mbi_bridge_entry`) exported by Hayt's
# native ARM64 Rust bridge (`libhayt_native_mast.dylib`): metadata, process_attach,
# OP_VERSION, OP_ZLIB_INFLATE round-trip, invalid opcode failure, and process_detach.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-mast-native-abi.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${NATIVE_MAST_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$REPO/tools/macos/build-mast-native.sh" "$TMP/out"
    DYLIB="$TMP/out/mast-bridges/hayt-native/libhayt_native_mast.dylib"
fi

test -f "$DYLIB" || { echo "missing native Mast bridge dylib: $DYLIB" >&2; exit 1; }

cat > "$TMP/native_abi_test.c" <<'C'
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "mast-abi.h"

struct version_args {
    uint64_t abi, flags, ok;
};

struct zlib_args {
    uint64_t src, src_len, dst, dst_len, written, ok;
};

struct safe_copy_args {
    uint64_t src, dst, len, ok;
};

struct hash_bytes_args {
    uint64_t ptr, len, previous, fast, hash, zero_hit, ok;
};

struct page_verify_req {
    uint64_t off_lo, off_hi, prev_hash, out_hash, zero_hit;
};

struct mem_copy_args {
    uint64_t dst, src, len;
};

struct mem_set_args {
    uint64_t dst, val, len;
};

struct copy_and_hash_pages_args {
    uint64_t src_base, dst_base, reqs_ptr, reqs_len, fast, ok;
};

int main(int argc, char **argv) {
    assert(argc == 2);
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
    assert(strcmp(b->modules[0].name, "hayt_native_mast.dll") == 0);
    assert(b->modules[0].export_count == 1);
    assert(strcmp(b->modules[0].exports[0].name, "hayt_native_call") == 0);
    assert(strcmp(b->modules[0].exports[0].types, "iIp") == 0);

    int32_t (*native_call)(uint32_t, void *) = b->modules[0].exports[0].function;
    assert(native_call != NULL);

    hayt_mbi_host host;
    memset(&host, 0, sizeof(host));
    host.abi_version = HAYT_MBI_ABI_VERSION;
    host.size = (uint32_t)sizeof(host);
    assert(b->process_attach(&host) == HAYT_MBI_OK);

    assert(native_call(9999u, NULL) == HAYT_MBI_FAILED);
    assert(native_call(0u, NULL) == HAYT_MBI_FAILED);

    struct version_args ver;
    memset(&ver, 0, sizeof(ver));
    assert(native_call(0u, &ver) == HAYT_MBI_OK);
    assert(ver.ok == 1);
    assert(ver.abi == 1);
    assert((ver.flags & 0xfb) == 0xfb);

    static const uint8_t hello_zlib[16] = {
        0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57,
        0xc8, 0x40, 0x27, 0x01, 0x68, 0x03, 0x08, 0xb1,
    };
    const char *expected = "hello hello hello hello";
    uint8_t out[64];
    memset(out, 0, sizeof(out));
    struct zlib_args z;
    z.src = (uint64_t)(uintptr_t)hello_zlib;
    z.src_len = sizeof(hello_zlib);
    z.dst = (uint64_t)(uintptr_t)out;
    z.dst_len = sizeof(out);
    z.written = 0;
    z.ok = 0;
    assert(native_call(1u, &z) == HAYT_MBI_OK);
    assert(z.ok == 1);
    assert(z.written == strlen(expected));
    assert(memcmp(out, expected, strlen(expected)) == 0);

    uint8_t copy_dst[64];
    memset(copy_dst, 0, sizeof(copy_dst));
    struct safe_copy_args sc = {
        (uint64_t)(uintptr_t)out,
        (uint64_t)(uintptr_t)copy_dst,
        strlen(expected),
        0,
    };
    assert(native_call(4u, &sc) == HAYT_MBI_OK);
    assert(sc.ok == 1);
    assert(memcmp(copy_dst, expected, strlen(expected)) == 0);

    uint8_t zeros[256];
    memset(zeros, 0, sizeof(zeros));
    struct hash_bytes_args hb = { (uint64_t)(uintptr_t)zeros, sizeof(zeros), 1, 1, 0, 0, 0 };
    assert(native_call(5u, &hb) == HAYT_MBI_OK);
    assert(hb.ok == 1 && hb.hash == 1 && hb.zero_hit == 1);

    struct hash_bytes_args hb2 = { (uint64_t)(uintptr_t)copy_dst, strlen(expected), 0, 0, 0, 0, 0 };
    assert(native_call(5u, &hb2) == HAYT_MBI_OK);
    assert(hb2.ok == 1 && (hb2.hash & 4) == 4 && hb2.zero_hit == 0);

    struct page_verify_req reqs[2] = {
        { 0, sizeof(zeros), 1, 0, 0 },
        { 0, strlen(expected), 0, 0, 0 },
    };
    uint8_t batch_buf[256 + 64];
    memset(batch_buf, 0, sizeof(batch_buf));
    memcpy(batch_buf + sizeof(zeros), copy_dst, strlen(expected));
    reqs[1].off_lo = sizeof(zeros);
    reqs[1].off_hi = sizeof(zeros) + strlen(expected);
    struct copy_and_hash_pages_args ch = {
        0,
        (uint64_t)(uintptr_t)batch_buf,
        (uint64_t)(uintptr_t)reqs,
        2,
        1,
        0,
    };
    assert(native_call(6u, &ch) == HAYT_MBI_OK);
    assert(ch.ok == 1);
    assert(reqs[0].out_hash == 1 && reqs[0].zero_hit == 1);
    assert(reqs[1].out_hash == hb2.hash && reqs[1].zero_hit == 0);

    uint8_t mem_buf[4096];
    struct mem_set_args ms = { (uint64_t)(uintptr_t)mem_buf, 0x3c, sizeof(mem_buf) };
    assert(native_call(10u, &ms) == HAYT_MBI_OK);
    for (size_t i = 0; i < sizeof(mem_buf); i++) assert(mem_buf[i] == 0x3c);

    uint8_t mem_src[1024];
    for (size_t i = 0; i < sizeof(mem_src); i++) mem_src[i] = (uint8_t)(i * 13u + 7u);
    struct mem_copy_args mc = { (uint64_t)(uintptr_t)mem_buf, (uint64_t)(uintptr_t)mem_src, sizeof(mem_src) };
    assert(native_call(8u, &mc) == HAYT_MBI_OK);
    assert(memcmp(mem_buf, mem_src, sizeof(mem_src)) == 0);

    struct mem_copy_args mm = { (uint64_t)(uintptr_t)(mem_buf + 17), (uint64_t)(uintptr_t)mem_buf, 512 };
    assert(native_call(9u, &mm) == HAYT_MBI_OK);
    assert(memcmp(mem_buf + 17, mem_src, 512) == 0);

    b->process_detach();
    dlclose(lib);
    printf("ok: mast-native-abi\n");
    return 0;
}
C

/usr/bin/clang -arch arm64 -O2 -I"$REPO/bridge/metal" "$TMP/native_abi_test.c" -o "$TMP/native_abi_test"
"$TMP/native_abi_test" "$DYLIB"
