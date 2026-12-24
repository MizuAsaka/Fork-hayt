#!/bin/sh
# Live host test for partitioned MTLResidencySet queue attach/detach and clean halt teardown
# (tools/metal/bridge/residency-sets.h, #648).
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-res-teardown.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint64_t u64;
#define HAYT_HAVE_MTL4 0

static id<MTLDevice> device;
static id<MTLResidencySet> residency;
static _Atomic u64 keep_ns, keep_n, keep_worst;
static _Atomic u64 rs_ns[4], rs_n[4];
static unsigned long drained_adds, drained_removes;
static u64 drained_bytes;

static u64 now_ns(void) { return 0; }
static int ct_on(void) { return 0; }
static int res_queue_on(void) { return 0; }
static int commit_lines_on(void) { return 0; }
static int keep_ms(void) { return 0; }
static int detach_on(void) { return 0; }
static u64 commit_begin(void) { return 0; }
static void commit_took(u64 b, const char *w) { (void)b; (void)w; }
static void pace_residency(id<MTLResidencySet> s) { [s commit]; }

#include "residency-sets.h"

int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) {
            puts("residency-teardown: no Apple Silicon Metal device (paravirtual/headless); skipping");
            return 0;
        }
        assert(res_partition_on() == 1);
        assert(res_bucket_count() == 3);
        assert(residency_init_sets() == 1);

        id<MTLCommandQueue> q = [device newCommandQueue];
        assert(q != nil);
        residency_attach_m3_queue(q);

        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = 1024 * 1024;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
        id<MTLBuffer> wrap = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        id<MTLBuffer> scratch = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(heap && wrap && scratch);

        make_resident(heap);
        make_resident(wrap);
        make_resident_transient(scratch);
        residency_commit_dirty("populate");

        u64 bytes = 0, count = 0;
        residency_totals(&bytes, &count);
        assert(count == 3 && bytes > 0);

        residency_detach_m3_queue(q);
        residency_end_all_on_halt();

        bytes = 999;
        count = 999;
        residency_totals(&bytes, &count);
        assert(count == 0 && bytes == 0);

        puts("residency-teardown: PASS (3 buckets attached, detached, halted, 0 bytes/allocations remaining)");
        return 0;
    }
}
OBJC

/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    -iquote "$REPO/tools/metal/bridge" -x objective-c "$TMP/test.m" \
    -framework Foundation -framework Metal -o "$TMP/test"
HAYT_METAL_RESIDENCY_PARTITION=1 "$TMP/test"
