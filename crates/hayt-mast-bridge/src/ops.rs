// Copyright (C) Hayt contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native ARM64 implementations for Mast MBI opcodes 4..=7:
// - OP_SAFE_COPY: Darwin `mach_vm_read_overwrite` (replaces Wine/Mast ReadProcessMemory)
// - OP_HASH_BYTES: ARMv8 hardware AES content hash + zero-page fast path
// - OP_COPY_AND_HASH_PAGES: fused dirty-page safe-copy + verify hash batch
// - OP_TEXTURE_WALK: cached `hayt_formats::texture::Layout` detile / tile

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use hayt_formats::texture::{Desc, Dimension, Layout, Swizzle};

pub const OP_SAFE_COPY: u32 = 4;
pub const OP_HASH_BYTES: u32 = 5;
pub const OP_COPY_AND_HASH_PAGES: u32 = 6;
pub const OP_TEXTURE_WALK: u32 = 7;
pub const OP_MEMCPY: u32 = 8;
pub const OP_MEMMOVE: u32 = 9;
pub const OP_MEMSET: u32 = 10;
pub const OP_SHADOW_SYNC_BATCH: u32 = 11;
pub const OP_SCAN_CHANGED_RANGES: u32 = 12;

pub const WALK_DETILE: u32 = 0;
pub const WALK_DETILE_ROWS: u32 = 1;
pub const WALK_DETILE_ROWS_BAND: u32 = 2;
pub const WALK_TILE: u32 = 3;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct MemCopyArgs {
    pub dst: u64,
    pub src: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct MemSetArgs {
    pub dst: u64,
    pub val: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct SafeCopyArgs {
    pub src: u64,
    pub dst: u64,
    pub len: u64,
    pub ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct HashBytesArgs {
    pub ptr: u64,
    pub len: u64,
    pub previous: u64,
    pub fast: u64,
    pub hash: u64,
    pub zero_hit: u64,
    pub ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PageVerifyReq {
    pub off_lo: u64,
    pub off_hi: u64,
    pub prev_hash: u64,
    pub out_hash: u64,
    pub zero_hit: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct CopyAndHashPagesArgs {
    pub src_base: u64,
    pub dst_base: u64,
    pub reqs_ptr: u64,
    pub reqs_len: u64,
    pub fast: u64,
    pub ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct TextureWalkArgs {
    pub dimension: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mips: u32,
    pub element_bytes: u32,
    pub block: u32,
    pub samples: u32,
    pub swizzle: u32,
    pub kind: u32,
    pub mip: u32,
    pub slice: u32,
    pub row_start: u32,
    pub row_end: u32,
    pub row_pitch: u64,
    pub depth_pitch: u64,
    pub tiled_ptr: u64,
    pub tiled_len: u64,
    pub linear_ptr: u64,
    pub linear_len: u64,
    pub ok: u64,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_read_overwrite(
        target_task: u32,
        address: u64,
        size: u64,
        data: u64,
        outsize: *mut u64,
    ) -> i32;
}

/// Copies `len` bytes from `src` to `dst` via Darwin `mach_vm_read_overwrite`,
/// returning `false` without faulting if any source page is unreadable or any
/// destination page is unwritable.
#[inline]
pub fn safe_copy_native(src: u64, dst: u64, len: u64) -> bool {
    if len == 0 {
        return true;
    }
    if src == 0 || dst == 0 {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        let mut outsize = 0u64;
        // SAFETY: `mach_vm_read_overwrite` validates both source and destination
        // ranges in the kernel and fails with a non-zero `kern_return_t` instead
        // of faulting on unmapped/protected pages.
        let kr = unsafe { mach_vm_read_overwrite(mach_task_self_, src, len, dst, &mut outsize) };
        kr == 0 && outsize == len
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (src, dst, len);
        false
    }
}

fn for_pieces(start: u64, len: u64, step: u64, mut f: impl FnMut(u64, u64)) {
    let Some(end) = start.checked_add(len) else {
        return;
    };
    let mut at = start;
    while at < end {
        let next = ((at & !(step - 1)).saturating_add(step)).min(end);
        if next <= at {
            break;
        }
        f(at, next - at);
        at = next;
    }
}

/// Mirrors `hayt_gpu::host::copy_mapped` (source-side holes zeroed in `dst`).
///
/// # Safety
/// Caller guarantees `[dst, dst + len)` is uniquely mapped and writable.
pub unsafe fn copy_mapped_native(dst: u64, src: u64, len: u64) {
    if len == 0 || safe_copy_native(src, dst, len) {
        return;
    }
    for_pieces(src, len, 64 << 10, |block, n| {
        let to = dst.wrapping_add(block - src);
        if !safe_copy_native(block, to, n) {
            for_pieces(block, n, 4 << 10, |page, pn| {
                let pto = dst.wrapping_add(page - src);
                if !safe_copy_native(page, pto, pn) {
                    // SAFETY: Caller guarantees `dst` covers `[dst, dst + len)`.
                    unsafe { (pto as *mut u8).write_bytes(0, pn as usize) };
                }
            });
        }
    });
}

#[inline]
pub fn is_all_zero_native(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on `aarch64`; every load stays strictly inside `bytes`.
        unsafe {
            let mut ptr = bytes.as_ptr();
            let mut rem = bytes.len();
            while rem >= 64 {
                let v0 = vld1q_u8(ptr);
                let v1 = vld1q_u8(ptr.add(16));
                let v2 = vld1q_u8(ptr.add(32));
                let v3 = vld1q_u8(ptr.add(48));
                let o = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
                let u = vreinterpretq_u64_u8(o);
                if (vgetq_lane_u64::<0>(u) | vgetq_lane_u64::<1>(u)) != 0 {
                    return false;
                }
                ptr = ptr.add(64);
                rem -= 64;
            }
            while rem >= 16 {
                let u = vreinterpretq_u64_u8(vld1q_u8(ptr));
                if (vgetq_lane_u64::<0>(u) | vgetq_lane_u64::<1>(u)) != 0 {
                    return false;
                }
                ptr = ptr.add(16);
                rem -= 16;
            }
            let tail = std::slice::from_raw_parts(ptr, rem);
            return tail.iter().all(|&b| b == 0);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (blocks, rest) = bytes.as_chunks::<64>();
        for b in blocks {
            let mut bits = 0u64;
            for chunk in b.chunks_exact(8) {
                bits |= u64::from_le_bytes(chunk.try_into().unwrap());
            }
            if bits != 0 {
                return false;
            }
        }
        rest.iter().all(|&b| b == 0)
    }
}

fn hash_bytes_scalar(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut lanes = [
        0xcbf2_9ce4_8422_2325u64,
        0xaf63_dc4c_8601_ec8c,
        0x9e37_79b9_7f4a_7c15,
        0x517c_c1b7_2722_0a95,
        0x2545_f491_4f6c_dd1d,
        0x6a09_e667_f3bc_c908,
        0xbb67_ae85_84ca_a73b,
        0x3c6e_f372_fe94_f82b,
    ];
    let mut nz = 0u64;
    let (blocks, rest) = bytes.as_chunks::<64>();
    for b in blocks {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let w = u64::from_le_bytes(b[i * 8..][..8].try_into().unwrap());
            nz |= w;
            *lane = (*lane ^ w).wrapping_mul(PRIME);
        }
    }
    let mut h = lanes[0];
    for (i, &lane) in lanes.iter().enumerate().skip(1) {
        h = (h ^ lane.rotate_left(7 * i as u32)).wrapping_mul(PRIME);
    }
    let (words, tail) = rest.as_chunks::<8>();
    for &c in words {
        let w = u64::from_le_bytes(c);
        nz |= w;
        h = (h ^ w).wrapping_mul(PRIME);
    }
    for &b in tail {
        nz |= u64::from(b);
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    if nz == 0 { 1 } else { h | 4 }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn hash_bytes_arm64_aes(bytes: &[u8]) -> u64 {
    use std::arch::aarch64::*;

    // SAFETY: Caller verified `aes` support; NEON is baseline on `aarch64`;
    // every pointer load stays strictly inside `bytes`.
    unsafe {
        let lane = |lo: u64, hi: u64| -> uint8x16_t {
            let pair = [lo, hi];
            vld1q_u8(pair.as_ptr().cast::<u8>())
        };
        let mut h0 = lane(0xcbf2_9ce4_8422_2325, 0xaf63_dc4c_8601_ec8c);
        let mut h1 = lane(0x9e37_79b9_7f4a_7c15, 0x517c_c1b7_2722_0a95);
        let mut h2 = lane(0x2545_f491_4f6c_dd1d, 0xd6e8_feb8_6659_fd93);
        let mut h3 = lane(0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb);
        let mut nz0 = vdupq_n_u8(0);
        let mut nz1 = vdupq_n_u8(0);

        let mut ptr = bytes.as_ptr();
        let mut rem = bytes.len();
        while rem >= 64 {
            let v0 = vld1q_u8(ptr);
            let v1 = vld1q_u8(ptr.add(16));
            let v2 = vld1q_u8(ptr.add(32));
            let v3 = vld1q_u8(ptr.add(48));
            nz0 = vorrq_u8(nz0, v0);
            nz1 = vorrq_u8(nz1, v1);
            nz0 = vorrq_u8(nz0, v2);
            nz1 = vorrq_u8(nz1, v3);
            h0 = vaesmcq_u8(vaeseq_u8(h0, v0));
            h1 = vaesmcq_u8(vaeseq_u8(h1, v1));
            h2 = vaesmcq_u8(vaeseq_u8(h2, v2));
            h3 = vaesmcq_u8(vaeseq_u8(h3, v3));
            ptr = ptr.add(64);
            rem -= 64;
        }
        while rem >= 16 {
            let v = vld1q_u8(ptr);
            nz0 = vorrq_u8(nz0, v);
            h0 = vaesmcq_u8(vaeseq_u8(h0, v));
            ptr = ptr.add(16);
            rem -= 16;
        }

        let nz_u64 = vreinterpretq_u64_u8(vorrq_u8(nz0, nz1));
        let mut nz = vgetq_lane_u64::<0>(nz_u64) | vgetq_lane_u64::<1>(nz_u64);

        let len_v = lane(
            (bytes.len() as u64) ^ 0x6c62_272e_07bb_0142,
            (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
        );
        h0 = vaesmcq_u8(vaeseq_u8(h0, veorq_u8(h1, len_v)));
        h2 = vaesmcq_u8(vaeseq_u8(h2, veorq_u8(h3, len_v)));
        let acc = vreinterpretq_u64_u8(vaesmcq_u8(vaeseq_u8(
            vaesmcq_u8(vaeseq_u8(h0, h2)),
            len_v,
        )));
        let mut h = splitmix64(vgetq_lane_u64::<0>(acc) ^ vgetq_lane_u64::<1>(acc).rotate_left(29));

        if rem >= 8 {
            let w = u64::from_le_bytes(std::slice::from_raw_parts(ptr, 8).try_into().unwrap());
            nz |= w;
            h = splitmix64(h ^ w);
            ptr = ptr.add(8);
            rem -= 8;
        }
        if rem > 0 {
            let mut tail_w = 0u64;
            for i in 0..rem {
                tail_w |= u64::from(*ptr.add(i)) << (i * 8);
            }
            nz |= tail_w;
            h = splitmix64(h ^ tail_w);
        }
        if nz == 0 { 1 } else { h | 4 }
    }
}

#[inline]
pub fn hash_bytes_native(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: Runtime check verified ARMv8 AES crypto instructions.
            return unsafe { hash_bytes_arm64_aes(bytes) };
        }
    }
    hash_bytes_scalar(bytes)
}

#[inline]
pub fn verify_page_hash_native(bytes: &[u8], previous: u64, fast: bool) -> (u64, bool) {
    if fast && previous == 1 && bytes.len() <= 65536 && is_all_zero_native(bytes) {
        return (1, true);
    }
    (hash_bytes_native(bytes), false)
}

type LayoutKey = (u32, u32, u32, u32, u32, u32, u32, u32, u32);
const LAYOUT_CACHE_CAP: usize = 4096;

fn cached_layout(key: LayoutKey) -> Option<Arc<Layout>> {
    static CACHE: OnceLock<RwLock<HashMap<LayoutKey, Arc<Layout>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = cache.read()
        && let Some(layout) = guard.get(&key)
    {
        return Some(Arc::clone(layout));
    }
    let dimension = match key.0 {
        0 => Dimension::Tex1d,
        1 => Dimension::Tex2d,
        2 => Dimension::Tex3d,
        _ => return None,
    };
    let desc = Desc {
        dimension,
        width: key.1,
        height: key.2,
        depth: key.3,
        mips: key.4,
        element_bytes: key.5,
        block: key.6,
        samples: key.7,
        swizzle: Swizzle(key.8),
    };
    let layout = Arc::new(Layout::new(&desc).ok()?);
    if let Ok(mut guard) = cache.write() {
        if guard.len() >= LAYOUT_CACHE_CAP {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&layout));
    }
    Some(layout)
}

/// Runs a `TextureWalkArgs` request using the cached `hayt_formats::texture::Layout`.
///
/// # Safety
/// Caller guarantees `tiled` and `linear` ranges are live and non-aliasing.
pub unsafe fn run_texture_walk(a: &mut TextureWalkArgs) -> bool {
    let key: LayoutKey = (
        a.dimension,
        a.width,
        a.height,
        a.depth,
        a.mips,
        a.element_bytes,
        a.block,
        a.samples,
        a.swizzle,
    );
    let Some(layout) = cached_layout(key) else {
        return false;
    };
    let Ok(tiled_len) = usize::try_from(a.tiled_len) else {
        return false;
    };
    let Ok(linear_len) = usize::try_from(a.linear_len) else {
        return false;
    };
    if (tiled_len > 0 && a.tiled_ptr == 0) || (linear_len > 0 && a.linear_ptr == 0) {
        return false;
    }
    let row_pitch = a.row_pitch as usize;
    let depth_pitch = a.depth_pitch as usize;
    let res = match a.kind {
        WALK_DETILE => {
            // SAFETY: Caller guarantees non-aliasing live buffers.
            let tiled = unsafe {
                if tiled_len == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(a.tiled_ptr as *const u8, tiled_len)
                }
            };
            let linear = unsafe {
                if linear_len == 0 {
                    &mut [][..]
                } else {
                    std::slice::from_raw_parts_mut(a.linear_ptr as *mut u8, linear_len)
                }
            };
            layout.detile(tiled, a.mip, a.slice, linear, row_pitch, depth_pitch)
        }
        WALK_DETILE_ROWS => {
            // SAFETY: Caller guarantees non-aliasing live buffers.
            let tiled = unsafe {
                if tiled_len == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(a.tiled_ptr as *const u8, tiled_len)
                }
            };
            let linear = unsafe {
                if linear_len == 0 {
                    &mut [][..]
                } else {
                    std::slice::from_raw_parts_mut(a.linear_ptr as *mut u8, linear_len)
                }
            };
            layout.detile_rows(
                tiled,
                a.mip,
                a.slice,
                linear,
                row_pitch,
                depth_pitch,
                a.row_start..a.row_end,
            )
        }
        WALK_DETILE_ROWS_BAND => {
            // SAFETY: Caller guarantees non-aliasing live buffers.
            let tiled = unsafe {
                if tiled_len == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(a.tiled_ptr as *const u8, tiled_len)
                }
            };
            let linear = unsafe {
                if linear_len == 0 {
                    &mut [][..]
                } else {
                    std::slice::from_raw_parts_mut(a.linear_ptr as *mut u8, linear_len)
                }
            };
            layout.detile_rows_band(tiled, a.mip, a.slice, linear, row_pitch, a.row_start..a.row_end)
        }
        WALK_TILE => {
            // SAFETY: Caller guarantees non-aliasing live buffers.
            let tiled = unsafe {
                if tiled_len == 0 {
                    &mut [][..]
                } else {
                    std::slice::from_raw_parts_mut(a.tiled_ptr as *mut u8, tiled_len)
                }
            };
            let linear = unsafe {
                if linear_len == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(a.linear_ptr as *const u8, linear_len)
                }
            };
            layout.tile(tiled, a.mip, a.slice, linear, row_pitch, depth_pitch)
        }
        _ => return false,
    };
    res.is_ok()
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ShadowSyncItem {
    pub src: u64,
    pub dst: u64,
    pub len: u64,
    pub widen: u32,
    pub has_widen: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ShadowSyncBatchArgs {
    pub items_ptr: u64,
    pub items_len: u64,
    pub changed: u64,
    pub ok: u64,
}

/// Compares and updates shadow buffers directly on native ARM64 (using libc `memcmp`
/// for non-widened copies and native loops for 12->16 byte widening).
///
/// # Safety
/// Every non-empty item must point to live readable `src` (`len` bytes) and live
/// writable non-aliasing `dst` (`len` bytes, or `len / 12 * 16` when `has_widen != 0`).
pub unsafe fn run_shadow_sync_batch(items: &[ShadowSyncItem]) -> u64 {
    let mut changed = 0u64;
    for item in items {
        if item.len == 0 || item.src == 0 || item.dst == 0 {
            continue;
        }
        let n = item.len as usize;
        if item.has_widen == 0 {
            // SAFETY: caller guarantees `src` and `dst` are valid, non-aliasing slices of length `n`.
            let src = unsafe { std::slice::from_raw_parts(item.src as *const u8, n) };
            let dst = unsafe { std::slice::from_raw_parts_mut(item.dst as *mut u8, n) };
            if dst != src {
                dst.copy_from_slice(src);
                changed += 1;
            }
        } else {
            let count = n / 12;
            let sp = item.src as *const u8;
            let dp = item.dst as *mut u8;
            let w = item.widen;
            let mut i = 0usize;
            // SAFETY: caller guarantees `src` (`n` bytes) and `dst` (`n / 12 * 16` bytes) are valid and non-aliasing.
            unsafe {
                while i + 4 <= count {
                    let s0 = sp.add(i * 12);
                    let d0 = dp.add(i * 16);
                    let mut diff = 0u64;
                    for k in 0..4usize {
                        let sk = s0.add(k * 12);
                        let dk = d0.add(k * 16);
                        diff |= sk.cast::<u64>().read_unaligned() ^ dk.cast::<u64>().read_unaligned();
                        diff |= u64::from(
                            sk.add(8).cast::<u32>().read_unaligned()
                                ^ dk.add(8).cast::<u32>().read_unaligned(),
                        );
                        diff |= u64::from(w ^ dk.add(12).cast::<u32>().read_unaligned());
                    }
                    if diff != 0 {
                        break;
                    }
                    i += 4;
                }
                while i < count {
                    let sk = sp.add(i * 12);
                    let dk = dp.add(i * 16);
                    let diff = (sk.cast::<u64>().read_unaligned()
                        ^ dk.cast::<u64>().read_unaligned())
                        | u64::from(
                            sk.add(8).cast::<u32>().read_unaligned()
                                ^ dk.add(8).cast::<u32>().read_unaligned(),
                        )
                        | u64::from(w ^ dk.add(12).cast::<u32>().read_unaligned());
                    if diff != 0 {
                        break;
                    }
                    i += 1;
                }
                if i < count {
                    changed += 1;
                    while i < count {
                        let sk = sp.add(i * 12);
                        let dk = dp.add(i * 16);
                        let lo = sk.cast::<u64>().read_unaligned();
                        let hi = sk.add(8).cast::<u32>().read_unaligned();
                        if dk.cast::<u64>().read_unaligned() != lo
                            || dk.add(8).cast::<u32>().read_unaligned() != hi
                            || dk.add(12).cast::<u32>().read_unaligned() != w
                        {
                            dk.cast::<u64>().write_unaligned(lo);
                            dk.add(8).cast::<u32>().write_unaligned(hi);
                            dk.add(12).cast::<u32>().write_unaligned(w);
                        }
                        i += 1;
                    }
                }
            }
        }
    }
    changed
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ScanChangedRangesArgs {
    pub ranges_ptr: u64,
    pub ranges_len: u64,
    pub start: u64,
    pub step: u64,
    pub keys_ptr: u64,
    pub out_idx_ptr: u64,
    pub out_cap: u64,
    pub out_len: u64,
    pub count: u32,
    pub view_tag: u32,
    pub ok: u64,
}

/// Scans descriptor heap slot ranges natively on ARM64 and writes indices whose
/// guest descriptor record differs from `keys[idx]`. Returns `None` if `keys`
/// is shorter than `count` or if `out_idx` overflows.
///
/// # Safety
/// Every slot address covered by `ranges` (clamped to `count`) must be mapped
/// and readable for 12 bytes at `start + idx * step`.
pub unsafe fn run_scan_changed_ranges(
    ranges: &[[u32; 2]],
    start: u64,
    step: u64,
    count: u32,
    view_tag: u32,
    keys: &[AtomicU64],
    out_idx: &mut [u32],
) -> Option<usize> {
    if keys.len() < count as usize {
        return None;
    }
    let mut written = 0usize;
    let out_cap = out_idx.len();
    if step == 32 {
        for &[first, last] in ranges {
            let end = last.min(count);
            for idx in first..end {
                let handle = start + (u64::from(idx) << 5);
                // SAFETY: caller guarantees mapped readable 12-byte record and `idx < count <= keys.len()`.
                let (tag, key, cur) = unsafe {
                    (
                        (handle as *const u32).read_unaligned(),
                        (handle.wrapping_add(4) as *const u64).read_unaligned(),
                        keys.get_unchecked(idx as usize).load(Ordering::Acquire),
                    )
                };
                if (tag == view_tag && key != 0 && cur == key)
                    || ((tag != view_tag || key == 0) && cur == 0)
                {
                    continue;
                }
                if written == out_cap {
                    return None;
                }
                out_idx[written] = idx;
                written += 1;
            }
        }
    } else {
        for &[first, last] in ranges {
            let end = last.min(count);
            for idx in first..end {
                let handle = start + u64::from(idx) * step;
                // SAFETY: caller guarantees mapped readable 12-byte record and `idx < count <= keys.len()`.
                let (tag, key, cur) = unsafe {
                    (
                        (handle as *const u32).read_unaligned(),
                        (handle.wrapping_add(4) as *const u64).read_unaligned(),
                        keys.get_unchecked(idx as usize).load(Ordering::Acquire),
                    )
                };
                if (tag == view_tag && key != 0 && cur == key)
                    || ((tag != view_tag || key == 0) && cur == 0)
                {
                    continue;
                }
                if written == out_cap {
                    return None;
                }
                out_idx[written] = idx;
                written += 1;
            }
        }
    }
    Some(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn safe_copy_handles_readonly_unreadable_and_unwritable_pages() {
        const PROT_NONE: i32 = 0;
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const MAP_PRIVATE: i32 = 0x0002;
        const MAP_ANON: i32 = 0x1000;
        const MAP_FAILED: usize = usize::MAX;
        const PAGE: usize = 16384;

        // Zero length always succeeds.
        assert!(safe_copy_native(0, 0, 0));

        // Normal copy + PROT_READ source succeeds (write-watch guard pages!).
        // SAFETY: Valid anonymous mmap pages, unmapped before returning.
        unsafe {
            let src = mmap(std::ptr::null_mut(), PAGE * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            let dst = mmap(std::ptr::null_mut(), PAGE * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            assert_ne!(src as usize, MAP_FAILED);
            assert_ne!(dst as usize, MAP_FAILED);

            std::slice::from_raw_parts_mut(src, PAGE).fill(0x5a);
            std::slice::from_raw_parts_mut(src.add(PAGE), PAGE).fill(0x3c);
            assert_eq!(mprotect(src, PAGE, PROT_READ), 0);
            assert_eq!(mprotect(src.add(PAGE), PAGE, PROT_NONE), 0);

            // Readable PROT_READ source must succeed without faulting.
            assert!(safe_copy_native(src as u64, dst as u64, PAGE as u64));
            assert!(std::slice::from_raw_parts(dst, PAGE).iter().all(|&b| b == 0x5a));

            // Unreadable PROT_NONE source must fail cleanly without faulting.
            assert!(!safe_copy_native(src.add(PAGE) as u64, dst as u64, PAGE as u64));

            // Spanning readable + unreadable must fail whole, and copy_mapped zeroes the hole.
            std::slice::from_raw_parts_mut(dst, PAGE * 2).fill(0xff);
            copy_mapped_native(dst as u64, src as u64, (PAGE * 2) as u64);
            assert!(std::slice::from_raw_parts(dst, PAGE).iter().all(|&b| b == 0x5a));
            assert!(std::slice::from_raw_parts(dst.add(PAGE), PAGE).iter().all(|&b| b == 0));

            // Unwritable PROT_READ destination must fail cleanly without faulting.
            assert_eq!(mprotect(dst, PAGE, PROT_READ), 0);
            assert!(!safe_copy_native(src as u64, dst as u64, PAGE as u64));

            assert_eq!(munmap(src, PAGE * 2), 0);
            assert_eq!(munmap(dst, PAGE * 2), 0);
        }
    }

    #[test]
    fn hash_bytes_and_batch_verify_work() {
        let zeros = vec![0u8; 4096];
        assert_eq!(verify_page_hash_native(&zeros, 0, true), (1, false));
        assert_eq!(verify_page_hash_native(&zeros, 1, true), (1, true));
        assert_eq!(verify_page_hash_native(&zeros, 1, false), (1, false));

        let mut data = vec![0u8; 4109];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        let h1 = hash_bytes_native(&data);
        assert!(h1 != 0 && h1 != 1 && h1 != 2);
        assert_eq!(h1 & 4, 4);
        data[4100] ^= 1;
        let h2 = hash_bytes_native(&data);
        assert_ne!(h1, h2);
        assert_eq!(h2 & 4, 4);

        let src = vec![0u8; 8192];
        let mut dst = vec![0xaau8; 8192];
        let mut reqs = [
            PageVerifyReq { off_lo: 0, off_hi: 4096, prev_hash: 1, out_hash: 0, zero_hit: 0 },
            PageVerifyReq { off_lo: 4096, off_hi: 8192, prev_hash: 0, out_hash: 0, zero_hit: 0 },
        ];
        // SAFETY: Valid non-aliasing slices.
        unsafe {
            for req in &mut reqs {
                let len = req.off_hi - req.off_lo;
                copy_mapped_native(dst.as_mut_ptr() as u64 + req.off_lo, src.as_ptr() as u64 + req.off_lo, len);
                let s = std::slice::from_raw_parts(dst.as_ptr().add(req.off_lo as usize), len as usize);
                let (h, hit) = verify_page_hash_native(s, req.prev_hash, true);
                req.out_hash = h;
                req.zero_hit = u64::from(hit);
            }
        }
        assert_eq!(reqs[0].out_hash, 1);
        assert_eq!(reqs[0].zero_hit, 1);
        assert_eq!(reqs[1].out_hash, 1);
        assert_eq!(reqs[1].zero_hit, 0);
    }

    #[test]
    fn is_all_zero_native_edge_lengths() {
        for &len in &[0usize, 1, 15, 16, 63, 64, 65, 4096, 65536] {
            let mut buf = vec![0u8; len];
            assert!(is_all_zero_native(&buf), "all zero len={len}");
            if len > 0 {
                for pos in [0, len / 2, len - 1] {
                    buf[pos] = 0x01;
                    assert!(!is_all_zero_native(&buf), "nonzero len={len} pos={pos}");
                    buf[pos] = 0;
                }
            }
        }
    }

    #[test]
    fn texture_walk_tile_detile_and_band_round_trip() {
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 128,
            height: 128,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D,
        };
        let layout = Layout::new(&desc).unwrap();
        let row_pitch = 128 * 4;
        let depth_pitch = row_pitch * 128;
        let mut linear_in = vec![0u8; depth_pitch];
        for (i, b) in linear_in.iter_mut().enumerate() {
            *b = (i.wrapping_mul(13) ^ (i >> 5)) as u8;
        }
        let mut tiled = vec![0u8; layout.size as usize];
        let mut tile_args = TextureWalkArgs {
            dimension: 1,
            width: 128,
            height: 128,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D.0,
            kind: WALK_TILE,
            mip: 0,
            slice: 0,
            row_start: 0,
            row_end: 0,
            row_pitch: row_pitch as u64,
            depth_pitch: depth_pitch as u64,
            tiled_ptr: tiled.as_mut_ptr() as u64,
            tiled_len: tiled.len() as u64,
            linear_ptr: linear_in.as_ptr() as u64,
            linear_len: linear_in.len() as u64,
            ok: 0,
        };
        // SAFETY: Valid non-aliasing buffers.
        assert!(unsafe { run_texture_walk(&mut tile_args) });

        let mut linear_out = vec![0u8; depth_pitch];
        let mut detile_args = TextureWalkArgs {
            kind: WALK_DETILE,
            tiled_ptr: tiled.as_ptr() as u64,
            linear_ptr: linear_out.as_mut_ptr() as u64,
            ..tile_args
        };
        assert!(unsafe { run_texture_walk(&mut detile_args) });
        assert_eq!(linear_out, linear_in);

        let mut band_out = vec![0u8; 32 * row_pitch];
        let mut band_args = TextureWalkArgs {
            kind: WALK_DETILE_ROWS_BAND,
            row_start: 16,
            row_end: 48,
            tiled_ptr: tiled.as_ptr() as u64,
            linear_ptr: band_out.as_mut_ptr() as u64,
            linear_len: band_out.len() as u64,
            ..tile_args
        };
        assert!(unsafe { run_texture_walk(&mut band_args) });
        assert_eq!(&band_out[..], &linear_in[16 * row_pitch..48 * row_pitch]);
    }

    #[test]
    fn mem_ops_args_layout_and_semantics() {
        assert_eq!(size_of::<MemCopyArgs>(), 24);
        assert_eq!(size_of::<MemSetArgs>(), 24);
        assert_eq!(size_of::<ShadowSyncItem>(), 32);
        assert_eq!(size_of::<ShadowSyncBatchArgs>(), 32);
        assert_eq!(size_of::<ScanChangedRangesArgs>(), 80);
    }
}
