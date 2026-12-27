//! Guest-side wrapper for the native ARM64 Mast MBI bridge (`hayt_native_mast.dll`).
//!
//! When running under Mast (`hayt_core::under_mast()`) and `HAYT_MAST_NATIVE != "0"`,
//! lazily loads `hayt_native_mast.dll` and dispatches hot pure-Rust / Darwin VM
//! workloads directly to native ARM64 in the shared guest address space.
//! Returns `None` / `false` outside Mast or when the bridge or capability bit is
//! unavailable so callers fall back transparently to their in-guest implementations.

#![cfg_attr(not(windows), allow(dead_code))]

pub const NATIVE_ABI_VERSION: u64 = 1;

pub const OP_VERSION: u32 = 0;
pub const OP_ZLIB_INFLATE: u32 = 1;
pub const OP_BCPACK_INIT: u32 = 2;
pub const OP_BCPACK_DECODE: u32 = 3;
pub const OP_SAFE_COPY: u32 = 4;
pub const OP_HASH_BYTES: u32 = 5;
pub const OP_COPY_AND_HASH_PAGES: u32 = 6;
pub const OP_TEXTURE_WALK: u32 = 7;
pub const OP_MEMCPY: u32 = 8;
pub const OP_MEMMOVE: u32 = 9;
pub const OP_MEMSET: u32 = 10;

pub const CAP_ZLIB: u64 = 1 << 0;
pub const CAP_BCPACK: u64 = 1 << 1;
pub const CAP_BCPACK_READY: u64 = 1 << 2;
pub const CAP_SAFE_COPY: u64 = 1 << 3;
pub const CAP_HASH_BYTES: u64 = 1 << 4;
pub const CAP_COPY_AND_HASH_PAGES: u64 = 1 << 5;
pub const CAP_TEXTURE_WALK: u64 = 1 << 6;
pub const CAP_MEM_OPS: u64 = 1 << 7;

/// Minimum byte length before crossing Mast's MBI trampoline to native ARM64
/// `memcpy` / `memmove` / `memset`. Below this threshold, inline SSE2 loops avoid
/// trampoline overhead and Mast's ERMS `rep movsb` / `rep stosb` fallback.
pub const FAST_MEM_NATIVE_THRESHOLD: usize = 512;

/// Fast `fmodf` core computed in `f64` for finite inputs whose quotient fits in
/// `|x / y| < 2^28` (where `trunc(x/y) * y` is exact in 53-bit IEEE-754 `f64`).
/// Returns `None` outside that domain so callers fall back to the host `fmodf`.
#[inline]
pub fn fast_fmodf_core(x: f32, y: f32) -> Option<f32> {
    if !x.is_finite() || !y.is_finite() || y == 0.0 {
        return None;
    }
    let xd = f64::from(x);
    let yd = f64::from(y);
    let q = xd / yd;
    if !(q.abs() < 268_435_456.0) {
        return None;
    }
    let trunc_q = (q as i64) as f64;
    let mut r = xd - trunc_q * yd;
    let ayd = yd.abs();
    if r.abs() >= ayd {
        r = if r > 0.0 { r - ayd } else { r + ayd };
    }
    if r == 0.0 {
        return Some(0.0f32.copysign(x));
    }
    if (r < 0.0) != x.is_sign_negative() {
        return None;
    }
    Some(r as f32)
}

/// Fast `exp2f` core computed in `f64` using a degree-7 Horner polynomial over
/// `f in [-0.5, 0.5]` (truncation error `< 2e-10`, `< 0.002` ULP of `f32`).
/// Returns `None` outside `[-126.0, 127.0]` so callers fall back to host `exp2f`.
#[inline]
pub fn fast_exp2f_core(x: f32) -> Option<f32> {
    if !(-126.0..=127.0).contains(&x) {
        return None;
    }
    let k = if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    };
    let f = f64::from(x) - f64::from(k);
    let t = f * core::f64::consts::LN_2;
    let poly = 1.0
        + t * (1.0
            + t * (0.5
                + t * ((1.0 / 6.0)
                    + t * ((1.0 / 24.0)
                        + t * ((1.0 / 120.0)
                            + t * ((1.0 / 720.0) + t * (1.0 / 5040.0)))))));
    let scale = f64::from_bits(((1023 + k) as u64) << 52);
    Some((poly * scale) as f32)
}

/// Bit-exact IEEE-754 `floorf` using pure SSE2 (`cvttss2si`/`cvtsi2ss`),
/// avoiding `ucrtbase!floorf` calls under Mast.
#[inline]
pub fn fast_floorf_core(x: f32) -> f32 {
    if x == 0.0 {
        return x; // preserves +0.0 and -0.0
    }
    if x.abs() < 8_388_608.0 {
        let t = (x as i32) as f32;
        return if x < t { t - 1.0 } else { t };
    }
    // NaN (quieten via x + x), ±inf, or |x| >= 2^23 (already integral).
    if x.is_nan() { x + x } else { x }
}

/// Bit-exact IEEE-754 `ceilf` using pure SSE2 (`cvttss2si`/`cvtsi2ss`),
/// avoiding `ucrtbase!ceilf` calls under Mast.
#[inline]
pub fn fast_ceilf_core(x: f32) -> f32 {
    if x == 0.0 {
        return x;
    }
    if x.abs() < 8_388_608.0 {
        let t = (x as i32) as f32;
        let r = if x > t { t + 1.0 } else { t };
        return if r == 0.0 { 0.0f32.copysign(x) } else { r };
    }
    if x.is_nan() { x + x } else { x }
}

pub const WALK_DETILE: u32 = 0;
pub const WALK_DETILE_ROWS: u32 = 1;
pub const WALK_DETILE_ROWS_BAND: u32 = 2;
pub const WALK_TILE: u32 = 3;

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

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type NativeCall = unsafe extern "system" fn(u32, *mut c_void) -> i32;

    #[repr(C)]
    #[derive(Default)]
    struct VersionArgs {
        abi: u64,
        flags: u64,
        ok: u64,
    }

    #[repr(C)]
    struct ZlibArgs {
        src: u64,
        src_len: u64,
        dst: u64,
        dst_len: u64,
        written: u64,
        ok: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct BcpackInitArgs {
        tables: u64,
        tables_len: u64,
        ok: u64,
    }

    #[repr(C)]
    struct BcpackDecodeArgs {
        mode: u64,
        src: u64,
        src_len: u64,
        dst: u64,
        dst_len: u64,
        ok: u64,
    }

    #[repr(C)]
    struct SafeCopyArgs {
        src: u64,
        dst: u64,
        len: u64,
        ok: u64,
    }

    #[repr(C)]
    struct HashBytesArgs {
        ptr: u64,
        len: u64,
        previous: u64,
        fast: u64,
        hash: u64,
        zero_hit: u64,
        ok: u64,
    }

    #[repr(C)]
    struct CopyAndHashPagesArgs {
        src_base: u64,
        dst_base: u64,
        reqs_ptr: u64,
        reqs_len: u64,
        fast: u64,
        ok: u64,
    }

    /// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`.
    const INVALID_DATA: i32 = 0x8007_000D_u32 as i32;

    fn loaded() -> Option<(NativeCall, u64)> {
        static STATE: OnceLock<Option<(NativeCall, u64)>> = OnceLock::new();
        *STATE.get_or_init(|| {
            if !hayt_core::under_mast() {
                return None;
            }
            if std::env::var("HAYT_MAST_NATIVE").as_deref() == Ok("0") {
                tracing::info!("mast native bridge disabled (HAYT_MAST_NATIVE=0)");
                return None;
            }
            let wide: Vec<u16> = "hayt_native_mast.dll".encode_utf16().chain(Some(0)).collect();
            // SAFETY: Static NUL-terminated UTF-16 DLL name; `GetProcAddress` checks
            // for `hayt_native_call` with the proven `iIp` MBI signature.
            unsafe {
                let module = LoadLibraryW(wide.as_ptr());
                if module.is_null() {
                    tracing::debug!("mast native bridge not loaded (hayt_native_mast.dll absent)");
                    return None;
                }
                let Some(sym) = GetProcAddress(module, c"hayt_native_call".as_ptr().cast()) else {
                    tracing::warn!("hayt_native_mast.dll loaded without hayt_native_call export");
                    return None;
                };
                let f: NativeCall = std::mem::transmute(sym);
                let mut ver = VersionArgs::default();
                if f(OP_VERSION, (&raw mut ver).cast()) != 0
                    || ver.ok == 0
                    || ver.abi != NATIVE_ABI_VERSION
                {
                    tracing::warn!(
                        abi = ver.abi,
                        ok = ver.ok,
                        "mast native bridge ABI mismatch; falling back to in-guest paths"
                    );
                    return None;
                }
                tracing::info!(
                    abi = ver.abi,
                    flags = format_args!("{:#x}", ver.flags),
                    "mast native bridge active (hayt_native_mast.dll)"
                );
                Some((f, ver.flags))
            }
        })
    }

    #[inline]
    fn with_cap(cap: u64) -> Option<NativeCall> {
        let (f, flags) = loaded()?;
        (flags & cap == cap).then_some(f)
    }

    #[inline]
    pub fn active() -> bool {
        loaded().is_some()
    }

    #[inline]
    pub fn has_cap(cap: u64) -> bool {
        loaded().is_some_and(|(_, flags)| flags & cap == cap)
    }

    pub fn zlib_inflate(source: &[u8], out: &mut [u8]) -> Option<Result<usize, i32>> {
        let f = with_cap(CAP_ZLIB)?;
        let mut args = ZlibArgs {
            src: source.as_ptr() as u64,
            src_len: source.len() as u64,
            dst: out.as_mut_ptr() as u64,
            dst_len: out.len() as u64,
            written: 0,
            ok: 0,
        };
        // SAFETY: `source` and `out` are live non-aliasing slices for the call.
        let status = unsafe { f(OP_ZLIB_INFLATE, (&raw mut args).cast()) };
        if status != 0 {
            return None;
        }
        if args.ok != 0 && (args.written as usize) <= out.len() {
            Some(Ok(args.written as usize))
        } else {
            Some(Err(INVALID_DATA))
        }
    }

    fn bcpack_ready() -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| {
            let Some(f) = with_cap(CAP_BCPACK) else {
                return false;
            };
            let mut args = BcpackInitArgs::default();
            // SAFETY: `(0, 0)` asks the native bridge to parse built-in / user BCPack tables.
            let status = unsafe { f(OP_BCPACK_INIT, (&raw mut args).cast()) };
            status == 0 && args.ok != 0
        })
    }

    pub fn bcpack_decode(
        mode: u8,
        source: &[u8],
        out: &mut [u8],
    ) -> Option<Result<(), &'static str>> {
        if !bcpack_ready() {
            return None;
        }
        let f = with_cap(CAP_BCPACK)?;
        let mut args = BcpackDecodeArgs {
            mode: u64::from(mode),
            src: source.as_ptr() as u64,
            src_len: source.len() as u64,
            dst: out.as_mut_ptr() as u64,
            dst_len: out.len() as u64,
            ok: 0,
        };
        // SAFETY: `source` and `out` are live non-aliasing slices for the call.
        let status = unsafe { f(OP_BCPACK_DECODE, (&raw mut args).cast()) };
        if status != 0 {
            return None;
        }
        if args.ok != 0 {
            Some(Ok(()))
        } else {
            Some(Err("native BCPack decode failed"))
        }
    }

    #[inline]
    pub fn safe_copy(src: *const u8, dst: *mut u8, len: usize) -> Option<bool> {
        let f = with_cap(CAP_SAFE_COPY)?;
        let mut args = SafeCopyArgs {
            src: src as u64,
            dst: dst as u64,
            len: len as u64,
            ok: 0,
        };
        // SAFETY: Caller passes pointers validated by `host::read` semantics
        // (native `mach_vm_read_overwrite` handles unreadable/unwritable pages).
        let status = unsafe { f(OP_SAFE_COPY, (&raw mut args).cast()) };
        (status == 0).then_some(args.ok != 0)
    }

    #[inline]
    pub fn hash_bytes(bytes: &[u8], previous: u64, fast: bool) -> Option<(u64, bool)> {
        let f = with_cap(CAP_HASH_BYTES)?;
        let mut args = HashBytesArgs {
            ptr: bytes.as_ptr() as u64,
            len: bytes.len() as u64,
            previous,
            fast: u64::from(fast),
            hash: 0,
            zero_hit: 0,
            ok: 0,
        };
        // SAFETY: `bytes` is live and readable for `bytes.len()`.
        let status = unsafe { f(OP_HASH_BYTES, (&raw mut args).cast()) };
        (status == 0 && args.ok != 0).then_some((args.hash, args.zero_hit != 0))
    }

    pub fn copy_and_hash_pages(
        src_base: usize,
        dst_base: *mut u8,
        reqs: &mut [PageVerifyReq],
        fast: bool,
    ) -> bool {
        let Some(f) = with_cap(CAP_COPY_AND_HASH_PAGES) else {
            return false;
        };
        let mut args = CopyAndHashPagesArgs {
            src_base: src_base as u64,
            dst_base: dst_base as u64,
            reqs_ptr: reqs.as_mut_ptr() as u64,
            reqs_len: reqs.len() as u64,
            fast: u64::from(fast),
            ok: 0,
        };
        // SAFETY: `dst_base` covers all requested `[off_lo, off_hi)` ranges and
        // `reqs` is a live mutable slice; `src_base` is read via `mach_vm_read_overwrite`.
        let status = unsafe { f(OP_COPY_AND_HASH_PAGES, (&raw mut args).cast()) };
        status == 0 && args.ok != 0
    }

    pub fn texture_walk(args: &mut TextureWalkArgs) -> Option<bool> {
        let f = with_cap(CAP_TEXTURE_WALK)?;
        args.ok = 0;
        // SAFETY: Caller guarantees `tiled` and `linear` ranges are live and non-aliasing.
        let status = unsafe { f(OP_TEXTURE_WALK, (args as *mut TextureWalkArgs).cast()) };
        (status == 0).then_some(args.ok != 0)
    }

    #[repr(C)]
    struct MemCopyArgs {
        dst: u64,
        src: u64,
        len: u64,
    }

    #[repr(C)]
    struct MemSetArgs {
        dst: u64,
        val: u64,
        len: u64,
    }

    /// Raw `hayt_native_call` pointer for lock-free/re-entrancy-safe CRT fast paths.
    static FAST_MEM_FN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_EXP2F: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_FMODF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// `HAYT_MAST_CRT` mode:
    /// - `0`: disabled
    /// - `1` (default under Mast): native MBI for runtime IAT (`>= 512 B`) + VEH-safe SSE2 for guest CRT + fast math
    /// - `2` (`sse2`): zero-ERMS SSE2 everywhere (no native MBI mem ops) + fast math
    /// - `3` (`all-native`): native MBI (`>= 512 B`) for both runtime IAT and guest CRT + fast math
    fn crt_mode() -> u8 {
        static MODE: OnceLock<u8> = OnceLock::new();
        *MODE.get_or_init(|| {
            if !hayt_core::under_mast() {
                return 0;
            }
            match std::env::var("HAYT_MAST_CRT").as_deref() {
                Ok("0") => 0,
                Ok("sse2") => 2,
                Ok("all-native") => 3,
                _ => 1,
            }
        })
    }

    static CRT_MODE_FAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

    #[inline]
    pub fn crt_accel_enabled() -> bool {
        crt_mode() != 0
    }

    /// Resolves and caches the native ARM64 memory-op dispatcher once. Safe to call
    /// multiple times; returns `true` when `CAP_MEM_OPS` is active for runtime IAT.
    pub fn init_fast_crt() -> bool {
        let mode = crt_mode();
        CRT_MODE_FAST.store(mode, std::sync::atomic::Ordering::Release);
        if mode == 0 || mode == 2 {
            return false;
        }
        if FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            return true;
        }
        if let Some(f) = with_cap(CAP_MEM_OPS) {
            FAST_MEM_FN.store(f as *const () as usize, std::sync::atomic::Ordering::Release);
            return true;
        }
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn copy_small_volatile(mut dst: *mut u8, mut src: *const u8, mut rem: usize) {
        // Volatile ops guarantee LLVM will not synthesize recursive `memcpy` or `rep movsb`.
        unsafe {
            while rem >= 8 {
                let v = src.cast::<u64>().read_unaligned();
                std::ptr::write_volatile(dst.cast::<u64>(), v);
                src = src.add(8);
                dst = dst.add(8);
                rem -= 8;
            }
            if rem >= 4 {
                let v = src.cast::<u32>().read_unaligned();
                std::ptr::write_volatile(dst.cast::<u32>(), v);
                src = src.add(4);
                dst = dst.add(4);
                rem -= 4;
            }
            if rem >= 2 {
                let v = src.cast::<u16>().read_unaligned();
                std::ptr::write_volatile(dst.cast::<u16>(), v);
                src = src.add(2);
                dst = dst.add(2);
                rem -= 2;
            }
            if rem != 0 {
                let v = src.read_volatile();
                dst.write_volatile(v);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn copy_forward_sse2(dst: *mut u8, src: *const u8, n: usize) {
        use core::arch::x86_64::{_mm_loadu_si128, _mm_storeu_si128};
        unsafe {
            if n < 16 {
                copy_small_volatile(dst, src, n);
                return;
            }
            let mut d = dst;
            let mut s = src;
            let mut rem = n;
            while rem >= 64 {
                let v0 = _mm_loadu_si128(s.cast());
                let v1 = _mm_loadu_si128(s.add(16).cast());
                let v2 = _mm_loadu_si128(s.add(32).cast());
                let v3 = _mm_loadu_si128(s.add(48).cast());
                _mm_storeu_si128(d.cast(), v0);
                _mm_storeu_si128(d.add(16).cast(), v1);
                _mm_storeu_si128(d.add(32).cast(), v2);
                _mm_storeu_si128(d.add(48).cast(), v3);
                s = s.add(64);
                d = d.add(64);
                rem -= 64;
            }
            while rem >= 16 {
                let v = _mm_loadu_si128(s.cast());
                _mm_storeu_si128(d.cast(), v);
                s = s.add(16);
                d = d.add(16);
                rem -= 16;
            }
            if rem != 0 {
                // Strictly forward tail: safe even when `0 < src - dst < 16`.
                copy_small_volatile(d, s, rem);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn copy_overlap_safe_sse2(dst: *mut u8, src: *const u8, n: usize) {
        use core::arch::x86_64::{_mm_loadu_si128, _mm_storeu_si128};
        let d_addr = dst as usize;
        let s_addr = src as usize;
        if d_addr.wrapping_sub(s_addr) >= n {
            unsafe { copy_forward_sse2(dst, src, n) };
        } else {
            let mut rem = n;
            unsafe {
                while rem >= 16 {
                    rem -= 16;
                    let v = _mm_loadu_si128(src.add(rem).cast());
                    _mm_storeu_si128(dst.add(rem).cast(), v);
                }
                while rem > 0 {
                    rem -= 1;
                    let b = src.add(rem).read_volatile();
                    dst.add(rem).write_volatile(b);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn set_small_volatile(mut dst: *mut u8, byte: u8, mut rem: usize) {
        let b = u64::from(byte);
        let w8 = b * 0x0101_0101_0101_0101u64;
        unsafe {
            while rem >= 8 {
                std::ptr::write_volatile(dst.cast::<u64>(), w8);
                dst = dst.add(8);
                rem -= 8;
            }
            if rem >= 4 {
                std::ptr::write_volatile(dst.cast::<u32>(), w8 as u32);
                dst = dst.add(4);
                rem -= 4;
            }
            if rem >= 2 {
                std::ptr::write_volatile(dst.cast::<u16>(), w8 as u16);
                dst = dst.add(2);
                rem -= 2;
            }
            if rem != 0 {
                dst.write_volatile(byte);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn set_sse2(dst: *mut u8, byte: u8, n: usize) {
        use core::arch::x86_64::{_mm_set1_epi8, _mm_storeu_si128};
        unsafe {
            if n < 16 {
                set_small_volatile(dst, byte, n);
                return;
            }
            let v = _mm_set1_epi8(byte as i8);
            let mut d = dst;
            let mut rem = n;
            while rem >= 64 {
                _mm_storeu_si128(d.cast(), v);
                _mm_storeu_si128(d.add(16).cast(), v);
                _mm_storeu_si128(d.add(32).cast(), v);
                _mm_storeu_si128(d.add(48).cast(), v);
                d = d.add(64);
                rem -= 64;
            }
            while rem >= 16 {
                _mm_storeu_si128(d.cast(), v);
                d = d.add(16);
                rem -= 16;
            }
            if rem != 0 {
                _mm_storeu_si128(dst.add(n - 16).cast(), v);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    unsafe extern "C" fn fast_memcpy_small(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        if n == 0 || dst == src as *mut u8 {
            return dst;
        }
        unsafe { copy_overlap_safe_sse2(dst, src, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    unsafe extern "C" fn fast_memset_small(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        unsafe { set_sse2(dst, c as u8, n) };
        dst
    }

    /// Pure-leaf zero-frame SSE2 `memcmp` for `hayt-rt.exe`'s own IAT and guest
    /// title imports, avoiding Mast's `ucrtbase!memcmp` trampoline.
    ///
    /// # Safety
    /// Same contract as C `memcmp`: `a` and `b` must be readable for `n` bytes.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memcmp(mut a: *const u8, mut b: *const u8, mut n: usize) -> i32 {
        use core::arch::x86_64::{
            _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8,
        };
        if n == 0 || a == b {
            return 0;
        }
        unsafe {
            while n >= 64 {
                let eq0 = _mm_cmpeq_epi8(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()));
                let eq1 = _mm_cmpeq_epi8(
                    _mm_loadu_si128(a.add(16).cast()),
                    _mm_loadu_si128(b.add(16).cast()),
                );
                let eq2 = _mm_cmpeq_epi8(
                    _mm_loadu_si128(a.add(32).cast()),
                    _mm_loadu_si128(b.add(32).cast()),
                );
                let eq3 = _mm_cmpeq_epi8(
                    _mm_loadu_si128(a.add(48).cast()),
                    _mm_loadu_si128(b.add(48).cast()),
                );
                let combined = _mm_and_si128(_mm_and_si128(eq0, eq1), _mm_and_si128(eq2, eq3));
                if _mm_movemask_epi8(combined) != 0xffff {
                    break;
                }
                a = a.add(64);
                b = b.add(64);
                n -= 64;
            }
            while n >= 16 {
                let va = _mm_loadu_si128(a.cast());
                let vb = _mm_loadu_si128(b.cast());
                let eq = _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) as u32;
                let diff = eq ^ 0xffff;
                if diff != 0 {
                    let i = diff.trailing_zeros() as usize;
                    return i32::from(a.add(i).read_volatile()) - i32::from(b.add(i).read_volatile());
                }
                a = a.add(16);
                b = b.add(16);
                n -= 16;
            }
            if n >= 8 {
                let wa = a.cast::<u64>().read_unaligned();
                let wb = b.cast::<u64>().read_unaligned();
                if wa != wb {
                    let i = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a.add(i).read_volatile()) - i32::from(b.add(i).read_volatile());
                }
                a = a.add(8);
                b = b.add(8);
                n -= 8;
            }
            if n >= 4 {
                let wa = a.cast::<u32>().read_unaligned();
                let wb = b.cast::<u32>().read_unaligned();
                if wa != wb {
                    let i = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a.add(i).read_volatile()) - i32::from(b.add(i).read_volatile());
                }
                a = a.add(4);
                b = b.add(4);
                n -= 4;
            }
            while n != 0 {
                let ba = a.read_volatile();
                let bb = b.read_volatile();
                if ba != bb {
                    return i32::from(ba) - i32::from(bb);
                }
                a = a.add(1);
                b = b.add(1);
                n -= 1;
            }
        }
        0
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memcpy_native(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        if dst == src as *mut u8 {
            return dst;
        }
        let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let f: NativeCall = unsafe { std::mem::transmute(raw) };
            let mut args = MemCopyArgs {
                dst: dst as u64,
                src: src as u64,
                len: n as u64,
            };
            unsafe { f(OP_MEMMOVE, (&raw mut args).cast()) };
            return dst;
        }
        unsafe { copy_overlap_safe_sse2(dst, src, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memcpy_guest_native(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        if dst == src as *mut u8 {
            return dst;
        }
        if CRT_MODE_FAST.load(std::sync::atomic::Ordering::Relaxed) == 3 {
            let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
            if raw != 0 {
                let f: NativeCall = unsafe { std::mem::transmute(raw) };
                let mut args = MemCopyArgs {
                    dst: dst as u64,
                    src: src as u64,
                    len: n as u64,
                };
                unsafe { f(OP_MEMMOVE, (&raw mut args).cast()) };
                return dst;
            }
        }
        unsafe { copy_overlap_safe_sse2(dst, src, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memset_native(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let f: NativeCall = unsafe { std::mem::transmute(raw) };
            let mut args = MemSetArgs {
                dst: dst as u64,
                val: (c as u8) as u64,
                len: n as u64,
            };
            unsafe { f(OP_MEMSET, (&raw mut args).cast()) };
            return dst;
        }
        unsafe { set_sse2(dst, c as u8, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memset_guest_native(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        if CRT_MODE_FAST.load(std::sync::atomic::Ordering::Relaxed) == 3 {
            let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
            if raw != 0 {
                let f: NativeCall = unsafe { std::mem::transmute(raw) };
                let mut args = MemSetArgs {
                    dst: dst as u64,
                    val: (c as u8) as u64,
                    len: n as u64,
                };
                unsafe { f(OP_MEMSET, (&raw mut args).cast()) };
                return dst;
            }
        }
        unsafe { set_sse2(dst, c as u8, n) };
        dst
    }

    /// Zero-ERMS overlap-safe `memcpy` for `hayt-rt.exe`'s own IAT: 3-instruction
    /// zero-frame shim dispatching `>= FAST_MEM_NATIVE_THRESHOLD` to native ARM64
    /// `OP_MEMMOVE` and smaller copies to the pure-leaf SSE2 helper.
    ///
    /// # Safety
    /// Same contract as Windows CRT `memcpy` (overlapping ranges allowed).
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memcpy_native,
            small = sym fast_memcpy_small,
        )
    }

    /// Zero-ERMS overlap-safe `memmove` for `hayt-rt.exe`'s own IAT.
    ///
    /// # Safety
    /// Same contract as C `memmove`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "jmp {target}",
            target = sym fast_memcpy,
        )
    }

    /// VEH-safe zero-ERMS overlap-safe `memcpy` for guest title imports.
    /// Uses pure guest SSE2 (so `PAGE_READONLY` write-watch faults deliver cleanly)
    /// unless `HAYT_MAST_CRT=all-native` is explicitly set.
    ///
    /// # Safety
    /// Same contract as Windows CRT `memcpy` (overlapping ranges allowed).
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memcpy_guest(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memcpy_guest_native,
            small = sym fast_memcpy_small,
        )
    }

    /// VEH-safe zero-ERMS `memmove` for guest title imports.
    ///
    /// # Safety
    /// Same contract as C `memmove`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memmove_guest(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "jmp {target}",
            target = sym fast_memcpy_guest,
        )
    }

    /// Zero-ERMS `memset` for `hayt-rt.exe`'s own IAT: 3-instruction zero-frame
    /// shim dispatching `>= FAST_MEM_NATIVE_THRESHOLD` to native ARM64 `OP_MEMSET`
    /// and smaller fills to the pure-leaf SSE2 helper.
    ///
    /// # Safety
    /// Same contract as C `memset`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memset(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memset_native,
            small = sym fast_memset_small,
        )
    }

    /// VEH-safe zero-ERMS `memset` for guest title imports.
    /// Uses pure guest SSE2 (so `PAGE_READONLY` write-watch faults deliver cleanly)
    /// unless `HAYT_MAST_CRT=all-native` is explicitly set.
    ///
    /// # Safety
    /// Same contract as C `memset`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memset_guest(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memset_guest_native,
            small = sym fast_memset_small,
        )
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_exp2f_hook(x: f32) -> f32 {
        if let Some(y) = fast_exp2f_core(x) {
            return y;
        }
        let raw = REAL_EXP2F.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.exp2()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_fmodf_hook(x: f32, y: f32) -> f32 {
        if let Some(r) = fast_fmodf_core(x, y) {
            return r;
        }
        let raw = REAL_FMODF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x, y) };
        }
        x % y
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_floorf_hook(x: f32) -> f32 {
        fast_floorf_core(x)
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_ceilf_hook(x: f32) -> f32 {
        fast_ceilf_core(x)
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "system" {
        fn VirtualProtect(
            lpaddress: *const c_void,
            dwsize: usize,
            flnewprotect: u32,
            lpfloldprotect: *mut u32,
        ) -> i32;
    }

    /// Walks the current executable's PE64 IAT and redirects CRT `memcpy`,
    /// `memmove`, `memset`, `memcmp`, `exp2f`, `fmodf`, `floorf`, and `ceilf`
    /// imports to zero-ERMS / native ARM64 / pure-SSE2 fast paths.
    #[cfg(target_arch = "x86_64")]
    pub fn install_crt_iat_hooks() -> usize {
        if !crt_accel_enabled() {
            return 0;
        }
        let native_mem = init_fast_crt();
        const PAGE_READWRITE: u32 = 0x04;
        const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
        let mut patched = 0usize;
        // SAFETY: Walks the mapped main PE64 module headers and updates writable
        // IAT slots temporarily marked `PAGE_READWRITE`.
        unsafe {
            let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null())
                as usize;
            if base == 0 {
                return 0;
            }
            let e_lfanew = ((base + 0x3c) as *const u32).read_unaligned() as usize;
            if ((base + e_lfanew) as *const u32).read_unaligned() != 0x0000_4550 {
                return 0;
            }
            let opt = base + e_lfanew + 24;
            if (opt as *const u16).read_unaligned() != 0x020b {
                return 0;
            }
            let dir_base = opt + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
            let imp_rva = (dir_base as *const u32).read_unaligned() as usize;
            let imp_size = ((dir_base + 4) as *const u32).read_unaligned() as usize;
            if imp_rva == 0 || imp_size < 20 {
                return 0;
            }
            let mut desc = base + imp_rva;
            while desc + 20 <= base + imp_rva + imp_size {
                let ilt_rva = (desc as *const u32).read_unaligned() as usize;
                let name_rva = ((desc + 12) as *const u32).read_unaligned() as usize;
                let iat_rva = ((desc + 16) as *const u32).read_unaligned() as usize;
                if name_rva == 0 {
                    break;
                }
                let dll = std::ffi::CStr::from_ptr((base + name_rva) as *const core::ffi::c_char)
                    .to_string_lossy()
                    .to_ascii_lowercase();
                if dll.starts_with("api-ms-win-crt-")
                    || dll.starts_with("ucrtbase")
                    || dll.starts_with("vcruntime140")
                {
                    let mut thunk = base + if ilt_rva != 0 { ilt_rva } else { iat_rva };
                    let mut slot = base + iat_rva;
                    loop {
                        let ent = (thunk as *const u64).read_unaligned();
                        if ent == 0 {
                            break;
                        }
                        if (ent & (1u64 << 63)) == 0 {
                            let name_ptr = (base + (ent as usize) + 2) as *const core::ffi::c_char;
                            let sym = std::ffi::CStr::from_ptr(name_ptr).to_bytes();
                            let replacement = match sym {
                                b"memcpy" => fast_memcpy as *const () as usize,
                                b"memmove" => fast_memmove as *const () as usize,
                                b"memset" => fast_memset as *const () as usize,
                                b"memcmp" => fast_memcmp as *const () as usize,
                                b"exp2f" => {
                                    let old_fn = (slot as *const usize).read_unaligned();
                                    let _ = REAL_EXP2F.compare_exchange(
                                        0,
                                        old_fn,
                                        std::sync::atomic::Ordering::Release,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                    hayt_exp2f_hook as *const () as usize
                                }
                                b"fmodf" => {
                                    let old_fn = (slot as *const usize).read_unaligned();
                                    let _ = REAL_FMODF.compare_exchange(
                                        0,
                                        old_fn,
                                        std::sync::atomic::Ordering::Release,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                    hayt_fmodf_hook as *const () as usize
                                }
                                b"floorf" => hayt_floorf_hook as *const () as usize,
                                b"ceilf" => hayt_ceilf_hook as *const () as usize,
                                _ => 0,
                            };
                            if replacement != 0 {
                                let mut old_prot = 0u32;
                                if VirtualProtect(
                                    slot as *const c_void,
                                    size_of::<usize>(),
                                    PAGE_READWRITE,
                                    &mut old_prot,
                                ) != 0
                                {
                                    (slot as *mut usize).write_volatile(replacement);
                                    let _ = VirtualProtect(
                                        slot as *const c_void,
                                        size_of::<usize>(),
                                        old_prot,
                                        &mut old_prot,
                                    );
                                    patched += 1;
                                }
                            }
                        }
                        thunk += 8;
                        slot += 8;
                    }
                }
                desc += 20;
            }
        }
        tracing::info!(
            patched,
            native_mem,
            mode = CRT_MODE_FAST.load(std::sync::atomic::Ordering::Relaxed),
            "mast CRT IAT hooks installed"
        );
        patched
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn crt_accel_enabled() -> bool {
        false
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn init_fast_crt() -> bool {
        false
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn install_crt_iat_hooks() -> usize {
        0
    }
}

#[cfg(windows)]
pub use imp::{
    active, bcpack_decode, copy_and_hash_pages, crt_accel_enabled, has_cap, hash_bytes,
    init_fast_crt, install_crt_iat_hooks, safe_copy, texture_walk, zlib_inflate,
};
#[cfg(all(windows, target_arch = "x86_64"))]
pub use imp::{
    fast_memcmp, fast_memcpy, fast_memcpy_guest, fast_memmove, fast_memmove_guest, fast_memset,
    fast_memset_guest,
};

#[cfg(not(windows))]
pub fn active() -> bool {
    false
}

#[cfg(not(windows))]
pub fn has_cap(_cap: u64) -> bool {
    false
}

#[cfg(not(windows))]
pub fn zlib_inflate(_source: &[u8], _out: &mut [u8]) -> Option<Result<usize, i32>> {
    None
}

#[cfg(not(windows))]
pub fn bcpack_decode(
    _mode: u8,
    _source: &[u8],
    _out: &mut [u8],
) -> Option<Result<(), &'static str>> {
    None
}

#[cfg(not(windows))]
pub fn safe_copy(_src: *const u8, _dst: *mut u8, _len: usize) -> Option<bool> {
    None
}

#[cfg(not(windows))]
pub fn hash_bytes(_bytes: &[u8], _previous: u64, _fast: bool) -> Option<(u64, bool)> {
    None
}

#[cfg(not(windows))]
pub fn copy_and_hash_pages(
    _src_base: usize,
    _dst_base: *mut u8,
    _reqs: &mut [PageVerifyReq],
    _fast: bool,
) -> bool {
    false
}

#[cfg(not(windows))]
pub fn texture_walk(_args: &mut TextureWalkArgs) -> Option<bool> {
    None
}

#[cfg(not(windows))]
pub fn crt_accel_enabled() -> bool {
    false
}

#[cfg(not(windows))]
pub fn init_fast_crt() -> bool {
    false
}

#[cfg(not(windows))]
pub fn install_crt_iat_hooks() -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_fmodf_core_matches_libm_bit_exact() {
        let vals: [f32; 16] = [
            -0.0, 0.0, 0.1, -0.1, 0.37, -1.25, 3.5, -7.25, 16.0, 100.5, -1000.75, 1e6, -1e6,
            1e-5, f32::MIN_POSITIVE, 6.283_185_5,
        ];
        for &x in &vals {
            for &y in &vals {
                if let Some(got) = fast_fmodf_core(x, y) {
                    let want = x % y;
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "fmodf({x}, {y}): got={got} ({:#x}) want={want} ({:#x})",
                        got.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
        assert_eq!(fast_fmodf_core(1.0, 0.0), None);
        assert_eq!(fast_fmodf_core(f32::INFINITY, 2.0), None);
        assert_eq!(fast_fmodf_core(f32::NAN, 2.0), None);
        assert_eq!(fast_fmodf_core(1e20, 1e-3), None);
        assert_eq!(fast_fmodf_core(-4.0, 2.0).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fast_fmodf_core(4.0, -2.0).unwrap().to_bits(), (0.0f32).to_bits());
    }

    /// Mirrors `fast_memcmp` (16-byte chunk, 8-byte, 4-byte, and 1-byte tails
    /// with unsigned byte subtraction) across lengths `0..=160` and mismatches
    /// at every offset including signed-boundary bytes (`0x7f`/`0x80`/`0x00`/`0xff`).
    #[test]
    fn fast_memcmp_algorithm_matches_slice_cmp() {
        fn ref_memcmp(a: &[u8], b: &[u8]) -> i32 {
            let mut i = 0usize;
            let mut rem = a.len();
            assert_eq!(rem, b.len());
            if rem == 0 {
                return 0;
            }
            while rem >= 64 {
                if a[i..i + 64] != b[i..i + 64] {
                    break;
                }
                i += 64;
                rem -= 64;
            }
            while rem >= 16 {
                let mut diff = 0u32;
                for k in 0..16 {
                    if a[i + k] != b[i + k] {
                        diff |= 1u32 << k;
                    }
                }
                if diff != 0 {
                    let j = diff.trailing_zeros() as usize;
                    return i32::from(a[i + j]) - i32::from(b[i + j]);
                }
                i += 16;
                rem -= 16;
            }
            if rem >= 8 {
                let wa = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
                let wb = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
                if wa != wb {
                    let j = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a[i + j]) - i32::from(b[i + j]);
                }
                i += 8;
                rem -= 8;
            }
            if rem >= 4 {
                let wa = u32::from_le_bytes(a[i..i + 4].try_into().unwrap());
                let wb = u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
                if wa != wb {
                    let j = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a[i + j]) - i32::from(b[i + j]);
                }
                i += 4;
                rem -= 4;
            }
            while rem != 0 {
                if a[i] != b[i] {
                    return i32::from(a[i]) - i32::from(b[i]);
                }
                i += 1;
                rem -= 1;
            }
            0
        }

        let pairs: [(u8, u8); 6] = [
            (0x00, 0x01),
            (0x7f, 0x80),
            (0x80, 0x7f),
            (0x00, 0xff),
            (0xff, 0x00),
            (0xfe, 0xff),
        ];
        for n in 0..=256usize {
            let a: Vec<u8> = (0..n).map(|k| k.wrapping_mul(29) as u8).collect();
            let b = a.clone();
            assert_eq!(ref_memcmp(&a, &b), 0, "equal n={n}");
            for off in 0..n {
                for &(va, vb) in &pairs {
                    let mut x = a.clone();
                    let mut y = a.clone();
                    x[off] = va;
                    y[off] = vb;
                    let got = ref_memcmp(&x, &y);
                    let want = x.cmp(&y);
                    assert_eq!(got.cmp(&0), want, "n={n} off={off} {va:#x} vs {vb:#x} got={got}");
                    assert_eq!(got, i32::from(va) - i32::from(vb), "exact diff n={n} off={off}");
                }
            }
        }
    }

    #[test]
    fn fast_exp2f_core_matches_libm_within_zero_to_one_ulp() {
        let mut max_ulp = 0u32;
        for i in 0..=50_600 {
            let x = -126.0f32 + (i as f32) * (253.0f32 / 50_600.0f32);
            if !(-126.0..=127.0).contains(&x) {
                continue;
            }
            let got = fast_exp2f_core(x).expect("in range");
            let want = x.exp2();
            let ulp = got.to_bits().abs_diff(want.to_bits());
            max_ulp = max_ulp.max(ulp);
            assert!(
                ulp <= 1,
                "exp2f({x}): got={got} want={want} ulp={ulp}"
            );
        }
        assert!(max_ulp <= 1, "max_ulp={max_ulp}");
        for &k in &[-126.0f32, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0, 127.0] {
            assert_eq!(fast_exp2f_core(k).unwrap().to_bits(), k.exp2().to_bits(), "k={k}");
        }
        assert_eq!(fast_exp2f_core(-126.1), None);
        assert_eq!(fast_exp2f_core(127.1), None);
        assert_eq!(fast_exp2f_core(f32::NAN), None);
        assert_eq!(fast_exp2f_core(f32::INFINITY), None);
    }

    #[test]
    fn fast_floorf_core_bit_exact() {
        let specials: [f32; 22] = [
            0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
            1e-40, -1e-40, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 8_388_607.5, -8_388_607.5,
            8_388_608.0, -8_388_608.0, 16_777_216.0, -16_777_216.0, f32::MAX, f32::MIN,
        ];
        for &x in &specials {
            assert_eq!(
                fast_floorf_core(x).to_bits(),
                x.floor().to_bits(),
                "floorf({x:?})"
            );
        }
        assert!(fast_floorf_core(f32::NAN).is_nan());
        for i in -50_000..=50_000i32 {
            let x = (i as f32) * 0.02;
            assert_eq!(
                fast_floorf_core(x).to_bits(),
                x.floor().to_bits(),
                "floorf({x})"
            );
        }
    }

    #[test]
    fn fast_ceilf_core_bit_exact() {
        let specials: [f32; 22] = [
            0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
            1e-40, -1e-40, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 8_388_607.5, -8_388_607.5,
            8_388_608.0, -8_388_608.0, 16_777_216.0, -16_777_216.0, f32::MAX, f32::MIN,
        ];
        for &x in &specials {
            assert_eq!(
                fast_ceilf_core(x).to_bits(),
                x.ceil().to_bits(),
                "ceilf({x:?})"
            );
        }
        assert!(fast_ceilf_core(f32::NAN).is_nan());
        for i in -50_000..=50_000i32 {
            let x = (i as f32) * 0.02;
            assert_eq!(
                fast_ceilf_core(x).to_bits(),
                x.ceil().to_bits(),
                "ceilf({x})"
            );
        }
    }

    /// Mirrors `copy_overlap_safe_sse2` (64-byte unrolled forward, 16-byte forward,
    /// small forward tail; 16-byte backward + byte backward tail) across every length
    /// `0..=160` and every overlap shift `-64..=64` against `Vec::copy_within`.
    #[test]
    fn overlap_safe_copy_algorithm_matches_copy_within_exhaustive() {
        fn ref_copy(buf: &mut [u8], dst: usize, src: usize, n: usize) {
            if n == 0 || dst == src {
                return;
            }
            if dst <= src || dst >= src + n {
                let mut d = dst;
                let mut s = src;
                let mut rem = n;
                while rem >= 64 {
                    let mut tmp = [0u8; 64];
                    tmp.copy_from_slice(&buf[s..s + 64]);
                    buf[d..d + 64].copy_from_slice(&tmp);
                    s += 64;
                    d += 64;
                    rem -= 64;
                }
                while rem >= 16 {
                    let mut tmp = [0u8; 16];
                    tmp.copy_from_slice(&buf[s..s + 16]);
                    buf[d..d + 16].copy_from_slice(&tmp);
                    s += 16;
                    d += 16;
                    rem -= 16;
                }
                if rem != 0 {
                    for i in 0..rem {
                        let b = buf[s + i];
                        buf[d + i] = b;
                    }
                }
            } else {
                let mut rem = n;
                while rem >= 16 {
                    rem -= 16;
                    let mut tmp = [0u8; 16];
                    tmp.copy_from_slice(&buf[src + rem..src + rem + 16]);
                    buf[dst + rem..dst + rem + 16].copy_from_slice(&tmp);
                }
                while rem > 0 {
                    rem -= 1;
                    let b = buf[src + rem];
                    buf[dst + rem] = b;
                }
            }
        }

        const BASE: usize = 64;
        for n in 0..=256usize {
            let init: Vec<u8> = (0..BASE + n + 64).map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8).collect();
            for shift in -64isize..=64isize {
                let src = BASE;
                let dst = (BASE as isize + shift) as usize;
                let mut got = init.clone();
                let mut want = init.clone();
                ref_copy(&mut got, dst, src, n);
                want.copy_within(src..src + n, dst);
                assert_eq!(got, want, "n={n} shift={shift}");
            }
        }
    }
}
