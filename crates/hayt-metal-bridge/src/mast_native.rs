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

pub const CAP_ZLIB: u64 = 1 << 0;
pub const CAP_BCPACK: u64 = 1 << 1;
pub const CAP_BCPACK_READY: u64 = 1 << 2;
pub const CAP_SAFE_COPY: u64 = 1 << 3;
pub const CAP_HASH_BYTES: u64 = 1 << 4;
pub const CAP_COPY_AND_HASH_PAGES: u64 = 1 << 5;
pub const CAP_TEXTURE_WALK: u64 = 1 << 6;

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
}

#[cfg(windows)]
pub use imp::{
    active, bcpack_decode, copy_and_hash_pages, has_cap, hash_bytes, safe_copy, texture_walk,
    zlib_inflate,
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
