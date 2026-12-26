//! Guest-side wrapper for the native ARM64 Mast MBI bridge (`hayt_native_mast.dll`).
//!
//! When running under Mast (`hayt_core::under_mast()`) and `HAYT_MAST_NATIVE != "0"`,
//! lazily loads `hayt_native_mast.dll` and dispatches hot pure-Rust workloads
//! (DirectStorage zlib inflation and BCPack decoding) directly to native ARM64.
//! Returns `None` outside Mast or if the bridge is disabled/unavailable so callers
//! fall back transparently to their in-guest implementations.

#![cfg_attr(not(windows), allow(dead_code))]

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    const NATIVE_ABI_VERSION: u64 = 1;
    const OP_VERSION: u32 = 0;
    const OP_ZLIB_INFLATE: u32 = 1;
    const OP_BCPACK_INIT: u32 = 2;
    const OP_BCPACK_DECODE: u32 = 3;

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

    /// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`.
    const INVALID_DATA: i32 = 0x8007_000D_u32 as i32;

    fn call_fn() -> Option<NativeCall> {
        static FN: OnceLock<Option<NativeCall>> = OnceLock::new();
        *FN.get_or_init(|| {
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
                Some(f)
            }
        })
    }

    pub(crate) fn zlib_inflate(source: &[u8], out: &mut [u8]) -> Option<Result<usize, i32>> {
        let f = call_fn()?;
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

    pub(crate) fn bcpack_ready() -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| {
            let Some(f) = call_fn() else {
                return false;
            };
            let mut args = BcpackInitArgs::default();
            // SAFETY: `(0, 0)` asks the native bridge to parse built-in / user BCPack tables.
            let status = unsafe { f(OP_BCPACK_INIT, (&raw mut args).cast()) };
            status == 0 && args.ok != 0
        })
    }

    pub(crate) fn bcpack_decode(mode: u8, source: &[u8], out: &mut [u8]) -> Option<Result<(), &'static str>> {
        if !bcpack_ready() {
            return None;
        }
        let f = call_fn()?;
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
}

#[cfg(windows)]
pub(crate) use imp::{bcpack_decode, zlib_inflate};

#[cfg(not(windows))]
pub(crate) fn zlib_inflate(_source: &[u8], _out: &mut [u8]) -> Option<Result<usize, i32>> {
    None
}

#[cfg(not(windows))]
pub(crate) fn bcpack_decode(_mode: u8, _source: &[u8], _out: &mut [u8]) -> Option<Result<(), &'static str>> {
    None
}
