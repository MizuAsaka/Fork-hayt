//! Shared HLE module registration and COM status primitives used by
//! `hayt-hle`, `hayt-audio`, and `hayt-input`.

use std::sync::{Mutex, MutexGuard};

/// Win32 / COM status code (`HRESULT`).
pub type HRESULT = i32;

pub const S_OK: HRESULT = 0;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;

/// One function implemented by an HLE crate, under the name the title imports
/// (`#n` for an ordinal).
#[derive(Debug, Clone, Copy)]
pub struct HleExport {
    pub name: &'static str,
    pub address: usize,
}

/// A group of HLE implementations and the DLL names they answer for.
#[derive(Debug)]
pub struct HleModule {
    /// Human-readable name, e.g. `"kernel"`.
    pub name: &'static str,
    /// Lower-case DLL names served. A trailing `*` matches a prefix, which
    /// covers versioned API sets (`api-ms-win-core-libraryloader-l1-2-0.dll`).
    pub dlls: &'static [&'static str],
    pub exports: Vec<HleExport>,
}

impl HleModule {
    /// Whether this module serves imports from `dll` (case-insensitive).
    pub fn serves(&self, dll: &str) -> bool {
        matches_dll(self.dlls, dll)
    }
}

/// Whether `dll` (any case) matches one of the lower-case `patterns`; a
/// trailing `*` matches a prefix.
pub fn matches_dll<P: AsRef<str>>(patterns: &[P], dll: &str) -> bool {
    let dll = dll.to_ascii_lowercase();
    patterns
        .iter()
        .any(|pattern| match pattern.as_ref().strip_suffix('*') {
            Some(prefix) => dll.starts_with(prefix),
            None => dll == pattern.as_ref(),
        })
}

/// Locks `mutex`, recovering the inner value if a thread panicked while holding it.
pub fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Declares an [`HleExport`] whose Rust identifier matches the imported name.
#[macro_export]
macro_rules! hle_export {
    ($f:ident) => {
        $crate::hle::HleExport {
            name: stringify!($f),
            address: $f as *const () as usize,
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_set_prefix_matching() {
        let m = HleModule {
            name: "t",
            dlls: &["api-ms-win-core-libraryloader-*"],
            exports: vec![],
        };
        assert!(m.serves("API-MS-WIN-CORE-LIBRARYLOADER-L1-2-0.dll"));
        assert!(!m.serves("api-ms-win-core-file-l1-1-0.dll"));
    }
}
