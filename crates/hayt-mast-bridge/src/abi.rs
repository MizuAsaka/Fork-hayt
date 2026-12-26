// Copyright (C) Hayt contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Clean-room minimal ABI-only Rust struct declarations matching Hayt's
// `bridge/metal/mast-abi.h` layout (Mast MBI ABI v1) without vendoring or
// including external AGPL-3.0 headers.

use std::ffi::{c_char, c_int, c_void};

pub const HAYT_MBI_ABI_VERSION: u32 = 1;
pub const HAYT_MBI_OK: i32 = 0;
pub const HAYT_MBI_FAILED: i32 = -1;

pub type HaytMbiStatus = i32;

#[repr(C)]
pub struct HaytMbiExport {
    pub name: *const c_char,
    pub function: *mut c_void,
    pub types: *const c_char,
    pub refs: *const *const c_void,
    pub ordinal: u32,
}

// SAFETY: Static export descriptors hold immutable pointers to static C strings
// and process-lifetime function pointers.
unsafe impl Sync for HaytMbiExport {}

#[repr(C)]
pub struct HaytMbiModule {
    pub name: *const c_char,
    pub exports: *const HaytMbiExport,
    pub export_count: usize,
    pub version: *const c_char,
}

// SAFETY: Static module descriptors hold immutable pointers to static metadata.
unsafe impl Sync for HaytMbiModule {}

#[repr(C)]
pub struct HaytMbiHost {
    pub abi_version: u32,
    pub size: u32,

    // Slots 0..6: guest memory helpers
    pub read: *const c_void,
    pub write: *const c_void,
    pub map: *const c_void,
    pub expose: *const c_void,
    pub conceal: *const c_void,
    pub allocate: *const c_void,
    pub release: *const c_void,

    // Slots 7..16: functions, objects, threads, last-error
    pub add_interfaces: *const c_void,
    pub expose_object: *const c_void,
    pub function_for_program: *const c_void,
    pub export_for_program: *const c_void,
    pub describe_program_function: *const c_void,
    pub call_program: *const c_void,
    pub thread_attach: *const c_void,
    pub thread_detach: *const c_void,
    pub get_last_error: *const c_void,
    pub set_last_error: *const c_void,

    // Slots 17..25: waitable handles
    pub object_open: *const c_void,
    pub event_create: *const c_void,
    pub semaphore_create: *const c_void,
    pub event_set: *const c_void,
    pub event_reset: *const c_void,
    pub semaphore_release: *const c_void,
    pub object_wait: *const c_void,
    pub object_close: *const c_void,
    pub handle_close: *const c_void,

    // Slots 26..33: windows and Metal layers
    pub window_info: *const c_void,
    pub window_layer: *const c_void,
    pub layer_configure: *const c_void,
    pub window_events: *const c_void,
    pub window_events_end: *const c_void,
    pub window_full_screen: *const c_void,
    pub window_resize: *const c_void,
    pub wait_for_refresh: *const c_void,

    // Slots 34..35: displays
    pub display_info: *const c_void,
    pub display_mode: *const c_void,

    // Slots 36..41: program & paths
    pub cache_folder: *const c_void,
    pub program_path: *const c_void,
    pub program_name: *const c_void,
    pub setting: *const c_void,
    pub mac_path: *const c_void,
    pub program_export: *const c_void,

    // Slots 42..43: logging
    pub log: Option<unsafe extern "C" fn(level: i32, message: *const c_char)>,
    pub log_wanted: Option<unsafe extern "C" fn(level: i32) -> c_int>,
}

#[repr(C)]
pub struct HaytMbiBridge {
    pub abi_version: u32,
    pub size: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub license: *const c_char,
    pub modules: *const HaytMbiModule,
    pub module_count: usize,
    pub interfaces: *const c_void,
    pub interface_count: usize,
    pub process_attach: Option<unsafe extern "C" fn(host: *const HaytMbiHost) -> HaytMbiStatus>,
    pub process_detach: Option<unsafe extern "C" fn()>,
    pub structures: *const c_void,
    pub structure_count: usize,
}

// SAFETY: Static bridge descriptors hold immutable pointers and function pointers.
unsafe impl Sync for HaytMbiBridge {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn mbi_host_layout_matches_mast_abi_h() {
        assert_eq!(size_of::<HaytMbiHost>(), 360);
        assert_eq!(offset_of!(HaytMbiHost, expose), 32);
        assert_eq!(offset_of!(HaytMbiHost, window_info), 216);
        assert_eq!(offset_of!(HaytMbiHost, window_layer), 224);
        assert_eq!(offset_of!(HaytMbiHost, cache_folder), 296);
        assert_eq!(offset_of!(HaytMbiHost, mac_path), 328);
        assert_eq!(offset_of!(HaytMbiHost, log), 344);
        assert_eq!(offset_of!(HaytMbiHost, log_wanted), 352);
    }
}
