//! `HAYT_FIRST_LEVEL=1` (opt-in): guard the mip-streaming job builder against
//! indexing entry `-1` when computing the range of entry `0` for contiguous
//! texture classes. Shared switch reader also gates pool-debt tracking in
//! `apps/hayt/src/mips.rs`.

use iced_x86::{Decoder, DecoderOptions, FlowControl};

const SWITCH: &str = "HAYT_FIRST_LEVEL";
const ENTRY: usize = 0xF_CFB0;
const SITE: usize = 0xF_D188;
const CODE: [u8; 17] = [
    0x80, 0x7C, 0x24, 0x2E, 0x00,
    0x74, 0x0A,
    0x45, 0x8D, 0x46, 0xFF,
    0x66, 0x47, 0x2B, 0x4C, 0x47, 0x18,
];
const GUARDED: [u8; 23] = [
    0x80, 0x7C, 0x24, 0x36, 0x00,
    0x74, 0x0F,
    0x45, 0x85, 0xF6,
    0x74, 0x0A,
    0x45, 0x8D, 0x46, 0xFF,
    0x66, 0x47, 0x2B, 0x4C, 0x47, 0x18,
    0xC3,
];
const PAST: usize = 0x400;

fn whole(code: &[u8], site: usize, len: usize) -> bool {
    let (mut starts, mut ends) = (false, false);
    for i in Decoder::with_ip(64, code, 0, DecoderOptions::NONE).iter() {
        starts |= i.ip() == site as u64;
        ends |= i.ip() == (site + len) as u64;
        let jumps = matches!(
            i.flow_control(),
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        );
        if jumps && (site as u64 + 1..(site + len) as u64).contains(&i.near_branch_target()) {
            return false;
        }
    }
    starts && ends
}

/// Whether `HAYT_FIRST_LEVEL` enables the first-level and mip-pool guards.
pub fn wanted() -> bool {
    asked(std::env::var(SWITCH).ok().as_deref())
}

fn asked(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "true" | "yes"))
}

/// Installs the first-level range guard when `HAYT_FIRST_LEVEL=1`.
///
/// # Safety
/// The title image is mapped at `base` and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !wanted() {
        return;
    }
    let from_entry = SITE - ENTRY;
    // SAFETY: mapped image extends well past `PAST` from entry.
    let code = unsafe {
        std::slice::from_raw_parts((base + ENTRY) as *const u8, from_entry + CODE.len() + PAST)
    };
    let placed = if whole(code, from_entry, CODE.len()) {
        // SAFETY: verified instruction boundaries with no interior branch targets.
        unsafe { crate::detour::call_stub(base + SITE, &CODE, &GUARDED) }.map_err(|e| e.to_string())
    } else {
        Err(format!("unexpected code around title+{SITE:#x}"))
    };
    match placed {
        Ok(()) => println!("first level    on (first-level index guard and mip pool accounting)"),
        Err(why) => println!("first level    pool accounting only: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{CODE, SITE, asked, whole};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };

    #[test]
    fn off_unless_enabled() {
        for (value, on) in [(None, false), (Some("0"), false), (Some("1"), true)] {
            assert_eq!(asked(value), on, "{value:?}");
        }
        const { assert!(SITE > super::ENTRY) };
    }

    const BEFORE: [u8; 25] = [
        0x41, 0x56, 0x41, 0x57,
        0x48, 0x83, 0xEC, 0x38,
        0x49, 0x89, 0xCE,
        0x49, 0x89, 0xD7,
        0x44, 0x88, 0x4C, 0x24, 0x2E,
        0x4D, 0x89, 0xC1,
        0x0F, 0x1F, 0x00,
    ];
    const AFTER: [u8; 13] = [
        0x41, 0x0F, 0xB7, 0xC1,
        0x48, 0x83, 0xC4, 0x38,
        0x41, 0x5F, 0x41, 0x5E, 0xC3,
    ];

    type Range = unsafe extern "system" fn(u64, *const u16, u64, u64) -> u32;

    fn function() -> usize {
        // SAFETY: test-owned RWX page.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            );
            assert!(!page.is_null());
            let all: Vec<u8> = [&BEFORE[..], &CODE, &AFTER].concat();
            std::ptr::copy_nonoverlapping(all.as_ptr(), page.cast(), all.len());
            page as usize
        }
    }

    #[test]
    fn entry_zero_skips_prior_entry_read() {
        let mut class = [0u16; 16];
        class[12..15].copy_from_slice(&[5, 9, 14]);
        let at = function();
        // SAFETY: synthetic function reading test-owned slice.
        let range = |(entry, end, laid): (u64, u64, u64)| unsafe {
            std::mem::transmute::<usize, Range>(at)(entry, class.as_ptr(), end, laid)
        };
        let known = [(1, 9, 1), (2, 14, 1), (1, 9, 0), (0, 5, 0)];
        assert_eq!(known.map(range), [4, 5, 9, 5]);
        // SAFETY: test-owned single-threaded function.
        unsafe { crate::detour::call_stub(at + BEFORE.len(), &CODE, &super::GUARDED) }.unwrap();
        assert_eq!(known.map(range), [4, 5, 9, 5]);
        assert_eq!(range((0, 5, 1)), 5);
    }

    #[test]
    fn rejects_interior_branch_targets() {
        let site = BEFORE.len();
        let all: Vec<u8> = [&BEFORE[..], &CODE, &AFTER].concat();
        assert!(whole(&all, site, CODE.len()));
        let straight = [0x48, 0x89, 0xC8, 0x48, 0x89, 0xD1, 0xC3];
        assert!(whole(&straight, 0, 6));
        assert!(!whole(&straight, 1, 5));
        assert!(!whole(&straight, 0, 5));
        for (to, fine) in [(site + 7, false), (site, true)] {
            let mut jumps = all.clone();
            let from = jumps.len();
            jumps.extend([0xEB, (to as isize - (from as isize + 2)) as u8]);
            assert_eq!(whole(&jumps, site, CODE.len()), fine, "{to}");
        }
    }
}
