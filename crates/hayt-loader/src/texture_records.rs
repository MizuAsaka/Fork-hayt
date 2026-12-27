//! `HAYT_TEXTURE_RECORDS=1` (opt-in): enlarge the texture-streaming record pool
//! from 40,000 to 60,000 entries to prevent exhaustion during long sessions or
//! area transitions.
//!
//! Indices are 16 bits and the companion lookup table allocates `count + 4096`
//! entries, so `MOST = 60_000` stays safely below the sentinel range (`0xFFFE`).

use crate::callhook::Regs;

const SWITCH: &str = "HAYT_TEXTURE_RECORDS";
const MADE: usize = 0x5DC_1061;
const MAKER: usize = 0x5B5_5A90;
const MOST: u32 = 60_000;

fn room(asked: u32) -> u32 {
    if asked == 0 { 0 } else { asked.max(MOST) }
}

unsafe extern "C" fn making(regs: *mut Regs) {
    // SAFETY: saved registers provided by callhook thunk.
    let regs = unsafe { &mut *regs };
    let asked = regs.rdx as u32;
    let given = room(asked);
    if given != asked {
        regs.rdx = u64::from(given);
        let more = u64::from(given - asked) * u64::from(regs.r8 as u32);
        tracing::info!(asked, given, more_kb = more >> 10, "texture records: enlarged streaming pool");
    }
}

fn wanted(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "true" | "yes"))
}

/// Hooks the pool creation call when `HAYT_TEXTURE_RECORDS=1` and bytes match.
///
/// # Safety
/// The title image is mapped at `base` and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !wanted(std::env::var(SWITCH).ok().as_deref()) {
        return;
    }
    // SAFETY: call site bytes verified by `redirect_call`.
    match unsafe { crate::callhook::redirect_call(base + MADE, base + MAKER, making) } {
        Ok(()) => println!("texture room   on (streaming record pool sized to {MOST})"),
        Err(why) => println!("texture room   left out: {why:#}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_enabled() {
        for (value, on) in [(None, false), (Some("0"), false), (Some("1"), true)] {
            assert_eq!(wanted(value), on, "{value:?}");
        }
    }

    #[test]
    fn count_and_lookup_table_fit_in_u16_indices() {
        const { assert!(MOST > 40_000 && MOST + 4_096 <= 0xFFFE) };
        const { assert!(40_000 * 2 > 0xFFFE) };
    }

    #[test]
    fn raises_smaller_nonzero_counts_only() {
        for asked in [1, 40_000, 59_999] {
            assert_eq!(room(asked), 60_000);
        }
        for kept in [0, 60_000, 60_001, u32::MAX] {
            assert_eq!(room(kept), kept);
        }
    }

    #[test]
    fn updates_only_rdx_count_register() {
        let mut regs = Regs { r11: 1, r10: 2, r9: 3, r8: 16, rdx: 0xAB_0000_9C40, rcx: 5, rax: 6, flags: 7, ret: 8 };
        // SAFETY: local test register struct.
        unsafe { making(&mut regs) };
        assert_eq!(regs.rdx, 60_000);
        assert_eq!((regs.r11, regs.r10, regs.r9, regs.r8), (1, 2, 3, 16));
        assert_eq!((regs.rcx, regs.rax, regs.flags, regs.ret), (5, 6, 7, 8));
        regs.rdx = 0xAB_0000_EA61;
        // SAFETY: local test register struct.
        unsafe { making(&mut regs) };
        assert_eq!(regs.rdx, 0xAB_0000_EA61);
    }

    #[test]
    fn redirects_matching_call_and_leaves_other_code_alone() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
        };
        const CALLER: [u8; 14] = [0x48, 0x83, 0xEC, 0x28, 0xE8, 0x2A, 0x4A, 0xD9, 0xFF, 0x48, 0x83, 0xC4, 0x28, 0xC3];
        const MADE_UP: [u8; 5] = [0x48, 0x8D, 0x04, 0x11, 0xC3];
        // SAFETY: test-owned synthetic image mapping.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 0x600_0000, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(base, 0);
            for (at, code) in [(MADE - 4, &CALLER[..]), (MAKER, &MADE_UP[..])] {
                let page = (base + at) & !0xFFFF;
                assert!(!VirtualAlloc(page as _, 0x1_0000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
                std::ptr::copy_nonoverlapping(code.as_ptr(), (base + at) as *mut u8, code.len());
            }
            let call: extern "system" fn(u64, u64, u64) -> u64 = std::mem::transmute(base + MADE - 4);
            assert_eq!(call(1 << 32, 40_000, 16), (1 << 32) + 40_000);
            assert!(crate::callhook::redirect_call(base + MADE + 5, base + MAKER, making).is_err());
            assert_eq!(call(1 << 32, 40_000, 16), (1 << 32) + 40_000);
            crate::callhook::redirect_call(base + MADE, base + MAKER, making).unwrap();
            assert_eq!(call(1 << 32, 40_000, 16), (1 << 32) + 60_000);
            assert_eq!(call(1 << 32, 0, 16), 1 << 32);
        }
    }
}
