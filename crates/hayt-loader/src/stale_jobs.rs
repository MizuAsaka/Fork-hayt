//! `HAYT_STALE_JOBS=1` (opt-in): skip queued background jobs whose target
//! object's vtable pointer no longer lies inside the image's `.rdata` section.
//!
//! When an object is destroyed while a job referencing it is still queued, its
//! memory can be reused before the worker locks and dispatches through its
//! vtable. An x86-64 stub checks the vtable pointer before acquiring the lock
//! and jumps directly past the unlock call if invalid.

use std::sync::atomic::{AtomicU64, Ordering};

const SWITCH: &str = "HAYT_STALE_JOBS";
const SITE: usize = 0x27_EFA9;
const CODE: [u8; 32] = [
    0x4C, 0x89, 0xE9, 0xE8, 0x8F, 0x5B, 0xD8, 0xFF, 0x41, 0x83, 0x7F, 0x0C, 0x03, 0x74, 0x09, 0x49, 0x8B, 0x07, 0x4C, 0x89,
    0xF9, 0xFF, 0x50, 0x08, 0x4C, 0x89, 0xE9, 0xE8, 0xE7, 0xEA, 0xB1, 0x04,
];
const CALL_AT: usize = 3;
const LOCK: usize = 0x4B40;
const LOCK_ENTRY: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

fn guard(tables: std::ops::Range<usize>, lock: usize, behind: usize, said: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0x8B, 0x51, 0xF0]; // mov rdx, [rcx-0x10]
    let imm = |code: &mut Vec<u8>, value: usize| {
        code.extend([0x48, 0xB8]); // mov rax, value
        code.extend((value as u64).to_le_bytes());
    };
    imm(&mut code, tables.start.wrapping_neg());
    code.extend([0x48, 0x01, 0xD0]); // add rax, rdx
    code.extend([0x48, 0x3D]); // cmp rax, len
    code.extend((tables.len().min(i32::MAX as usize) as u32).to_le_bytes());
    code.extend([0x73, 0x0C]); // jae skip
    imm(&mut code, lock);
    code.extend([0xFF, 0xE0]); // jmp rax
    code.extend([0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    imm(&mut code, said);
    code.extend([0xFF, 0xD0]); // call rax
    code.extend([0x48, 0x83, 0xC4, 0x30]); // add rsp, 0x30
    imm(&mut code, behind);
    code.extend([0xFF, 0xE0]); // jmp rax
    code
}

extern "system" fn left_out(lock: usize, table: u64) {
    static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
    let n = LEFT_OUT.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            so_far = n,
            object = format_args!("{:#x}", lock.wrapping_sub(0x10)),
            table = format_args!("{table:#x}"),
            "stale jobs: skipped job targeting destroyed object"
        );
    }
}

fn wanted(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "true" | "yes"))
}

/// Locates the `.rdata` section `(rva, len)` among PE sections.
pub fn constant_data<'a>(sections: impl IntoIterator<Item = (&'a str, u32, u32)>) -> Option<(usize, usize)> {
    let (_, rva, len) = sections.into_iter().find(|&(name, _, len)| name == ".rdata" && len != 0)?;
    Some((rva as usize, len as usize))
}

/// Installs the stale-job guard when `HAYT_STALE_JOBS=1` and bytes match.
///
/// # Safety
/// The title image is mapped at `base` for the process lifetime and no title thread runs yet.
pub unsafe fn install(base: usize, tables: Option<(usize, usize)>) {
    if !wanted(std::env::var(SWITCH).ok().as_deref()) {
        return;
    }
    // SAFETY: guaranteed by caller.
    match unsafe { place(base, tables) } {
        Ok(()) => println!("stale jobs     guarded (skips jobs targeting destroyed objects)"),
        Err(why) => println!("stale jobs     left out: {why}"),
    }
}

/// # Safety
/// As [`install`].
unsafe fn place(base: usize, tables: Option<(usize, usize)>) -> Result<(), String> {
    let (start, len) = tables.ok_or("image has no .rdata section")?;
    for (rva, code) in [(SITE, &CODE[..]), (LOCK, &LOCK_ENTRY)] {
        // SAFETY: verified offsets inside the mapped image.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, code.len()) } != code {
            return Err(format!("unexpected code at title+{rva:#x}"));
        }
    }
    let tables = base + start..base + start + len;
    let stub = guard(tables, base + LOCK, base + SITE + CODE.len(), left_out as *const () as usize);
    let page = crate::tls::near_image(base + SITE, 0, stub.len()).map_err(|e| format!("no executable memory: {e:#}"))?;
    // SAFETY: fresh executable page near image and byte-verified call site.
    unsafe {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        std::ptr::copy_nonoverlapping(stub.as_ptr(), page as *mut u8, stub.len());
        let mut was = 0;
        if VirtualProtect(page as _, stub.len(), PAGE_EXECUTE_READ, &mut was) == 0 {
            return Err("failed to protect guard page RX".to_owned());
        }
        let call = CODE[CALL_AT..CALL_AT + 5].try_into().expect("five bytes");
        crate::detour::call_site(base + SITE + CALL_AT, call, page as usize).map_err(|e| e.to_string())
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
    fn call_and_skip_offsets_match_table() {
        assert_eq!(CODE[CALL_AT], 0xE8);
        let to = i32::from_le_bytes(CODE[CALL_AT + 1..CALL_AT + 5].try_into().unwrap());
        assert_eq!((SITE + CALL_AT + 5).wrapping_add_signed(to as isize), LOCK);
        let skip = CODE.windows(2).position(|w| w == [0x74, 0x09]).unwrap();
        assert_eq!(CODE[skip + 2 + 9..][..3], CODE[..3]);
        assert_eq!(CODE[skip + 2 + 9 + 3], 0xE8);
        assert_eq!(skip + 2 + 9 + 3 + 5, CODE.len());
    }

    #[test]
    fn locates_nonempty_rdata_section() {
        let sections = [(".text", 0x1000, 0x50), (".rdata", 0x6000, 0x800), (".data", 0x7000, 9)];
        assert_eq!(constant_data(sections), Some((0x6000, 0x800)));
        assert_eq!(constant_data([(".text", 0x1000, 0x50), (".rdata", 0x6000, 0)]), None);
    }

    #[test]
    fn executes_only_objects_with_rdata_vtable() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
        };
        const UNLOCK: usize = SITE + 32 + 0x4B1_EAE7;
        const DATA: usize = 0x50_0000;
        const METHOD: usize = 0x51_0000;
        const BEFORE: [u8; 15] =
            [0x41, 0x55, 0x41, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x49, 0x89, 0xCF, 0x4C, 0x8D, 0x69, 0x10];
        const AFTER: [u8; 12] = [0x48, 0x83, 0xC4, 0x28, 0x4C, 0x89, 0xF8, 0x41, 0x5F, 0x41, 0x5D, 0xC3];
        let lock = [
            &LOCK_ENTRY[..],
            &[0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0x41, 0x5F, 0xFF, 0x01, 0xC3],
        ]
        .concat();
        let (unlock, method) = ([0xFF, 0x41, 0x04, 0xC3], [0xFF, 0x41, 0x18, 0xC3]);
        // SAFETY: test-owned synthetic image mapping.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 0x4E0_0000, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(base, 0);
            let put = |at: usize, code: &[u8]| {
                let page = (base + at) & !0xFFFF;
                assert!(!VirtualAlloc(page as _, 0x1_0000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
                std::ptr::copy_nonoverlapping(code.as_ptr(), (base + at) as *mut u8, code.len());
            };
            put(LOCK, &lock);
            put(UNLOCK, &unlock);
            put(METHOD, &method);
            put(DATA, &[0; 0x100]);
            let table = base + DATA + 0x40;
            ((table + 8) as *mut usize).write(base + METHOD);
            put(SITE - BEFORE.len(), &[&BEFORE[..], &CODE, &AFTER].concat());

            let run = |table: usize, state: u64| {
                let mut object = [table as u64, state << 32, 0, 0u64];
                let worker: extern "system" fn(*mut u64) -> usize = std::mem::transmute(base + SITE - BEFORE.len());
                let at = object.as_mut_ptr();
                assert_eq!(worker(at), at as usize);
                (object[2] as u32, (object[2] >> 32) as u32, object[3] as u32)
            };
            assert_eq!((run(table, 0), run(table, 3)), ((1, 1, 1), (1, 1, 0)));

            assert!(place(base, None).is_err());
            assert!(place(base + 1, Some((DATA, 0x100))).is_err());
            place(base, Some((DATA, 0x100))).unwrap();
            assert_eq!((run(table, 0), run(table, 3)), ((1, 1, 1), (1, 1, 0)));
            for gone in [0, 0xFFFF_FFFF_0000_0000, base + DATA - 8, base + DATA + 0x100, base + METHOD] {
                assert_eq!(run(gone, 0), (0, 0, 0), "{gone:#x}");
            }
        }
    }
}
