//! `HAYT_EMPTY_READS=1` (opt-in): handle specific null-page reads in the script
//! interpreter (returning 0) and empty-query searches (branching to their
//! existing "nothing found" epilogue) without modifying executable code.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use iced_x86::{Decoder, DecoderOptions, Mnemonic};
use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, GetLastError, SetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD, ReadProcessMemory};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::crash::{CMP_FLAGS, gpr};

const SWITCH: &str = "HAYT_EMPTY_READS";
const NOTHING_IS_MAPPED_BELOW: usize = 0x1_0000;

const SCRIPT_READS: &[(&[u8], &[usize])] = &[
    (&[0x8b, 0x12], &[0x3de_5030]),
    (&[0x0f, 0xb6, 0x12], &[0x3de_45d8]),
    (&[0x0f, 0xb7, 0x12], &[0x3de_4ae7]),
    (&[0x0f, 0xbe, 0x12], &[0x3de_4412]),
    (&[0x0f, 0xbf, 0x12], &[0x3de_475c]),
    (&[0x48, 0x8b, 0x12], &[0x3de_5553]),
    (&[0x3b, 0x4a, 0x08], &[0x3de_52cb]),
    (&[0x3b, 0x50, 0x08], &[0x3de_27ee, 0x3de_29d2, 0x3de_2c30, 0x3de_2f54, 0x3de_39f1, 0x3de_9530]),
    (&[0x8b, 0x52, 0x08], &[0x3de_915c, 0x3de_916c]),
    (&[0x8b, 0x04, 0x10], &[0x3de_683b]),
    (&[0x8b, 0x0c, 0x11], &[0x3de_3655, 0x3de_4797]),
    (&[0x0f, 0xb6, 0x0c, 0x11], &[0x3de_2b48, 0x3de_39b5]),
    (&[0x0f, 0xb7, 0x0c, 0x11], &[0x3de_312e, 0x3de_6dc8]),
    (&[0x0f, 0xbe, 0x0c, 0x11], &[0x3de_2963, 0x3de_61cd]),
    (&[0x0f, 0xbf, 0x0c, 0x11], &[0x3de_2dd7, 0x3de_508d]),
    (&[0x48, 0x8b, 0x04, 0x10], &[0x3de_6899]),
    (&[0x48, 0x8b, 0x0c, 0x11], &[0x3de_460a, 0x3de_5401]),
    (&[0x8b, 0x44, 0x10, 0x08], &[0x3de_62ca]),
    (&[0x8b, 0x4c, 0x11, 0x08], &[0x3de_298c, 0x3de_6d94]),
    (&[0x8b, 0x4c, 0x11, 0x18], &[0x3de_53eb]),
    (&[0x0f, 0xb6, 0x4c, 0x11, 0x08], &[0x3de_527d, 0x3de_8e27]),
    (&[0x0f, 0xb6, 0x4c, 0x11, 0x18], &[0x3de_49a5]),
    (&[0x0f, 0xb7, 0x4c, 0x11, 0x08], &[0x3de_792b, 0x3de_9724]),
    (&[0x0f, 0xb7, 0x4c, 0x11, 0x18], &[0x3de_4f10]),
    (&[0x0f, 0xbe, 0x4c, 0x11, 0x08], &[0x3de_64b2, 0x3de_8a50]),
    (&[0x0f, 0xbe, 0x4c, 0x11, 0x18], &[0x3de_498e]),
    (&[0x0f, 0xbf, 0x4c, 0x11, 0x08], &[0x3de_45c6, 0x3de_922e]),
    (&[0x0f, 0xbf, 0x4c, 0x11, 0x18], &[0x3de_4ad5]),
    (&[0x48, 0x8b, 0x44, 0x10, 0x08], &[0x3de_531d]),
    (&[0x48, 0x8b, 0x4c, 0x11, 0x08], &[0x3de_2b7b, 0x3de_5770]),
    (&[0x48, 0x8b, 0x4c, 0x11, 0x18], &[0x3de_591f]),
];

struct Search {
    at: usize,
    code: &'static [u8],
    field: usize,
    end: usize,
    end_code: &'static [u8],
    callers: Option<(usize, &'static [usize])>,
}

const NOTHING_FOUND: [Search; 5] = [
    Search {
        at: 0x4aa_d563,
        code: &[0x49, 0x8b, 0x4e, 0x08],
        field: 8,
        end: 0x4aa_d5e9,
        end_code: &[0x31, 0xed, 0x89, 0xe8, 0x48, 0x83, 0xc4, 0x78],
        callers: None,
    },
    Search {
        at: 0x4be_bb60,
        code: &[0x48, 0x8b, 0x80, 0x50, 0x06, 0x00, 0x00],
        field: 0x650,
        end: 0x4be_bbb1,
        end_code: &[0x31, 0xff, 0x89, 0xf8, 0x48, 0x83, 0xc4, 0x28],
        callers: None,
    },
    Search {
        at: 0x33a_db05,
        code: &[0xc5, 0xf8, 0x59, 0x44, 0x38, 0x10],
        field: 0x30,
        end: 0x33a_dee9,
        end_code: &[0x31, 0xed, 0xc5, 0xf8, 0x28, 0xb4, 0x24, 0x90, 0x00, 0x00, 0x00],
        callers: Some((0x178, &[0x33a_e34d, 0x33a_e997])),
    },
    Search {
        at: 0x33a_e9a0,
        code: &[0xc5, 0xfa, 0x10, 0x44, 0x01, 0x08],
        field: 8,
        end: 0x33a_e9d9,
        end_code: &[0x48, 0x83, 0xc4, 0x70, 0x5b, 0x5f],
        callers: None,
    },
    Search {
        at: 0x33a_e356,
        code: &[0xc5, 0xfa, 0x10, 0x44, 0x01, 0x08],
        field: 8,
        end: 0x33a_e309,
        end_code: &[0x89, 0xc7, 0xeb, 0x7f],
        callers: None,
    },
];

#[derive(Clone, Copy)]
enum Gives {
    Zero(u8),
    ComparedWithZero(u8),
}

struct ScriptRead {
    at: usize,
    len: usize,
    gives: Gives,
}

struct Image {
    base: usize,
    script: Vec<ScriptRead>,
}

static IMAGE: OnceLock<Image> = OnceLock::new();
static ANSWERED: AtomicU64 = AtomicU64::new(0);

fn wanted(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "true" | "yes"))
}

/// Validates and activates null-read recovery for the image mapped at `base`.
///
/// # Safety
/// The image is mapped at `base` for `size` bytes and remains mapped for the process.
pub unsafe fn install(base: usize, size: usize) {
    if !wanted(std::env::var(SWITCH).ok().as_deref()) {
        return;
    }
    let found = Image::with(base, |rva, code| {
        rva.checked_add(code.len()).is_some_and(|end| end <= size)
            // SAFETY: bounded read inside mapped image.
            && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, code.len()) } == code
    });
    match found {
        Ok(image) => {
            let _ = IMAGE.set(image);
            println!("empty reads    on (script null reads return 0; empty searches return no hit)");
        }
        Err(rva) => println!("empty reads    left out: unexpected code at title+{rva:#x}"),
    }
}

pub(crate) fn answer(record: &EXCEPTION_RECORD, context: &mut CONTEXT) -> bool {
    let Some(image) = IMAGE.get() else { return false };
    let Some(rva) = image.answer(record, context) else { return false };
    let times = ANSWERED.fetch_add(1, Ordering::Relaxed) + 1;
    if times.is_power_of_two() {
        say(rva, times);
    }
    true
}

pub(crate) fn note() -> Option<String> {
    note_of(ANSWERED.load(Ordering::Relaxed))
}

fn note_of(times: u64) -> Option<String> {
    (times != 0).then(|| {
        format!("  before this, {times} null-page read(s) were answered ({SWITCH})")
    })
}

#[cold]
fn say(rva: usize, times: u64) {
    // SAFETY: reads and restores calling thread's last-error slot.
    let last_error = unsafe { GetLastError() };
    let what = if NOTHING_FOUND.iter().any(|s| s.at == rva) {
        "search with empty input branched to no-hit epilogue"
    } else {
        "script null-page read returned 0"
    };
    tracing::warn!(at = format_args!("title+{rva:#x}"), so_far = times, "empty reads: {what}");
    // SAFETY: restores saved last-error slot.
    unsafe { SetLastError(last_error) };
}

fn read_usize_if_readable(address: usize) -> Option<usize> {
    let (mut word, mut copied) = (0usize, 0);
    // SAFETY: kernel validates source address before copying into local word.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            (&raw mut word).cast(),
            size_of::<usize>(),
            &mut copied,
        )
    };
    (ok != 0 && copied == size_of::<usize>()).then_some(word)
}

impl Image {
    fn with(base: usize, holds: impl Fn(usize, &[u8]) -> bool) -> Result<Self, usize> {
        for search in &NOTHING_FOUND {
            for (rva, code) in [(search.at, search.code), (search.end, search.end_code)] {
                if !holds(rva, code) {
                    return Err(rva);
                }
            }
        }
        let mut script = Vec::new();
        for (code, places) in SCRIPT_READS {
            let i = Decoder::new(64, code, DecoderOptions::NONE).decode();
            let register = i.op0_register().full_register().number() as u8;
            let gives = match i.mnemonic() {
                Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsx => Gives::Zero(register),
                Mnemonic::Cmp => Gives::ComparedWithZero(register),
                _ => return Err(places[0]),
            };
            for &at in *places {
                if !holds(at, code) {
                    return Err(at);
                }
                script.push(ScriptRead { at, len: code.len(), gives });
            }
        }
        script.sort_unstable_by_key(|r| r.at);
        Ok(Self { base, script })
    }

    fn answer(&self, record: &EXCEPTION_RECORD, context: &mut CONTEXT) -> Option<usize> {
        let [kind, address] = [record.ExceptionInformation[0], record.ExceptionInformation[1]];
        let at_nothing = record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
            && record.NumberParameters >= 2
            && kind == 0
            && address < NOTHING_IS_MAPPED_BELOW
            && record.ExceptionAddress as u64 == context.Rip;
        if !at_nothing {
            return None;
        }
        let rva = (context.Rip as usize).checked_sub(self.base)?;
        if let Ok(i) = self.script.binary_search_by_key(&rva, |r| r.at) {
            let read = &self.script[i];
            match read.gives {
                Gives::Zero(n) => *gpr(context, n) = 0,
                Gives::ComparedWithZero(n) => {
                    let flags = flags_of_comparing_with_zero(*gpr(context, n) as u32);
                    context.EFlags = context.EFlags & !CMP_FLAGS | flags;
                }
            }
            context.Rip += read.len as u64;
            return Some(rva);
        }
        let search = NOTHING_FOUND.iter().find(|s| s.at == rva && s.field == address)?;
        if let Some((above, callers)) = search.callers {
            let returns_to = read_usize_if_readable((context.Rsp as usize).checked_add(above)?)?;
            if !callers.contains(&returns_to.checked_sub(self.base)?) {
                return None;
            }
        }
        context.Rax = 0;
        context.Rip = (self.base + search.end) as u64;
        Some(rva)
    }
}

fn flags_of_comparing_with_zero(a: u32) -> u32 {
    u32::from((a as u8).count_ones().is_multiple_of(2)) << 2 | u32::from(a == 0) << 6 | (a >> 31) << 7
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: usize = 0x1_4000_0000;

    fn image() -> Image {
        Image::with(BASE, |_, _| true).ok().expect("valid image table")
    }

    fn read_of(address: usize, at: usize) -> EXCEPTION_RECORD {
        // SAFETY: POD exception record.
        let mut record: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
        record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        record.ExceptionAddress = (BASE + at) as *mut _;
        record.NumberParameters = 2;
        record.ExceptionInformation[1] = address;
        record
    }

    fn context(at: usize, stack: &[usize]) -> CONTEXT {
        // SAFETY: POD context record.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        for n in 0..16 {
            *gpr(&mut context, n) = !0;
        }
        context.Rsp = stack.as_ptr() as u64;
        context.Rip = (BASE + at) as u64;
        context
    }

    #[test]
    fn script_null_reads_zero_destination_register() {
        type Register = fn(&CONTEXT) -> u64;
        let seen: [(usize, usize, usize, Register); 3] = [
            (0x3de_5030, 0x2c, 0x3de_5032, |c| c.Rdx),
            (0x3de_527d, 0x8, 0x3de_5282, |c| c.Rcx),
            (0x3de_915c, 0x8, 0x3de_915f, |c| c.Rdx),
        ];
        for (at, address, next, register) in seen {
            let mut c = context(at, &[]);
            assert_eq!(image().answer(&read_of(address, at), &mut c), Some(at), "{at:#x}");
            assert_eq!((c.Rip, register(&c)), ((BASE + next) as u64, 0), "{at:#x}");
            assert_eq!(c.Rbx, !0);
        }
    }

    #[test]
    fn rejects_writes_non_null_and_unlisted_sites() {
        type Change = fn(&mut EXCEPTION_RECORD, &mut CONTEXT);
        let changes: [(&str, bool, Change); 8] = [
            ("listed read", true, |_, _| {}),
            ("last null-page byte", true, |r, _| r.ExceptionInformation[1] = 0xffff),
            ("above null page", false, |r, _| r.ExceptionInformation[1] = 0x1_0000),
            ("write fault", false, |r, _| r.ExceptionInformation[0] = 1),
            ("other exception", false, |r, _| r.ExceptionCode += 1),
            ("missing params", false, |r, _| r.NumberParameters = 0),
            ("address mismatch", false, |r, _| r.ExceptionAddress = (BASE + 0x3de_5032) as *mut _),
            ("unlisted call read", false, |r, c| {
                r.ExceptionAddress = (BASE + 0x3de_5cea) as *mut _;
                c.Rip = (BASE + 0x3de_5cea) as u64;
            }),
        ];
        for (what, expected, change) in changes {
            let (mut record, mut c) = (read_of(0x2c, 0x3de_5030), context(0x3de_5030, &[]));
            change(&mut record, &mut c);
            let before = c.Rip;
            assert_eq!(image().answer(&record, &mut c).is_some(), expected, "{what}");
            assert_eq!(c.Rip == before, !expected, "{what}");
        }
    }

    #[test]
    fn empty_searches_branch_to_no_hit_epilogue() {
        let ends = [
            (0x4aa_d563, 0x8, 0x4aa_d5e9),
            (0x4be_bb60, 0x650, 0x4be_bbb1),
            (0x33a_db05, 0x30, 0x33a_dee9),
            (0x33a_e9a0, 0x8, 0x33a_e9d9),
            (0x33a_e356, 0x8, 0x33a_e309),
        ];
        let mut stack = [0x5555; 64];
        stack[0x178 / 8] = BASE + 0x33a_e34d;
        for (at, field, end) in ends {
            let mut c = context(at, &stack);
            assert_eq!(image().answer(&read_of(field, at), &mut c), Some(at), "{at:#x}");
            assert_eq!((c.Rip, c.Rax, c.Rbx), ((BASE + end) as u64, 0, !0), "{at:#x}");
            let mut c = context(at, &stack);
            assert_eq!(image().answer(&read_of(field + 8, at), &mut c), None, "{at:#x}");
        }
        for returns_to in [BASE + 0x1bd_59a9, 0x33a_e34d, 0] {
            stack[0x178 / 8] = returns_to;
            let mut c = context(0x33a_db05, &stack);
            assert_eq!(image().answer(&read_of(0x30, 0x33a_db05), &mut c), None, "{returns_to:#x}");
        }
    }

    #[test]
    fn any_mismatch_disables_all_sites() {
        let mut places: Vec<usize> = SCRIPT_READS.iter().flat_map(|(_, at)| at.iter().copied()).collect();
        places.extend(NOTHING_FOUND.iter().flat_map(|s| [s.at, s.end]));
        assert_eq!(places.len(), 49 + 10);
        for other in places {
            assert_eq!(Image::with(BASE, |rva, _| rva != other).err(), Some(other), "{other:#x}");
        }
    }

    #[test]
    fn crash_note_and_default_off() {
        assert_eq!(note_of(0), None);
        assert!(note_of(3).is_some_and(|n| n.contains(" 3 null-page read(s)")));
        for (value, on) in [(None, false), (Some("0"), false), (Some("1"), true)] {
            assert_eq!(wanted(value), on, "{value:?}");
        }
        // SAFETY: no-op when switch is unset.
        unsafe { install(0x10, usize::MAX) };
        assert!(IMAGE.get().is_none());
    }
}
