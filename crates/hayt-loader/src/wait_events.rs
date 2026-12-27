//! `HAYT_WAIT_EVENTS=1` (opt-in): expand the title's wait-event (40) and
//! shared table-lock (16) bitmask pools and fix the 32-bit mask rotation bug.
//!
//! The original pool allocator clears the claimed slot using a 32-bit rotated
//! mask sign-extended to 64 bits, so claiming slot 31 wipes bits 32..39 for the
//! remainder of the session. It also fails to check for an empty mask, causing
//! `tzcnt(0) = 64` to return out-of-bounds memory past the pool.
//!
//! All four functions are byte-verified before replacement. When the fixed
//! pool is exhausted, fresh event/lock entries are allocated on demand and
//! retained for reuse.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, Once, OnceLock};

use windows_sys::Win32::System::Threading::CreateEventW;

const SWITCH: &str = "HAYT_WAIT_EVENTS";

#[derive(Clone, Copy)]
struct BitPools {
    events: BitPool,
    locks: BitPool,
}

#[derive(Clone, Copy)]
struct BitPool {
    take: (usize, &'static [u8]),
    give: (usize, &'static [u8]),
    mask: usize,
    first: usize,
    stride: usize,
    count: usize,
}

const POOLS: BitPools = BitPools {
    events: BitPool {
        take: (
            0x55D_43A0,
            &[
                0x48, 0x8B, 0x05, 0x59, 0x1B, 0xA1, 0x04, 0xF3, 0x48, 0x0F, 0xBC, 0xC8, 0xBA, 0xFE, 0xFF, 0xFF, 0xFF, 0xD3,
                0xC2, 0x48, 0x63, 0xD2, 0x48, 0x21, 0xC2, 0xF0, 0x48, 0x0F, 0xB1, 0x15, 0x3E, 0x1B, 0xA1, 0x04, 0x75, 0xE3,
                0x48, 0x8D, 0x05, 0xF5, 0x17, 0xA1, 0x04, 0x48, 0x8D, 0x04, 0xC8, 0xC3,
            ],
        ),
        give: (
            0x503_0CD0,
            &[
                0x48, 0x8D, 0x05, 0xE9, 0x4E, 0xFB, 0x04, 0x29, 0xC1, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC1, 0xE9, 0x03, 0xC4,
                0xE2, 0xF1, 0xF7, 0xC0, 0xF0, 0x48, 0x09, 0x05, 0x12, 0x52, 0xFB, 0x04, 0xC3,
            ],
        ),
        mask: 0x9FE_5F00,
        first: 0x9FE_5BC0,
        stride: 8,
        count: 40,
    },
    locks: BitPool {
        take: (
            0xAD_5DB0,
            &[
                0x48, 0x8B, 0x05, 0x51, 0x01, 0x51, 0x09, 0xF3, 0x48, 0x0F, 0xBC, 0xC8, 0xBA, 0xFE, 0xFF, 0xFF, 0xFF, 0xD3,
                0xC2, 0x48, 0x63, 0xD2, 0x48, 0x21, 0xC2, 0xF0, 0x48, 0x0F, 0xB1, 0x15, 0x36, 0x01, 0x51, 0x09, 0x75, 0xE3,
                0xC1, 0xE1, 0x05, 0x48, 0x8D, 0x05, 0xE2, 0xFD, 0x50, 0x09, 0x48, 0x8D, 0x84, 0x01, 0x40, 0x01, 0x00, 0x00,
                0xC3,
            ],
        ),
        give: (
            0x44_8320,
            &[
                0x48, 0x8D, 0x05, 0x99, 0xD8, 0xB9, 0x09, 0x29, 0xC1, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x81, 0xC1, 0xC0, 0xFE,
                0xFF, 0xFF, 0xC1, 0xE9, 0x05, 0xC4, 0xE2, 0xF1, 0xF7, 0xC0, 0xF0, 0x48, 0x09, 0x05, 0xC4, 0xDB, 0xB9, 0x09,
                0xC3,
            ],
        ),
        mask: 0x9FE_5F08,
        first: 0x9FE_5D00,
        stride: 32,
        count: 16,
    },
};

#[repr(C, align(32))]
struct Own([AtomicU64; 4]);

#[derive(Clone, Copy)]
enum Fresh {
    Event,
    Lock,
}

struct Pool {
    what: &'static str,
    mask: usize,
    first: usize,
    stride: usize,
    count: usize,
    fresh: Fresh,
    lock: OnceLock<[u64; 4]>,
    own: Mutex<(Vec<usize>, Vec<usize>)>,
}

impl Pool {
    /// # Safety
    /// `mask` points to an aligned `u64` that stays mapped for the process;
    /// `first` points to `count` entries spaced `stride` bytes apart.
    unsafe fn new(what: &'static str, base: usize, p: &BitPool, fresh: Fresh) -> Self {
        Self {
            what,
            mask: base + p.mask,
            first: base + p.first,
            stride: p.stride,
            count: p.count,
            fresh,
            lock: OnceLock::new(),
            own: Mutex::default(),
        }
    }

    fn mask(&self) -> &AtomicU64 {
        // SAFETY: guaranteed by `new`.
        unsafe { &*(self.mask as *const AtomicU64) }
    }

    fn own(&self) -> MutexGuard<'_, (Vec<usize>, Vec<usize>)> {
        self.own.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self) -> usize {
        let places = u64::MAX >> (64 - self.count);
        let taken = self.mask().fetch_update(Ordering::Acquire, Ordering::Relaxed, |free| {
            let free_here = free & places;
            (free_here != 0).then(|| free ^ (free_here & free_here.wrapping_neg()))
        });
        let at = match taken {
            Ok(free) => self.first + (free & places).trailing_zeros() as usize * self.stride,
            Err(_) => return self.take_own(),
        };
        if matches!(self.fresh, Fresh::Lock) {
            // SAFETY: slot exclusively claimed by this caller.
            self.lock.get_or_init(|| unsafe { (at as *const [u64; 4]).read() });
        }
        at
    }

    fn take_own(&self) -> usize {
        loop {
            if let Some(at) = self.own().1.pop() {
                return at;
            }
            if let Some(words) = self.words() {
                let at = std::ptr::from_ref(Box::leak(Box::new(Own(words.map(AtomicU64::new))))) as usize;
                let mut own = self.own();
                own.0.push(at);
                let made = own.0.len();
                drop(own);
                if made.is_power_of_two() {
                    tracing::info!(
                        "{}: all {} built-in slots taken, allocated {made} overflow slots ({SWITCH})",
                        self.what,
                        self.count
                    );
                }
                return at;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            if self.mask().load(Ordering::Acquire) & (u64::MAX >> (64 - self.count)) != 0 {
                return self.take();
            }
        }
    }

    fn words(&self) -> Option<[u64; 4]> {
        match self.fresh {
            Fresh::Event => {
                // SAFETY: unnamed auto-reset event with default security.
                let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
                (!event.is_null()).then_some([event as u64, 0, 0, 0])
            }
            Fresh::Lock => self.lock.get().copied(),
        }
    }

    fn give(&self, at: usize) {
        let offset = at.wrapping_sub(self.first);
        if offset < self.count * self.stride {
            self.mask().fetch_or(1 << (offset / self.stride), Ordering::Release);
            return;
        }
        let mut own = self.own();
        if own.0.contains(&at) && !own.1.contains(&at) {
            own.1.push(at);
            return;
        }
        drop(own);
        static SAID: Once = Once::new();
        SAID.call_once(|| tracing::warn!("{}: ignoring unknown returned slot {at:#x}", self.what));
    }
}

static EVENTS: OnceLock<Pool> = OnceLock::new();
static LOCKS: OnceLock<Pool> = OnceLock::new();

const PLACED: &str = "pools initialized before hooks are installed";

extern "system" fn take_event() -> usize {
    EVENTS.get().expect(PLACED).take()
}
extern "system" fn give_event(at: usize) {
    EVENTS.get().expect(PLACED).give(at)
}
extern "system" fn take_lock() -> usize {
    LOCKS.get().expect(PLACED).take()
}
extern "system" fn give_lock(at: usize) {
    LOCKS.get().expect(PLACED).give(at)
}

fn wanted(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "true" | "yes"))
}

/// Replaces the four pool functions when `HAYT_WAIT_EVENTS=1` and all bytes match.
///
/// # Safety
/// The title image is mapped at `base` for the process lifetime and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !wanted(std::env::var(SWITCH).ok().as_deref()) {
        return;
    }
    // SAFETY: guaranteed by caller.
    match unsafe { place(base, &POOLS) } {
        Ok(()) => println!("wait events    on (40 events and 16 table locks, overflow allocated on demand)"),
        Err(why) => println!("wait events    left out: {why}"),
    }
}

/// # Safety
/// As [`install`], with `pools` matching the mapped image.
unsafe fn place(base: usize, pools: &BitPools) -> Result<(), String> {
    let functions = [
        (pools.events.give, give_event as *const () as usize),
        (pools.events.take, take_event as *const () as usize),
        (pools.locks.give, give_lock as *const () as usize),
        (pools.locks.take, take_lock as *const () as usize),
    ];
    for ((rva, code), _) in functions {
        // SAFETY: image bytes inside the verified offsets.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, code.len()) } != code {
            return Err(format!("unexpected code at title+{rva:#x}"));
        }
    }
    // SAFETY: pools live inside the mapped image.
    let (events, locks) = unsafe {
        (
            Pool::new("wait events", base, &pools.events, Fresh::Event),
            Pool::new("table locks", base, &pools.locks, Fresh::Lock),
        )
    };
    if EVENTS.set(events).is_err() || LOCKS.set(locks).is_err() {
        return Err("already installed".to_owned());
    }
    for ((rva, code), hook) in functions {
        // SAFETY: verified whole functions matching hook signatures.
        unsafe { crate::detour::replace(base + rva, &code[..7], hook) }
            .map_err(|e| format!("title+{rva:#x} replace failed: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{SetEvent, WaitForSingleObject};

    fn pool(count: usize, stride: usize, fresh: Fresh) -> (Pool, usize) {
        let own = |i: usize| Own(std::array::from_fn(|w| AtomicU64::new((i * 4 + w) as u64)));
        let memory: &'static [Own] = Vec::leak((0..64).map(own).collect());
        let base = memory.as_ptr() as usize;
        memory[0].0[0].store(u64::MAX >> (64 - count), Ordering::Relaxed);
        let p = BitPool { take: (0, &[]), give: (0, &[]), mask: 0, first: 64, stride, count };
        // SAFETY: test-owned leaked slice.
        (unsafe { Pool::new("test", base, &p, fresh) }, base + 64)
    }

    fn original_mask(free: u64) -> u64 {
        let place = free.trailing_zeros();
        free & (-2i32).rotate_left(place % 32) as i64 as u64
    }

    #[test]
    fn slot_31_does_not_clear_upper_slots() {
        assert_eq!(original_mask(0xFF_8000_0000), 0);
        let (pool, first) = pool(40, 8, Fresh::Event);
        for place in 0..40 {
            assert_eq!(pool.take(), first + place * 8);
        }
        assert_eq!(pool.mask().load(Ordering::Relaxed), 0);
        pool.give(first + 35 * 8);
        pool.give(first + 31 * 8);
        assert_eq!(pool.mask().load(Ordering::Relaxed), 1 << 35 | 1 << 31);
        assert_eq!((pool.take(), pool.take()), (first + 31 * 8, first + 35 * 8));
    }

    #[test]
    fn overflow_events_work_and_do_not_alias_builtin_slots() {
        let (pool, first) = pool(40, 8, Fresh::Event);
        let title: HashSet<usize> = (0..40).map(|_| pool.take()).collect();
        let more = [pool.take(), pool.take()];
        assert!(more[0] != more[1] && more.iter().all(|at| !title.contains(at)));
        for at in more {
            // SAFETY: overflow event handle lives in first word.
            unsafe {
                let event = (at as *const usize).read() as _;
                assert_eq!(WaitForSingleObject(event, 0), WAIT_TIMEOUT);
                assert_ne!(SetEvent(event), 0);
                assert_eq!(WaitForSingleObject(event, 0), WAIT_OBJECT_0);
                assert_eq!(WaitForSingleObject(event, 0), WAIT_TIMEOUT);
            }
        }
        pool.give(more[0]);
        pool.give(more[0]);
        assert_eq!(pool.mask().load(Ordering::Relaxed), 0);
        assert_eq!(pool.take(), more[0]);
        assert_ne!(pool.take(), more[0]);
        pool.give(first + 64 * 8);
        assert_eq!(pool.mask().load(Ordering::Relaxed), 0);
        assert_ne!(pool.take(), first + 64 * 8);
    }

    #[test]
    fn overflow_lock_clones_initial_lock_state() {
        let (pool, first) = pool(16, 32, Fresh::Lock);
        // SAFETY: test-owned pool memory.
        let words = |at: usize| unsafe { (at as *const [u64; 4]).read() };
        let fresh = words(first);
        pool.mask().store(u64::MAX, Ordering::Relaxed);
        assert_eq!(pool.take(), first);
        // SAFETY: slot exclusively owned.
        unsafe { (first as *mut u64).write(77) };
        for place in 1..16 {
            assert_eq!(pool.take(), first + place * 32);
        }
        let ours = pool.take();
        assert_eq!(ours % 32, 0);
        assert_eq!(words(ours), fresh);
        assert_eq!(pool.mask().load(Ordering::Relaxed), u64::MAX << 16);
    }

    #[test]
    fn concurrent_take_and_give_never_duplicate_slots() {
        let (pool, _) = pool(3, 8, Fresh::Event);
        let held = Mutex::new(HashSet::new());
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..2000 {
                        let at = pool.take();
                        assert!(held.lock().unwrap().insert(at), "{at:#x} duplicated");
                        assert!(held.lock().unwrap().remove(&at));
                        pool.give(at);
                    }
                });
            }
        });
        assert_eq!(pool.mask().load(Ordering::Relaxed), 0b111);
        assert!(pool.own.lock().unwrap().0.len() <= 8);
    }

    #[test]
    fn pool_offsets_match_machine_code_operands() {
        let t = POOLS;
        let names = |(rva, code): (usize, &[u8]), operand: usize, end: usize| {
            let d = i32::from_le_bytes(code[operand..operand + 4].try_into().unwrap());
            (rva + end).wrapping_add_signed(d as isize)
        };
        assert_eq!(names(t.events.take, 3, 7), t.events.mask);
        assert_eq!(names(t.events.take, 39, 43), t.events.first);
        assert_eq!(names(t.locks.take, 3, 7), t.locks.mask);
        assert_eq!(names(t.locks.take, 42, 46) + 0x140, t.locks.first);
        assert_eq!(names(t.events.give, 3, 7), t.events.first);
        assert_eq!(names(t.events.give, 26, 30), t.events.mask);
        assert_eq!(names(t.locks.give, 3, 7) + 0x140, t.locks.first);
        assert_eq!(names(t.locks.give, 32, 36), t.locks.mask);
        assert_eq!(t.events.first + t.events.count * t.events.stride, t.locks.first);
        assert_eq!(t.locks.first + t.locks.count * t.locks.stride, t.events.mask);
    }

    #[test]
    fn off_unless_enabled() {
        for (value, on) in [(None, false), (Some(""), false), (Some("0"), false), (Some("1"), true), (Some(" on "), true)] {
            assert_eq!(wanted(value), on, "{value:?}");
        }
    }

    #[test]
    fn replaces_functions_in_synthetic_image_and_rejects_mismatch() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
        };
        let (events, locks) = (POOLS.events, POOLS.locks);
        let end = (locks.mask + 0x4_0000) & !0xFFFF;
        // SAFETY: synthetic RWX mapping owned by this test.
        let base = unsafe {
            let base = VirtualAlloc(std::ptr::null(), end, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(base, 0);
            for at in [events.take.0, events.give.0, locks.take.0, locks.give.0, events.first] {
                let page = (base + at) & !0xFFFF;
                assert!(!VirtualAlloc(page as _, 0x2_0000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            }
            for (rva, code) in [events.take, events.give, locks.take, locks.give] {
                std::ptr::copy_nonoverlapping(code.as_ptr(), (base + rva) as *mut u8, code.len());
            }
            base
        };
        // SAFETY: test-owned synthetic code and pool words.
        unsafe {
            let take = |p: BitPool| std::mem::transmute::<usize, extern "system" fn() -> usize>(base + p.take.0)();
            let give = |p: BitPool, at| std::mem::transmute::<usize, extern "system" fn(usize)>(base + p.give.0)(at);
            let word = |p: BitPool| &*((base + p.mask) as *const AtomicU64);
            let all = |p: BitPool| word(p).store(u64::MAX >> (64 - p.count), Ordering::Relaxed);
            all(events);
            for i in 0..32 {
                assert_eq!(take(events), base + events.first + i * 8);
            }
            assert_eq!(word(events).load(Ordering::Relaxed), 0);
            assert_eq!(take(events), base + events.first + 64 * 8);

            assert!(place(base + 0x1000, &POOLS).is_err());
            assert_eq!(*((base + events.take.0) as *const u8), 0x48);
            place(base, &POOLS).unwrap();
            for p in [events, locks] {
                all(p);
                let held: HashSet<usize> = (0..p.count + 5).map(|_| take(p)).collect();
                assert_eq!(held.len(), p.count + 5);
                let ours = held.iter().filter(|at| !(base..base + end).contains(at)).count();
                assert_eq!(ours, 5);
                held.iter().for_each(|&at| give(p, at));
                assert_eq!(word(p).load(Ordering::Relaxed), u64::MAX >> (64 - p.count));
            }
        }
    }
}
