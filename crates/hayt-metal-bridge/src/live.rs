//! mac: what the settings menu (`hayt_hle::settings`) changes on the
//! native Metal backend while the title runs: MetalFX frame interpolation,
//! the present filter and the frame-rate counter, each read once from the
//! environment by the bridge until now. Asked for from any thread; the
//! presenting thread gives what is asked to the bridge ahead of its next
//! present (tools/macos/build-metal-bridge.sh, entry 18, op 2), so the bridge
//! changes them between two presents and on the thread that presents.


use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static FRAME_RESET_HOOK: OnceLock<fn()> = OnceLock::new();
static RESET_REFUSED_HOOK: OnceLock<fn() -> Option<String>> = OnceLock::new();

/// Registers backend callbacks used when the settings menu checks or starts a frame reset.
pub fn register_hooks(frame_reset: fn(), reset_refused: fn() -> Option<String>) {
    let _ = FRAME_RESET_HOOK.set(frame_reset);
    let _ = RESET_REFUSED_HOOK.set(reset_refused);
}

/// One of the bridge's options, by its number there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Live {
    /// MetalFX frame interpolation: 0 off, 1 on.
    FrameGeneration = 0,
    /// The frame-rate counter: 0 off, 1 on.
    FrameCounter = 1,
    /// The present filter: 0 nearest, 1 linear, 2 MetalFX spatial.
    PresentFilter = 2,
    /// Frame interpolation's mended motion vectors and real camera: 0 off, 1 on.
    FrameGenerationClean = 3,
}

const OPTIONS: usize = 4;
/// Nothing asked, or nothing answered yet.
const NONE: u32 = u32::MAX;

/// What is asked and not yet given to the bridge.
static ASKED: [AtomicU32; OPTIONS] = [const { AtomicU32::new(NONE) }; OPTIONS];
/// The one thing a present reads while nothing is asked.
static PENDING: AtomicBool = AtomicBool::new(false);
/// What the bridge last answered: the value in the low byte, and 0x100
/// when this Mac has the option.
static ANSWERED: [AtomicU32; OPTIONS] = [const { AtomicU32::new(NONE) }; OPTIONS];

impl Live {
    /// The value that means "as the environment says" to the bridge.
    const fn environment(self) -> u32 {
        match self {
            Live::FrameGeneration | Live::FrameCounter | Live::FrameGenerationClean => 2,
            Live::PresentFilter => 3,
        }
    }
}

/// Asks for `option` to be `value` from the next present on; `None`: as
/// the option's environment variable says (the launcher's choice).
pub fn ask(option: Live, value: Option<u32>) {
    ASKED[option as usize].store(value.unwrap_or(option.environment()), Ordering::Release);
    PENDING.store(true, Ordering::Release);
}

/// What the bridge last said `option` is, and whether this Mac has it;
/// `None` before the first present after something was asked of it.
pub fn state(option: Live) -> Option<(u32, bool)> {
    match ANSWERED[option as usize].load(Ordering::Acquire) {
        NONE => None,
        v => Some((v & 0xFF, v & 0x100 != 0)),
    }
}

/// The title's frame reset begins (no caller at present: a hook of the title's frame reset would call it): the
/// render targets it gives up from here on may be released once nothing
/// uses them (`HAYT_METAL_TARGET_EVICT`, `crate::metal::texture`).
pub fn frame_reset_begins() {
    if let Some(f) = FRAME_RESET_HOOK.get() {
        f();
    }
}

/// Asked by the settings menu before a change that makes the title reset
/// its frame (a row marked "now, resets", the upscaler's mode): `Some` with
/// a line for the panel when the change is refused, the device having too
/// little memory left for the title's old and new render targets together
/// (`HAYT_METAL_GOVERNOR=1`). `None`: go on.
pub fn reset_refused() -> Option<String> {
    RESET_REFUSED_HOOK.get().and_then(|f| f())
}

/// Whether anything asked waits for the bridge.
pub fn pending() -> bool {
    PENDING.load(Ordering::Acquire)
}

/// What waits for the bridge: each option's number and the value asked.
pub fn take() -> Vec<(u64, u64)> {
    PENDING.store(false, Ordering::Release);
    (0..OPTIONS)
        .filter_map(|i| match ASKED[i].swap(NONE, Ordering::AcqRel) {
            NONE => None,
            v => Some((i as u64, u64::from(v))),
        })
        .collect()
}

/// The bridge's answer for option `slot`.
pub fn answered(slot: u64, value: u64, ok: bool) {
    if let Some(a) = ANSWERED.get(slot as usize) {
        a.store((value as u32 & 0xFF) | if ok { 0x100 } else { 0 }, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_asked_is_taken_once_and_default_is_the_environments_value() {
        // One test owns the statics.
        assert!(!pending());
        ask(Live::FrameGeneration, Some(1));
        ask(Live::PresentFilter, None);
        ask(Live::FrameGeneration, Some(0));
        assert!(pending());
        assert_eq!(take(), vec![(0, 0), (2, 3)]);
        assert!(!pending());
        assert!(take().is_empty());
        assert_eq!(state(Live::FrameGeneration), None);
        answered(0, 1, true);
        answered(2, 1, false);
        answered(9, 1, true);
        assert_eq!(state(Live::FrameGeneration), Some((1, true)));
        assert_eq!(state(Live::PresentFilter), Some((1, false)));
        assert_eq!(state(Live::FrameCounter), None);
    }
}
