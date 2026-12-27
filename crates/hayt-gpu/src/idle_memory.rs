//! `HAYT_IDLE_TEXTURE_MEMORY=<seconds>`: reclaim idle unpacked DirectStorage
//! reads, texture staging buffers, and unused Metal textures after the given
//! number of seconds (clamped to `5..=3600`, off unless set).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Environment variable naming the idle reclamation threshold in seconds.
pub const SWITCH: &str = "HAYT_IDLE_TEXTURE_MEMORY";

const MIN_S: u32 = 5;
const MAX_S: u32 = 3600;
const SAMPLES: u32 = 32;

/// Parsed idle threshold in seconds (`None` when disabled).
pub fn after() -> Option<u32> {
    static S: OnceLock<Option<u32>> = OnceLock::new();
    *S.get_or_init(|| {
        let s = rule(std::env::var(SWITCH).ok().as_deref());
        if let Some(s) = s {
            tracing::info!(seconds = s, "{SWITCH}: reclaiming idle texture memory");
        }
        s
    })
}

fn rule(value: Option<&str>) -> Option<u32> {
    let raw = value?.trim().parse::<u32>().ok()?;
    (raw > 0).then(|| raw.clamp(MIN_S, MAX_S))
}

/// Monotonic seconds elapsed since the first call.
pub fn now() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs().min(u64::from(u32::MAX)) as u32
}

#[derive(Default)]
struct Clock(VecDeque<(u32, u64)>);

impl Clock {
    fn at(&mut self, now: u32, frame: u64, after: u32) -> Option<u64> {
        let apart = after.div_ceil(SAMPLES).max(1);
        if self.0.back().is_none_or(|&(t, _)| now >= t.saturating_add(apart)) {
            self.0.push_back((now, frame));
        }
        while self.0.get(1).is_some_and(|&(t, _)| now.saturating_sub(t) >= after) {
            self.0.pop_front();
        }
        self.0
            .front()
            .filter(|&&(t, _)| now.saturating_sub(t) >= after)
            .map(|&(_, f)| f)
    }
}

/// Callback registered by `hayt-hle::modules::dscache` to sweep idle cache entries.
pub type Sweep = fn(u32) -> u64;
static SWEEP: OnceLock<Sweep> = OnceLock::new();

pub fn register(sweep: Sweep) {
    let _ = SWEEP.set(sweep);
}

static GONE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) const CACHE_BYTES: usize = 0;
pub(crate) const CHUNKS: usize = 1;
pub(crate) const CHUNK_BYTES: usize = 2;
pub(crate) const TEXTURES: usize = 3;
pub(crate) const TEXTURE_BYTES: usize = 4;

pub(crate) fn add(what: usize, n: u64) {
    if n != 0 {
        GONE[what].fetch_add(n, Relaxed);
    }
}

/// Advances the idle clock at `frame`, invokes the registered cache sweep, and returns
/// the oldest frame cutoff at or before which resources are considered idle.
pub(crate) fn tick(frame: u64) -> Option<u64> {
    let after = after()?;
    static CLOCK: Mutex<Clock> = Mutex::new(Clock(VecDeque::new()));
    let now = now();
    let cutoff = CLOCK.lock().unwrap_or_else(|e| e.into_inner()).at(now, frame, after);
    if let Some(sweep) = SWEEP.get() {
        add(CACHE_BYTES, sweep(after));
    }
    say(now);
    cutoff
}

fn say(now: u32) {
    static SAID: Mutex<(u32, [u64; 5])> = Mutex::new((0, [0; 5]));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if now.saturating_sub(said.0) < 60 {
        return;
    }
    let gone: [u64; 5] = std::array::from_fn(|i| GONE[i].load(Relaxed));
    if gone == said.1 {
        return;
    }
    *said = (now, gone);
    drop(said);
    let mb = |b: u64| b as f64 / 1_048_576.0;
    tracing::info!(
        "idle texture memory ({SWITCH}): {:.1} MiB cache, {} staging chunks ({:.1} MiB), {} textures ({:.1} MiB)",
        mb(gone[CACHE_BYTES]),
        gone[CHUNKS],
        mb(gone[CHUNK_BYTES]),
        gone[TEXTURES],
        mb(gone[TEXTURE_BYTES]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_seconds_clamped_or_off() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("-5"), Some("60s")] {
            assert_eq!(rule(off), None, "{off:?}");
        }
        assert_eq!(rule(Some("60")), Some(60));
        assert_eq!(rule(Some(" 90 ")), Some(90));
        assert_eq!(rule(Some("1")), Some(5));
        assert_eq!(rule(Some("999999")), Some(3600));
    }

    #[test]
    fn clock_never_marks_newer_frames_idle() {
        for after in [5u32, 60, 3600] {
            let mut clock = Clock::default();
            let mut seen = Vec::new();
            for step in 0..(after * 8) {
                let now = step / 2;
                let frame = 100 + u64::from(step) * 15;
                seen.push((now, frame));
                let idle = clock.at(now, frame, after);
                assert!(clock.0.len() <= SAMPLES as usize + 3);
                assert_eq!(idle.is_some(), now >= after);
                if let Some(idle) = idle {
                    let &(at, _) = seen.iter().find(|s| s.1 >= idle).unwrap();
                    assert!(now - at >= after);
                }
            }
            let (now, frame) = *seen.last().unwrap();
            assert!(clock.at(now + 10 * after, frame + 1, after).unwrap() <= frame);
        }
    }
}
