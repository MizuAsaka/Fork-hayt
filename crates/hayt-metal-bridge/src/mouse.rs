//! Mac mouse and trackpad input polled from the Metal bridge window monitor.

use std::sync::atomic::{AtomicU8, Ordering};

/// The Mac's mouse and trackpad as the Metal bridge sees them: input's mouse
/// look polls it. `None` without a Metal backend made, or until its window's
/// monitor is in.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalMouse {
    /// Relative motion in points since the last poll (right and down positive).
    pub dx: f64,
    pub dy: f64,
    pub scroll_y: f64,
    /// Held or pressed since the last poll: bit 0 left, 1 right, 2 middle.
    pub buttons: u32,
    pub captured: bool,
    /// The click held: its Force Touch pressure 0..1 and stage, once it had a pressure event.
    pub pressure: Option<(f64, u32)>,
    /// The click held came from a pressure device (a Force Touch trackpad, not a plain mouse).
    pub pressure_device: bool,
}

pub fn metal_poll_mouse() -> Option<MetalMouse> {
    // Said once each: why the mouse has no answer yet, and when it first has one.
    static SAID: AtomicU8 = AtomicU8::new(0);
    let say = |bit: u8, what: &str| {
        if SAID.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            tracing::info!("mouse look: {what}");
        }
    };
    let Some(b) = crate::bridge::active() else {
        say(1, "no Metal backend made yet");
        return None;
    };
    let Some(a) = b.poll_mouse() else {
        say(2, "the bridge's window monitor is not in yet");
        return None;
    };
    say(4, "the bridge answers");
    Some(MetalMouse {
        dx: a.dx,
        dy: a.dy,
        scroll_y: a.scroll_y,
        buttons: a.buttons as u32,
        captured: a.captured != 0,
        pressure: (a.pressure_seen != 0).then_some((a.pressure, a.stage as u32)),
        pressure_device: a.pressure_capable != 0,
    })
}
