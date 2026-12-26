//! Host Metal Unix bridge client, macOS input (DualSense, mouse look),
//! overlay panels, live controls, performance advisor, and HDR display policy.

use std::sync::OnceLock;

pub mod advisor;
#[cfg(any(windows, target_os = "macos"))]
pub mod bridge;
pub mod dualsense;
pub mod hdr;
pub mod live;
pub mod mast_native;
#[cfg(windows)]
pub mod mouse;
pub mod overlay;

#[cfg(windows)]
pub use bridge::promote_current_thread_qos;
#[cfg(windows)]
pub use mouse::{MetalMouse, metal_poll_mouse};

/// Whether `HAYT_GPU=metal` asks for the native Metal backend (read once).
pub fn metal_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HAYT_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
        if on {
            tracing::info!("HAYT_GPU=metal: native Metal backend enabled (D3D12 host disabled)");
        }
        on
    })
}
