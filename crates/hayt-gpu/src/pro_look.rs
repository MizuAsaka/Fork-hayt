//! `HAYT_PRO_LOOK=1`: opt-in higher title picture settings on top of Series X,
//! paired with [`crate::full_reflections`] when ray tracing is active.

use std::sync::OnceLock;

/// Returns whether `HAYT_PRO_LOOK=1` is set (read once).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_PRO_LOOK").is_ok_and(|v| v.trim() == "1"))
}

/// Returns whether ray tracing is active for this run (hardware or BVH builder).
pub fn rays() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let of = |name| std::env::var(name).ok();
        traced(
            of("HAYT_METAL_RT").as_deref(),
            of("HAYT_BVH_BUILDER").as_deref(),
        )
    })
}

fn traced(metal: Option<&str>, builder: Option<&str>) -> bool {
    metal.is_some_and(|v| v.trim() == "only")
        || builder.is_some_and(|v| matches!(v.trim(), "1" | "keep"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_follow_metal_rt_and_bvh_builder() {
        assert!(!traced(None, None));
        assert!(traced(Some("only"), None));
        assert!(traced(None, Some("1")));
        assert!(traced(Some("1"), Some("1")));
        assert!(!traced(Some("1"), None));
    }
}
