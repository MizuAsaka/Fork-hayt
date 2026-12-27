//! `HAYT_FULL_REFLECTIONS`: trace ray-traced reflections at full render resolution.
//!
//! When unset, follows `HAYT_PRO_LOOK=1` if ray tracing is enabled.

use std::sync::OnceLock;

/// Returns whether full-resolution reflection tracing is enabled (read once).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let look = crate::pro_look::on() && crate::pro_look::rays();
        let on = wanted(std::env::var("HAYT_FULL_REFLECTIONS").ok().as_deref(), look);
        if on {
            tracing::info!(
                "HAYT_FULL_REFLECTIONS: reflections are traced at the full render size"
            );
        }
        on
    })
}

fn wanted(value: Option<&str>, look: bool) -> bool {
    match value.map(str::trim) {
        None | Some("") => look,
        Some(v) => v == "1",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_setting_overrides_pro_look_default() {
        assert!(
            !wanted(None, false)
                && !wanted(Some(""), false)
                && !wanted(Some("0"), false)
                && wanted(Some(" 1 "), false)
        );
        assert!(
            wanted(None, true)
                && wanted(Some(""), true)
                && !wanted(Some("0"), true)
                && wanted(Some("1"), true)
        );
    }
}
