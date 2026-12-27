//! `HAYT_METAL_SMALL_ATOMICS=1` (opt-in): back unordered-access `R8_UINT` and
//! `R16_UINT` 2D single-sample textures with `R32_UINT` on Metal.
//!
//! Metal supports texture atomics only on 32-bit integer pixel formats. On
//! smaller unsigned integer formats, atomic operations can drop updates or
//! corrupt adjacent memory. When enabled, qualifying textures are allocated as
//! `R32_UINT`, views validate against the original small format, clears clamp
//! or mask to the original bit range, and copies/readbacks convert through a
//! lazily allocated twin texture matching the title's pixel format.

use super::format::mtl;
use crate::resource::ResourceDesc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(test)]
thread_local! {
    pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.get() {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("HAYT_METAL_SMALL_ATOMICS");
        if on {
            tracing::info!("HAYT_METAL_SMALL_ATOMICS=1: promoting UAV R8_UINT/R16_UINT 2D textures to R32_UINT");
        }
        on
    })
}

fn small(format: u32) -> Option<u64> {
    match crate::resource::pc_format(format) {
        57 => Some(mtl::R16_UINT),
        62 => Some(mtl::R8_UINT),
        _ => None,
    }
}

fn described(desc: &ResourceDesc) -> bool {
    const TEXTURE_2D: u32 = 3;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    small(desc.format).is_some()
        && desc.dimension == TEXTURE_2D
        && desc.sample_count <= 1
        && desc.flags & UNORDERED != 0
        && desc.flags & DEPTH == 0
}

pub(super) fn wanted(desc: &ResourceDesc) -> bool {
    described(desc) && on()
}

pub(crate) fn of(format: u64, console: u32) -> Option<u64> {
    small(console).filter(|_| format == mtl::R32_UINT)
}

pub(crate) fn view_format(small: u64, asked: u64) -> Option<u64> {
    if asked == small || asked == mtl::R32_UINT {
        return Some(mtl::R32_UINT);
    }
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    let n = REFUSED.fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_multiple_of(1024) {
        tracing::warn!(n, small, asked, "metal: refused incompatible view of R32Uint-backed small texture (HAYT_METAL_SMALL_ATOMICS)");
    }
    None
}

fn most(small: u64) -> u32 {
    if small == mtl::R8_UINT { 0xff } else { 0xffff }
}

pub(crate) fn clear_colour(small: u64, colour: [f32; 4]) -> [f32; 4] {
    colour.map(|v| if v.is_nan() { 0.0 } else { v.clamp(0.0, most(small) as f32) })
}

pub(crate) fn clear_words(small: u64, words: [u32; 4]) -> [u32; 4] {
    words.map(|v| v & most(small))
}

pub(crate) fn made(desc: &ResourceDesc) {
    static MADE: AtomicU64 = AtomicU64::new(0);
    let n = MADE.fetch_add(1, Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        tracing::info!(
            n,
            width = desc.width,
            height = desc.height,
            layers = desc.depth_or_array_size,
            format = desc.format,
            "metal: backing small integer UAV texture as R32Uint (HAYT_METAL_SMALL_ATOMICS)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R8_UINT: u32 = 62;
    const R16_UINT: u32 = 57;

    fn mask(format: u32, change: impl Fn(&mut ResourceDesc)) -> ResourceDesc {
        let mut desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 320,
            height: 180,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1 | 4,
        };
        change(&mut desc);
        desc
    }

    #[cfg(windows)]
    #[test]
    fn usage_strips_atomic_flag_for_non_promoted_small_formats_when_enabled() {
        const R8_SINT: u32 = 64;
        const R16_SINT: u32 = 59;
        for format in [R8_SINT, R16_SINT] {
            for on in [false, true] {
                FORCED.set(Some(on));
                let made = crate::metal::texture::described(&mask(format, |_| ()), 0x20).expect("a texture");
                assert_eq!(made.usage & 0x20 != 0, !on, "{format}, switch {on}");
            }
        }
        FORCED.set(None);
    }

    #[test]
    fn qualifies_only_small_unsigned_2d_single_sample_uav_textures() {
        for format in [R8_UINT, R16_UINT] {
            assert!(described(&mask(format, |_| ())), "{format}");
            assert!(described(&mask(format, |d| d.flags = 4)), "{format}: UAV only");
            assert!(described(&mask(format, |d| (d.depth_or_array_size, d.mip_levels) = (6, 3))), "{format}: array/mips");
            assert!(!described(&mask(format, |d| d.flags = 1)), "{format}: no UAV");
            assert!(!described(&mask(format, |d| d.dimension = 4)), "{format}: 3D");
            assert!(!described(&mask(format, |d| d.sample_count = 4)), "{format}: MSAA");
        }
        for format in [60, 61, 64, 54, 53, 59, 50, 42] {
            assert!(!described(&mask(format, |_| ())), "{format}");
        }
    }

    #[test]
    fn switch_controls_promotion() {
        for state in [false, true] {
            FORCED.set(Some(state));
            assert_eq!(wanted(&mask(R8_UINT, |_| ())), state);
            assert!(!wanted(&mask(61, |_| ())));
        }
        FORCED.set(None);
    }

    #[test]
    fn view_format_validates_compatibility() {
        assert_eq!(of(mtl::R32_UINT, R8_UINT), Some(mtl::R8_UINT));
        assert_eq!(of(mtl::R32_UINT, R16_UINT), Some(mtl::R16_UINT));
        assert_eq!(of(mtl::R8_UINT, R8_UINT), None);
        assert_eq!(of(mtl::R32_UINT, 42), None);
        assert_eq!(of(mtl::R32_UINT, 67), None);
        for small in [mtl::R8_UINT, mtl::R16_UINT] {
            assert_eq!(view_format(small, small), Some(mtl::R32_UINT));
            assert_eq!(view_format(small, mtl::R32_UINT), Some(mtl::R32_UINT));
            for other in [mtl::R8_UNORM, mtl::R8_SINT, mtl::R16_FLOAT, mtl::R32_FLOAT] {
                assert_eq!(view_format(small, other), None, "{small} as {other}");
            }
        }
        assert_eq!(view_format(mtl::R8_UINT, mtl::R16_UINT), None);
    }

    #[test]
    fn clears_clamp_and_mask_to_original_bit_width() {
        let colour = [-1.0, 300.0, f32::NAN, f32::INFINITY];
        assert_eq!(clear_colour(mtl::R8_UINT, colour), [0.0, 255.0, 0.0, 255.0]);
        assert_eq!(clear_colour(mtl::R16_UINT, colour), [0.0, 300.0, 0.0, 65535.0]);
        let words = [0x1_0107, 7, u32::MAX, 0];
        assert_eq!(clear_words(mtl::R8_UINT, words), [7, 7, 0xff, 0]);
        assert_eq!(clear_words(mtl::R16_UINT, words), [0x107, 7, 0xffff, 0]);
    }
}
