//! Direct SSA -> Apple AIR 2.7 / `MTLB` v2.8 backend (Phase 5 prototype, opt-in `HAYT_AIR_DIRECT=1`).
//!
//! Lowers eligible post-optimization compute `bitcode::Module` IR directly into
//! Apple AIR 2.7 bitcode wrapped in a minimal 248-byte `MTLB` v2.8 container and
//! a 16-byte `"HAIR"` envelope, bypassing both DXIL/DXBC serialization and
//! `libmetalirconverter.dylib` (including its global conversion lock).
//!
//! Any compute shader containing an unsupported instruction, binding kind, or
//! non-compute stage cleanly returns `None`, falling back to the standard DXIL -> MSC path.

pub mod bitcode;
pub mod lower;
pub mod metallib;
mod opt;

pub use metallib::HAIR_MAGIC;

/// Root descriptor kind for collision-free lookup inside `top_level_global_ab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootKind {
    Srv,
    Uav,
    Cbv,
}

/// Exact byte offset inside `top_level_global_ab` (`buffer(2)`) for a root
/// parameter bound to a compute shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopAbSlot {
    /// Root constants (`b0, space 0`), always starting at offset 0.
    UserData { dwords: u32 },
    /// Root descriptor pointer (`ptr addrspace(1)`) for `(kind, space, register)`.
    RootPtr { kind: RootKind, space: u32, register: u32, byte_offset: u32 },
    /// Static sampler table pointer (`u64` -> array of 24-byte `Entry` structs)
    /// placed at the very end of `top_level_global_ab` when static samplers exist.
    StaticSamplersTable { byte_offset: u32 },
}

/// Attempts to lower a post-opt compute `bitcode::Module` directly into a
/// `"HAIR"`-framed `MTLB` v2.8 payload. Returns `None` on any unsupported op
/// or binding so the caller falls back cleanly to DXIL -> MSC.
pub(crate) fn emit_compute_hair(
    m: &crate::emit::bitcode::Module,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<Vec<u8>> {
    let (air_bc, extra_json) =
        lower::lower_compute_module_with_meta(m, tg_size, top_ab_slots, bounds_check)?;
    let mtlb = metallib::build_mtlb(&air_bc, "main");
    Some(metallib::wrap_hair_for("main", metallib::StageKind::Compute, &extra_json, &mtlb))
}

/// Attempts to lower a post-opt graphics `bitcode::Module` (Vertex, Fragment,
/// or Mesh) directly into a `"HAIR"`-framed `MTLB` v2.8 payload.
pub(crate) fn emit_graphics_hair(
    m: &crate::emit::bitcode::Module,
    spec: &lower::GfxSpec<'_>,
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<Vec<u8>> {
    let (air_bc, extra_json) =
        lower::lower_graphics_module_opts(m, spec, top_ab_slots, bounds_check)?;
    let mtlb = metallib::build_mtlb_for(&air_bc, "main", spec.stage);
    Some(metallib::wrap_hair_for("main", spec.stage, &extra_json, &mtlb))
}

/// Extra memory-space / static-sampler flags matching `hayt-gpu`'s `layout::layout`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ComputeExtraSlots {
    pub memory: bool,
    pub memory_dirty: bool,
    pub view_addresses: bool,
    pub view_marks: bool,
    pub view_writes: bool,
    pub static_samplers: bool,
}

/// Builds canonical `TopAbSlot` layout matching `hayt-gpu`'s compute `StagePlan`
/// and `pipeline::layout::layout` exact order:
/// 1. `b0, space 0` user-data constants (`user_data_dwords`, 0-based)
/// 2. `root_cbvs`, `root_srvs`, `root_uavs` (`ROOT_CBV_SPACE = 1`, 8-byte aligned)
/// 3. `memory` (`t0, space 2`), `memory_dirty` (`u0, space 2`), `view_addresses` (`t1, space 2`)
/// 4. `view_marks` (`t2, space 2`), `view_writes` (`u1, space 2`)
/// 5. `StaticSamplersTable` pointer at the end when static samplers are present.
pub(crate) fn canonical_compute_top_ab(
    user_data_dwords: u32,
    root_cbvs: &[u8],
    root_srvs: &[u8],
    root_uavs: &[u8],
    extra: ComputeExtraSlots,
) -> Vec<TopAbSlot> {
    let mut slots = Vec::new();
    let mut off = 0u32;
    if user_data_dwords > 0 {
        slots.push(TopAbSlot::UserData { dwords: user_data_dwords });
        off = user_data_dwords.saturating_mul(4);
    }
    let mut push_ptr = |kind: RootKind, space: u32, reg: u32| {
        if !off.is_multiple_of(8) {
            off = off.next_multiple_of(8);
        }
        slots.push(TopAbSlot::RootPtr {
            kind,
            space,
            register: reg,
            byte_offset: off,
        });
        off += 8;
    };
    for &r in root_cbvs {
        push_ptr(RootKind::Cbv, crate::emit::ROOT_CBV_SPACE, u32::from(r));
    }
    for &r in root_srvs {
        push_ptr(RootKind::Srv, crate::emit::ROOT_CBV_SPACE, u32::from(r));
    }
    for &r in root_uavs {
        push_ptr(RootKind::Uav, crate::emit::ROOT_CBV_SPACE, u32::from(r));
    }
    if extra.memory {
        push_ptr(RootKind::Srv, crate::emit::MEMORY_SPACE, 0);
    }
    if extra.memory_dirty {
        push_ptr(RootKind::Uav, crate::emit::MEMORY_SPACE, 0);
    }
    if extra.view_addresses {
        push_ptr(RootKind::Srv, crate::emit::MEMORY_SPACE, 1);
    }
    if extra.view_marks {
        push_ptr(RootKind::Srv, crate::emit::MEMORY_SPACE, crate::emit::VIEW_MARKS);
    }
    if extra.view_writes {
        push_ptr(RootKind::Uav, crate::emit::MEMORY_SPACE, crate::emit::VIEW_WRITES);
    }
    if extra.static_samplers {
        if !off.is_multiple_of(8) {
            off = off.next_multiple_of(8);
        }
        slots.push(TopAbSlot::StaticSamplersTable { byte_offset: off });
    }
    slots
}

/// Extracts an embedded `"HAIR"` FourCC part from a DXBC container, if present.
pub fn extract_hair_part(container: &[u8]) -> Option<&[u8]> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return None;
    }
    let count = u32::from_le_bytes(container[28..32].try_into().ok()?) as usize;
    let table_end = 32usize.checked_add(count.checked_mul(4)?)?;
    if table_end > container.len() {
        return None;
    }
    for i in 0..count {
        let off = u32::from_le_bytes(container[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        let hdr_end = off.checked_add(8)?;
        if hdr_end > container.len() {
            return None;
        }
        let fourcc = &container[off..off + 4];
        let size = u32::from_le_bytes(container[off + 4..off + 8].try_into().ok()?) as usize;
        let end = hdr_end.checked_add(size)?;
        if end > container.len() {
            return None;
        }
        if fourcc == b"HAIR" {
            return Some(&container[hdr_end..end]);
        }
    }
    None
}
