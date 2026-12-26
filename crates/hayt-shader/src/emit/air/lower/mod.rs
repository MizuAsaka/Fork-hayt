//! Direct compute lowering from post-opt DXIL `bitcode::Module` to AIR 2.7 `AirModule`.
//!
//! Tier 1 + Tier 2 compute support:
//! - Root CBV/SRV/UAV pointers, `UserData` constants, `memory`/`view_*` `top_ab` slots
//! - Raw/structured buffers (`.i32`, `.f32`, `.i16`, `.f16`, `.i64`), 32-bit atomics & `cmpxchg`
//! - Textures & typed buffers (`2d`, `2d_array`, `3d`, `cube`, `buffer_1d`), heap & static samplers,
//!   `sample*`, `sampleCmp*`, `gather*`, `getDimensions` (with `air.is_null_texture_*`)
//! - Wave/SIMD/quad intrinsics (`waveGetLaneIndex` via arg 8, `simd_*`, `quad_shuffle*`)
//! - `f32` and `f16` math, `legacyF32ToF16`/`legacyF16ToF32`, bit ops, barriers, LDS
//!
//! Strictly conservative: returns `None` immediately on any unsupported
//! instruction, intrinsic, binding kind, or type so the caller transparently
//! falls back to the standard DXIL -> MSC pipeline.

mod graphics;
mod rt;
mod tex;
mod wave;

pub(crate) use graphics::GfxSpec;

use std::collections::HashMap;

use super::bitcode::{
    AirModule, BinOp, CastOp, Const as AirConst, Op as AirOp, RmwOp, Term as AirTerm, Ty as AirTy,
    V as AirV,
};
use super::metallib::StageKind;
use super::{RootKind, TopAbSlot};
use crate::emit::bitcode::{
    Bin, Cast, Const as DxConst, Module as DxModule, Op as DxOp, Rmw, Term as DxTerm,
    TypeDef as DxTypeDef, V as DxV,
};

/// Live system-value and argument-buffer usage discovered before emitting the entry signature.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct StageUsage {
    pub lid: bool,
    pub tg_id: bool,
    pub gid: bool,
    pub tid_in_tg: bool,
    pub quad: bool,
    pub lane_index: bool,
    pub top_ab: bool,
    pub res_heap: bool,
    pub smp_heap: bool,
}

impl StageUsage {
    pub fn heap_mask(&self) -> u32 {
        u32::from(self.res_heap) | (u32::from(self.smp_heap) << 1) | (u32::from(self.top_ab) << 2)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum CbufKind {
    I32,
    F32,
    I16,
    F16,
}

/// Returns `(start_lane, count)` when `mask & 0xf` selects 2, 3, or 4 contiguous lanes.
fn contiguous_mask_run(mask: u8) -> Option<(usize, usize)> {
    match mask & 0xf {
        0b0011 => Some((0, 2)),
        0b0110 => Some((1, 2)),
        0b1100 => Some((2, 2)),
        0b0111 => Some((0, 3)),
        0b1110 => Some((1, 3)),
        0b1111 => Some((0, 4)),
        _ => None,
    }
}

/// Tracked origin of a DXIL handle (`dx.op.createHandleFromBinding` /
/// `createHandleFromHeap` / `annotateHandle`).
#[derive(Debug, Clone, Copy)]
pub(super) enum Handle {
    /// Root constants (`b0, space 0`) -> `%top_ab` offset 0.
    UserData,
    /// Root descriptor pointer in `top_ab` at `byte_offset`.
    RootBuf { byte_offset: u32 },
    /// Static sampler index in `top_ab`'s trailing `StaticSamplersTable`.
    StaticSampler { reg: u32 },
    /// Heap-indexed resource (`def_ab` = defining block, `idx` in AIR `i32`, `kind`, `uav`, `stride`).
    Heap { def_ab: usize, idx: AirV, kind: u8, uav: bool, stride: u32 },
    /// Heap-indexed sampler (`smp_desc_heap_ab` `buffer(1)`).
    HeapSampler { def_ab: usize, idx: AirV },
}

#[derive(Debug, Clone)]
pub(super) enum MappedVal {
    Val(AirV),
    /// A DXIL handle does not materialize as a value until dereferenced.
    Handle(Handle),
    /// Deferred `cbufferLoadLegacy` row; only extracted lanes emit loads.
    UserDataRow { row_const: Option<u32>, row_val: AirV, kind: CbufKind },
    /// Deferred aggregate (e.g. `rawBufferLoad`, `textureLoad`, `waveActiveBallot`).
    Fields(Vec<AirV>),
    /// Inline ray query state allocated in `entry_ab`.
    RayQuery { rq: AirV, meta_slot: AirV, valid_slot: AirV, static_flags: u32 },
}

pub(super) struct LowerCtx<'a> {
    pub(super) air: AirModule,
    pub(super) dx_consts: &'a [(crate::emit::bitcode::Ty, DxConst)],
    pub(super) dx_types: &'a [DxTypeDef],
    pub(super) ty_map: Vec<Option<AirTy>>,
    pub(super) global_map: Vec<Option<AirV>>,
    pub(super) const_cache: HashMap<u32, AirV>,
    pub(super) inst_map: Vec<Option<MappedVal>>,
    pub(super) root_ptrs: HashMap<(RootKind, u32, u32), u32>,
    pub(super) static_samplers_off: Option<u32>,
    pub(super) user_data_dwords: u32,
    pub(super) fast_math: u64,
    pub(super) bounds_check: bool,
    pub(super) entry_ab: usize,

    // Per-function hoisted base pointers & descriptor/constant caches
    pub(super) top_ab_i8: Option<AirV>,
    pub(super) res_heap_i8: Option<AirV>,
    pub(super) smp_heap_i8: Option<AirV>,
    pub(super) top_ab_cbuf: [Option<AirV>; 4],
    pub(super) root_buf_cache: HashMap<u32, AirV>,
    pub(super) static_tbl_ptr: Option<AirV>,
    pub(super) static_sampler_cache: HashMap<u32, (AirV, Option<AirV>)>,
    pub(super) res_entry_cache: HashMap<(usize, AirV), AirV>,
    pub(super) smp_entry_cache: HashMap<(usize, AirV), AirV>,
    pub(super) buf_desc_cache: HashMap<(usize, AirV), (AirV, Option<(AirV, AirV)>)>,
    pub(super) tex_desc_cache: HashMap<(usize, AirV, AirTy), (AirV, Option<AirV>)>,
    pub(super) smp_desc_cache: HashMap<(usize, AirV), (AirV, Option<AirV>)>,
    pub(super) rtas_desc_cache: HashMap<(usize, AirV), AirV>,
    pub(super) userdata_cache: HashMap<(CbufKind, u32), AirV>,

    // Cached AIR types
    pub(super) void_ty: AirTy,
    pub(super) i1_ty: AirTy,
    pub(super) i8_ty: AirTy,
    pub(super) i16_ty: AirTy,
    pub(super) i32_ty: AirTy,
    pub(super) i64_ty: AirTy,
    pub(super) f16_ty: AirTy,
    pub(super) f32_ty: AirTy,
    pub(super) v2i32_ty: AirTy,
    pub(super) v3i32_ty: AirTy,
    pub(super) v4i32_ty: AirTy,
    pub(super) v4i64_ty: AirTy,
    pub(super) v2f32_ty: AirTy,
    pub(super) v3f32_ty: AirTy,
    pub(super) v4f32_ty: AirTy,
    pub(super) i8_p1: AirTy,
    pub(super) i8_p2: AirTy,
    pub(super) i16_p1: AirTy,
    pub(super) f16_p1: AirTy,
    pub(super) i32_p0: AirTy,
    pub(super) i32_p1: AirTy,
    pub(super) i32_p2: AirTy,
    pub(super) v4i32_p0: AirTy,
    pub(super) f32_p1: AirTy,
    pub(super) f16_p2: AirTy,
    pub(super) i16_p2: AirTy,
    pub(super) i64_p1: AirTy,
    pub(super) tex2d_p: AirTy,
    pub(super) tex2d_arr_p: AirTy,
    pub(super) tex3d_p: AirTy,
    pub(super) texcube_p: AirTy,
    pub(super) tbuf_p: AirTy,
    pub(super) sampler_p: AirTy,
    pub(super) read_f32_ret: AirTy,
    pub(super) read_i32_ret: AirTy,
    pub(super) cmp_f32_ret: AirTy,
    pub(super) rq_p: AirTy,
    pub(super) accel_p1: AirTy,

    // Live entry args (only present when used)
    pub(super) arg_lid: Option<AirV>,
    pub(super) arg_tg_id: Option<AirV>,
    pub(super) arg_gid: Option<AirV>,
    pub(super) arg_tid_in_tg: Option<AirV>,
    pub(super) arg_top_ab: Option<AirV>,
    pub(super) arg_res_heap: Option<AirV>,
    pub(super) arg_smp_heap: Option<AirV>,
    pub(super) arg_lane_index: Option<AirV>,
    pub(in crate::emit::air::lower) gfx: Option<graphics::GfxState>,
}

impl<'a> LowerCtx<'a> {
    pub(super) fn is_undef(&self, v: DxV) -> bool {
        matches!(v, DxV::Const(ci) if matches!(self.dx_consts[ci as usize].1, DxConst::Undef))
    }

    pub(super) fn const_u32(&self, v: DxV) -> Option<u32> {
        let DxV::Const(ci) = v else { return None };
        match self.dx_consts[ci as usize].1 {
            DxConst::Int(n) => Some(n as u32),
            _ => None,
        }
    }

    pub(super) fn handle_of(&self, v: DxV) -> Option<Handle> {
        let DxV::Inst(hi) = v else { return None };
        match self.inst_map[hi as usize].as_ref()? {
            MappedVal::Handle(h) => Some(*h),
            _ => None,
        }
    }

    pub(super) fn lower_const(&mut self, ci: u32) -> Option<AirV> {
        if let Some(&v) = self.const_cache.get(&ci) {
            return Some(v);
        }
        let (cty, c) = &self.dx_consts[ci as usize];
        let aty = self.ty_map[cty.0 as usize]?;
        let av = match c {
            DxConst::Int(v) => self.air.const_val(aty, AirConst::Int(*v)),
            DxConst::Float(bits) => {
                if matches!(self.dx_types[cty.0 as usize], DxTypeDef::Half) {
                    self.air.const_val(aty, AirConst::Half(*bits as u16))
                } else {
                    self.air.const_val(aty, AirConst::Float(*bits))
                }
            }
            DxConst::Undef => self.air.c_undef(aty),
            DxConst::Aggregate(_) => return None,
        };
        self.const_cache.insert(ci, av);
        Some(av)
    }

    pub(super) fn val_of(&mut self, v: DxV) -> Option<AirV> {
        match v {
            DxV::Global(gi) => self.global_map[gi as usize],
            DxV::Const(ci) => self.lower_const(ci),
            DxV::Inst(ii) => match self.inst_map[ii as usize].as_ref()? {
                MappedVal::Val(av) => Some(*av),
                _ => None,
            },
            DxV::Func(_) => None,
        }
    }

    pub(super) fn parse_bind_const(&self, v: DxV) -> Option<(u32, u32, u32)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &self.dx_consts[ci as usize] else { return None };
        if elts.len() < 4 {
            return None;
        }
        let get_i = |e: u32| -> Option<u32> {
            match self.dx_consts[e as usize].1 {
                DxConst::Int(n) => Some(n as u32),
                _ => None,
            }
        };
        Some((get_i(elts[3])?, get_i(elts[0])?, get_i(elts[2])?))
    }

    pub(super) fn parse_res_props(&self, v: DxV) -> Option<(u8, bool, u32)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &self.dx_consts[ci as usize] else { return None };
        let p0 = match self.dx_consts[*elts.first()? as usize].1 {
            DxConst::Int(n) => n as u32,
            _ => return None,
        };
        let p1 = match elts.get(1).map(|&e| &self.dx_consts[e as usize].1) {
            Some(DxConst::Int(n)) => *n as u32,
            _ => 0,
        };
        Some(((p0 & 0xff) as u8, (p0 & 0x1000) != 0, p1))
    }

    pub(super) fn natural_align_log2(&self, ty: crate::emit::bitcode::Ty) -> u8 {
        match self.dx_types[ty.0 as usize] {
            DxTypeDef::Int(1 | 8) => 0,
            DxTypeDef::Int(16) | DxTypeDef::Half => 1,
            DxTypeDef::Int(64) => 3,
            _ => 2,
        }
    }

    pub(super) fn top_ab_i8(&mut self) -> Option<AirV> {
        if let Some(p) = self.top_ab_i8 {
            return Some(p);
        }
        let arg = self.arg_top_ab?;
        let p = self.air.emit(self.entry_ab, self.i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.top_ab_i8 = Some(p);
        Some(p)
    }

    pub(super) fn res_heap_i8(&mut self) -> Option<AirV> {
        if let Some(p) = self.res_heap_i8 {
            return Some(p);
        }
        let arg = self.arg_res_heap?;
        let p = self.air.emit(self.entry_ab, self.i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.res_heap_i8 = Some(p);
        Some(p)
    }

    pub(super) fn smp_heap_i8(&mut self) -> Option<AirV> {
        if let Some(p) = self.smp_heap_i8 {
            return Some(p);
        }
        let arg = self.arg_smp_heap?;
        let p = self.air.emit(self.entry_ab, self.i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.smp_heap_i8 = Some(p);
        Some(p)
    }

    pub(super) fn top_ab_cbuf_ptr(&mut self, kind: CbufKind) -> Option<AirV> {
        let idx = kind as usize;
        if let Some(p) = self.top_ab_cbuf[idx] {
            return Some(p);
        }
        let arg = self.arg_top_ab?;
        let pty = match kind {
            CbufKind::I32 => self.i32_p2,
            CbufKind::F32 => self.air.ptr(self.f32_ty, 2),
            CbufKind::I16 => self.i16_p2,
            CbufKind::F16 => self.f16_p2,
        };
        let p = self.air.emit(self.entry_ab, pty, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.top_ab_cbuf[idx] = Some(p);
        Some(p)
    }

    /// Returns `(ptr_i8, Option<(size_bytes_u64, ptr_ok_i1)>)`.
    /// `RootBuf` loads are hoisted/deduped in `entry_ab` and host-bounded (`None`).
    /// Heap buffers (`kind: 11 | 12`) are cached in `entry_ab` (constant index) or
    /// `def_ab` (dynamic index) and carry `(sz, ptr != null && sz != 0)` when
    /// `bounds_check` is enabled.
    pub(super) fn resolve_buf_ptr(&mut self, h: Handle) -> Option<(AirV, Option<(AirV, AirV)>)> {
        match h {
            Handle::RootBuf { byte_offset } => {
                if let Some(&ptr) = self.root_buf_cache.get(&byte_offset) {
                    return Some((ptr, None));
                }
                let base_i8 = self.top_ab_i8()?;
                let slot_i8 = if byte_offset == 0 {
                    base_i8
                } else {
                    let off = self.air.c_i64(i64::from(byte_offset));
                    self.air.emit(
                        self.entry_ab,
                        self.i8_p2,
                        AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: base_i8, indices: vec![off] },
                    )
                };
                let i8_p1_p2 = self.air.ptr(self.i8_p1, 2);
                let slot_p = self.air.emit(self.entry_ab, i8_p1_p2, AirOp::Cast { op: CastOp::Bitcast, v: slot_i8 });
                let ptr = self.air.emit(self.entry_ab, self.i8_p1, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false });
                self.root_buf_cache.insert(byte_offset, ptr);
                Some((ptr, None))
            }
            Handle::Heap { def_ab, idx, kind: 11 | 12, .. } => {
                let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
                if let Some(&cached) = self.buf_desc_cache.get(&(target_ab, idx)) {
                    return Some(cached);
                }
                let entry_i8 = self.resolve_res_entry_i8(def_ab, idx)?;
                let i8_p1_p2 = self.air.ptr(self.i8_p1, 2);
                let entry_p = self.air.emit(target_ab, i8_p1_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
                let ptr = self.air.emit(target_ab, self.i8_p1, AirOp::Load { ptr: entry_p, align_log2: 3, volatile: false });
                let bounds = if self.bounds_check {
                    let c16 = self.air.c_i64(16);
                    let sz_i8 = self.air.emit(
                        target_ab,
                        self.i8_p2,
                        AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: entry_i8, indices: vec![c16] },
                    );
                    let i64_p2 = self.air.ptr(self.i64_ty, 2);
                    let sz_p = self.air.emit(target_ab, i64_p2, AirOp::Cast { op: CastOp::Bitcast, v: sz_i8 });
                    let sz = self.air.emit(target_ab, self.i64_ty, AirOp::Load { ptr: sz_p, align_log2: 3, volatile: false });
                    let z = self.air.c_i64(0);
                    let ptr_u64 = self.air.emit(target_ab, self.i64_ty, AirOp::Cast { op: CastOp::PtrToInt, v: ptr });
                    let ok_ptr = self.air.emit(target_ab, self.i1_ty, AirOp::Cmp { pred: 33, a: ptr_u64, b: z });
                    let ok_sz = self.air.emit(target_ab, self.i1_ty, AirOp::Cmp { pred: 33, a: sz, b: z });
                    let ptr_ok = self.air.emit(target_ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: ok_ptr, b: ok_sz, fast_math: 0 });
                    Some((sz, ptr_ok))
                } else {
                    None
                };
                self.buf_desc_cache.insert((target_ab, idx), (ptr, bounds));
                Some((ptr, bounds))
            }
            _ => None,
        }
    }

    /// Emits `ptr_ok && off64 < (off64 + bytes) && (off64 + bytes) <= sz` (u64).
    pub(super) fn emit_buf_in_bounds(&mut self, ab: usize, off64: AirV, bytes: i64, sz: AirV, ptr_ok: AirV) -> AirV {
        let cb = self.air.c_i64(bytes);
        let end = self.air.emit(ab, self.i64_ty, AirOp::Bin { op: BinOp::Add, a: off64, b: cb, fast_math: 0 });
        let no_wrap = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 36, a: off64, b: end }); // ICMP_ULT
        let in_rng = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 37, a: end, b: sz }); // ICMP_ULE
        let c1 = self.air.emit(ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: no_wrap, b: in_rng, fast_math: 0 });
        self.air.emit(ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: ptr_ok, b: c1, fast_math: 0 })
    }
}

/// Lowers a post-opt compute `DxModule` into AIR 2.7 LLVM bitcode with
/// explicit per-access heap buffer bounds checks enabled.
/// Returns `None` cleanly whenever an unsupported feature is encountered.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn lower_compute_module(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
) -> Option<Vec<u8>> {
    lower_compute_module_opts(dx, tg_size, top_ab_slots, true)
}

/// Lowers a post-opt compute `DxModule` into AIR 2.7 LLVM bitcode.
pub(crate) fn lower_compute_module_opts(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<Vec<u8>> {
    lower_compute_module_with_meta(dx, tg_size, top_ab_slots, bounds_check).map(|(bc, _)| bc)
}

/// Lowers a post-opt compute `DxModule` into AIR 2.7 LLVM bitcode plus
/// reflection JSON tail fields (`,"state":{"tg_size":[...]},"heaps":<mask>`).
pub(crate) fn lower_compute_module_with_meta(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<(Vec<u8>, String)> {
    lower_module_impl(dx, tg_size, None, top_ab_slots, bounds_check)
}

/// Lowers a post-opt graphics `DxModule` (Vertex, Fragment, Mesh) into AIR 2.7
/// LLVM bitcode plus reflection JSON tail fields with explicit bounds checks.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn lower_graphics_module(
    dx: &DxModule,
    spec: &GfxSpec<'_>,
    top_ab_slots: &[TopAbSlot],
) -> Option<(Vec<u8>, String)> {
    lower_graphics_module_opts(dx, spec, top_ab_slots, true)
}

/// Lowers a post-opt graphics `DxModule` (Vertex, Fragment, Mesh) into AIR 2.7
/// LLVM bitcode plus reflection JSON tail fields.
pub(crate) fn lower_graphics_module_opts(
    dx: &DxModule,
    spec: &GfxSpec<'_>,
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<(Vec<u8>, String)> {
    lower_module_impl(dx, spec.threads.unwrap_or([1, 1, 1]), Some(spec), top_ab_slots, bounds_check)
}

fn lower_module_impl(
    dx: &DxModule,
    tg_size: [u32; 3],
    gfx_spec: Option<&GfxSpec<'_>>,
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<(Vec<u8>, String)> {
    let total_threads = if gfx_spec.is_some() {
        gfx_spec.and_then(|s| s.threads).map_or(1, |t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
    } else {
        let tt = tg_size[0]
            .checked_mul(tg_size[1])?
            .checked_mul(tg_size[2])?;
        if tt == 0 || tt > 1024 {
            return None;
        }
        tt
    };

    let plan = dx.air_plan();
    if plan.layout.is_empty() {
        return None;
    }
    let has_uses = dx.air_inst_used(&plan);

    let dx_blocks = dx.air_blocks();
    let dx_insts = dx.air_insts();
    let dx_funcs = dx.air_funcs();
    let dx_consts = dx.air_consts();
    let dx_types = dx.air_types();

    // Pre-scan live instructions for exact system-value and argument-buffer usage.
    let mut usage = StageUsage::default();
    for &dx_bi in &plan.layout {
        for &ii in &dx_blocks[dx_bi].body {
            if !plan.live[ii as usize] {
                continue;
            }
            if let DxOp::Call(fi, args) = &dx_insts[ii as usize].op {
                match dx_funcs[*fi as usize].name.as_str() {
                    "dx.op.threadIdInGroup.i32" => usage.lid = true,
                    "dx.op.groupId.i32" => usage.tg_id = true,
                    "dx.op.threadId.i32" => usage.gid = true,
                    "dx.op.flattenedThreadIdInGroup.i32" => usage.tid_in_tg = true,
                    "dx.op.waveGetLaneIndex" => usage.lane_index = true,
                    "dx.op.createHandleFromBinding" => usage.top_ab = true,
                    "dx.op.createHandleFromHeap" => {
                        let is_smp = args
                            .get(2)
                            .and_then(|&v| match v {
                                DxV::Const(ci) => match dx_consts[ci as usize].1 {
                                    DxConst::Int(n) => Some(n != 0),
                                    _ => None,
                                },
                                _ => None,
                            })
                            .unwrap_or(false);
                        if is_smp {
                            usage.smp_heap = true;
                        } else {
                            usage.res_heap = true;
                        }
                    }
                    n if n.starts_with("dx.op.deriv") => usage.quad = true,
                    _ => {}
                }
            }
        }
    }

    let mut root_ptrs: HashMap<(RootKind, u32, u32), u32> = HashMap::new();
    let mut static_samplers_off = None;
    let mut user_data_dwords = 0u32;
    for &slot in top_ab_slots {
        match slot {
            TopAbSlot::RootPtr { kind, space, register, byte_offset } => {
                root_ptrs.insert((kind, space, register), byte_offset);
            }
            TopAbSlot::StaticSamplersTable { byte_offset } => {
                static_samplers_off = Some(byte_offset);
            }
            TopAbSlot::UserData { dwords } => {
                user_data_dwords = dwords;
            }
        }
    }

    let mut air = AirModule::new();
    let void_ty = air.void();
    let i1_ty = air.i1();
    let i8_ty = air.i8();
    let i16_ty = air.i16();
    let i32_ty = air.i32();
    let i64_ty = air.i64();
    let f16_ty = air.half();
    let f32_ty = air.f32();
    let v2i32_ty = air.vec(2, i32_ty);
    let v3i32_ty = air.vec(3, i32_ty);
    let v4i32_ty = air.vec(4, i32_ty);
    let v4i64_ty = air.vec(4, i64_ty);
    let v2f32_ty = air.vec(2, f32_ty);
    let v3f32_ty = air.vec(3, f32_ty);
    let v4f32_ty = air.vec(4, f32_ty);
    let i8_p1 = air.ptr(i8_ty, 1);
    let i8_p2 = air.ptr(i8_ty, 2);
    let i16_p1 = air.ptr(i16_ty, 1);
    let f16_p1 = air.ptr(f16_ty, 1);
    let i32_p0 = air.ptr(i32_ty, 0);
    let i32_p1 = air.ptr(i32_ty, 1);
    let i32_p2 = air.ptr(i32_ty, 2);
    let v4i32_p0 = air.ptr(v4i32_ty, 0);
    let f32_p1 = air.ptr(f32_ty, 1);
    let f16_p2 = air.ptr(f16_ty, 2);
    let i16_p2 = air.ptr(i16_ty, 2);
    let i64_p1 = air.ptr(i64_ty, 1);
    let top_ab_s = air.opaque("struct.top_level_global_ab");
    let top_ab_p = air.ptr(top_ab_s, 2);
    let res_heap_s = air.opaque("struct.res_desc_heap_ab");
    let res_heap_p = air.ptr(res_heap_s, 2);
    let smp_heap_s = air.opaque("struct.smp_desc_heap_ab");
    let smp_heap_p = air.ptr(smp_heap_s, 2);
    let tex2d_s = air.opaque("struct._texture_2d_t");
    let tex2d_p = air.ptr(tex2d_s, 1);
    let tex2d_arr_s = air.opaque("struct._texture_2d_array_t");
    let tex2d_arr_p = air.ptr(tex2d_arr_s, 1);
    let tex3d_s = air.opaque("struct._texture_3d_t");
    let tex3d_p = air.ptr(tex3d_s, 1);
    let texcube_s = air.opaque("struct._texture_cube_t");
    let texcube_p = air.ptr(texcube_s, 1);
    let tbuf_s = air.opaque("struct._texture_buffer_1d_t");
    let tbuf_p = air.ptr(tbuf_s, 1);
    let sampler_s = air.opaque("struct._sampler_t");
    let sampler_p = air.ptr(sampler_s, 2);
    let read_f32_ret = air.anon_struct(vec![v4f32_ty, i8_ty]);
    let read_i32_ret = air.anon_struct(vec![v4i32_ty, i8_ty]);
    let cmp_f32_ret = air.anon_struct(vec![f32_ty, i8_ty]);
    let rq_s = air.opaque("struct._intersection_query_t");
    let rq_p = air.ptr(rq_s, 0);
    let accel_s = air.opaque("struct._instance_acceleration_structure_t");
    let accel_p1 = air.ptr(accel_s, 1);

    let mut cs_arg_indices: Option<(
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
    )> = None;
    let (gfx_state, arg_lid, arg_tg_id, arg_gid, arg_tid_in_tg, arg_top_ab, arg_res_heap, arg_smp_heap, arg_lane_index) =
        if let Some(spec) = gfx_spec {
            let (_, _, st, lid, tgid, gid, tid, top, res, smp, lane) =
                graphics::init_graphics(&mut air, dx, spec, &usage, top_ab_p, res_heap_p, smp_heap_p)?;
            (Some(st), lid, tgid, gid, tid, top, res, smp, lane)
        } else {
            let mut params = Vec::new();
            let mut push = |ty: AirTy| -> (u32, AirV) {
                let i = params.len() as u32;
                params.push(ty);
                (i, AirV::Arg(i))
            };
            let (lid_i, arg_lid) = if usage.lid { let (i, v) = push(v3i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (tg_i, arg_tg_id) = if usage.tg_id { let (i, v) = push(v3i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (gid_i, arg_gid) = if usage.gid { let (i, v) = push(v3i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (tid_i, arg_tid_in_tg) = if usage.tid_in_tg { let (i, v) = push(i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (top_i, arg_top_ab) = if usage.top_ab { let (i, v) = push(top_ab_p); (Some(i), Some(v)) } else { (None, None) };
            let (res_i, arg_res_heap) = if usage.res_heap { let (i, v) = push(res_heap_p); (Some(i), Some(v)) } else { (None, None) };
            let (smp_i, arg_smp_heap) = if usage.smp_heap { let (i, v) = push(smp_heap_p); (Some(i), Some(v)) } else { (None, None) };
            let (lane_i, arg_lane_index) = if usage.lane_index { let (i, v) = push(i32_ty); (Some(i), Some(v)) } else { (None, None) };
            air.define_entry("main", params);
            cs_arg_indices = Some((lid_i, tg_i, gid_i, tid_i, top_i, res_i, smp_i, lane_i));
            (None, arg_lid, arg_tg_id, arg_gid, arg_tid_in_tg, arg_top_ab, arg_res_heap, arg_smp_heap, arg_lane_index)
        };

    // Map DXIL types -> AIR types.
    let mut ty_map: Vec<Option<AirTy>> = vec![None; dx_types.len()];
    for (idx, td) in dx_types.iter().enumerate() {
        let mapped = match td {
            DxTypeDef::Void => Some(void_ty),
            DxTypeDef::Int(1) => Some(i1_ty),
            DxTypeDef::Int(8) => Some(i8_ty),
            DxTypeDef::Int(16) => Some(i16_ty),
            DxTypeDef::Int(32) => Some(i32_ty),
            DxTypeDef::Int(64) => Some(i64_ty),
            DxTypeDef::Half => Some(f16_ty),
            DxTypeDef::Float => Some(f32_ty),
            DxTypeDef::Array(n, e) => ty_map.get(e.0 as usize).copied().flatten().map(|et| air.array(*n, et)),
            DxTypeDef::Ptr(p, space) => ty_map.get(p.0 as usize).copied().flatten().map(|pt| air.ptr(pt, *space)),
            DxTypeDef::Struct(_, _) | DxTypeDef::Func(_, _) | DxTypeDef::Int(_) => None,
        };
        ty_map[idx] = mapped;
    }

    // Lower LDS globals (`addrspace(3)`, no init).
    let mut global_map: Vec<Option<AirV>> = vec![None; dx.air_globals().len()];
    for (idx, g) in dx.air_globals().iter().enumerate() {
        if g.space != 3 || g.init.is_some() {
            continue;
        }
        let vty = ty_map[g.ty.0 as usize]?;
        let undef = match air.c_undef(vty) {
            AirV::Const(ci) => ci,
            _ => unreachable!(),
        };
        global_map[idx] = Some(air.add_global(&g.name, vty, 3, Some(undef), true, 2));
    }

    // Create basic blocks strictly in `plan.layout` order.
    let mut bb_map: Vec<Option<usize>> = vec![None; dx_blocks.len()];
    for &dx_bi in &plan.layout {
        bb_map[dx_bi] = Some(air.add_block());
    }
    let entry_ab = bb_map[plan.layout[0]]?;

    let fast_math = if dx.air_fast_math() != 0 { 0xf8 } else { 0 };
    air.fast_math = fast_math != 0;
    let mut ctx = LowerCtx {
        air,
        dx_consts,
        dx_types,
        ty_map,
        global_map,
        const_cache: HashMap::new(),
        inst_map: vec![None; dx_insts.len()],
        root_ptrs,
        static_samplers_off,
        user_data_dwords,
        fast_math,
        bounds_check,
        entry_ab,
        top_ab_i8: None,
        res_heap_i8: None,
        smp_heap_i8: None,
        top_ab_cbuf: [None; 4],
        root_buf_cache: HashMap::new(),
        static_tbl_ptr: None,
        static_sampler_cache: HashMap::new(),
        res_entry_cache: HashMap::new(),
        smp_entry_cache: HashMap::new(),
        buf_desc_cache: HashMap::new(),
        tex_desc_cache: HashMap::new(),
        smp_desc_cache: HashMap::new(),
        rtas_desc_cache: HashMap::new(),
        userdata_cache: HashMap::new(),
        void_ty,
        i1_ty,
        i8_ty,
        i16_ty,
        i32_ty,
        i64_ty,
        f16_ty,
        f32_ty,
        v2i32_ty,
        v3i32_ty,
        v4i32_ty,
        v4i64_ty,
        v2f32_ty,
        v3f32_ty,
        v4f32_ty,
        i8_p1,
        i8_p2,
        i16_p1,
        f16_p1,
        i32_p0,
        i32_p1,
        i32_p2,
        v4i32_p0,
        f32_p1,
        f16_p2,
        i16_p2,
        i64_p1,
        tex2d_p,
        tex2d_arr_p,
        tex3d_p,
        texcube_p,
        tbuf_p,
        sampler_p,
        read_f32_ret,
        read_i32_ret,
        cmp_f32_ret,
        rq_p,
        accel_p1,
        arg_lid,
        arg_tg_id,
        arg_gid,
        arg_tid_in_tg,
        arg_top_ab,
        arg_res_heap,
        arg_smp_heap,
        arg_lane_index,
        gfx: gfx_state,
    };
    ctx.alloc_gfx_output_slots();

    // Pre-allocate live PHI placeholders in layout order.
    let mut phi_nodes: Vec<(usize, u32, AirV)> = Vec::new();
    for &dx_bi in &plan.layout {
        let ab = bb_map[dx_bi]?;
        for &ii in &dx_blocks[dx_bi].phis {
            if !plan.live[ii as usize] {
                continue;
            }
            let inst = &dx_insts[ii as usize];
            if matches!(inst.op, DxOp::Phi(_)) {
                let aty = ctx.ty_map[inst.ty.0 as usize]?;
                let phi = ctx.air.emit(ab, aty, AirOp::Phi(Vec::new()));
                ctx.inst_map[ii as usize] = Some(MappedVal::Val(phi));
                phi_nodes.push((dx_bi, ii, phi));
            }
        }
    }

    // Track the exiting AIR block for each original layout AIR block
    // (updated on mid-block splits, looked up via `plan.src_pos[pred_bb]`).
    let mut bb_exit: Vec<usize> = (0..ctx.air.blocks.len()).collect();

    // Main instruction lowering pass.
    for &dx_bi in &plan.layout {
        let orig_ab = bb_map[dx_bi]?;
        let mut ab = orig_ab;
        for &ii in &dx_blocks[dx_bi].body {
            if !plan.live[ii as usize] {
                continue;
            }
            let inst = &dx_insts[ii as usize];
            let mapped = match &inst.op {
                DxOp::Bin(op, a, b_) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let aa = ctx.val_of(*a)?;
                    let bb = ctx.val_of(*b_)?;
                    let aop = match op {
                        Bin::Add => BinOp::Add,
                        Bin::Sub => BinOp::Sub,
                        Bin::Mul => BinOp::Mul,
                        Bin::UDiv => BinOp::UDiv,
                        Bin::SDiv => BinOp::SDiv,
                        Bin::URem => BinOp::URem,
                        Bin::Shl => BinOp::Shl,
                        Bin::LShr => BinOp::LShr,
                        Bin::AShr => BinOp::AShr,
                        Bin::And => BinOp::And,
                        Bin::Or => BinOp::Or,
                        Bin::Xor => BinOp::Xor,
                    };
                    let fm = if matches!(dx_types[inst.ty.0 as usize], DxTypeDef::Float | DxTypeDef::Half) {
                        ctx.fast_math
                    } else {
                        0
                    };
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Bin { op: aop, a: aa, b: bb, fast_math: fm }))
                }
                DxOp::Cast(op, v) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let av = ctx.val_of(*v)?;
                    let aop = match op {
                        Cast::Trunc => CastOp::Trunc,
                        Cast::ZExt => CastOp::ZExt,
                        Cast::SExt => CastOp::SExt,
                        Cast::FpToUi => CastOp::FpToUi,
                        Cast::FpToSi => CastOp::FpToSi,
                        Cast::UiToFp => CastOp::UiToFp,
                        Cast::SiToFp => CastOp::SiToFp,
                        Cast::FpTrunc => CastOp::FpTrunc,
                        Cast::FpExt => CastOp::FpExt,
                        Cast::Bitcast => CastOp::Bitcast,
                    };
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Cast { op: aop, v: av }))
                }
                DxOp::Cmp(pred, a, b_) => {
                    let aa = ctx.val_of(*a)?;
                    let bb = ctx.val_of(*b_)?;
                    MappedVal::Val(ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: *pred, a: aa, b: bb }))
                }
                DxOp::Select(c, t, f) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let cc = ctx.val_of(*c)?;
                    let tt = ctx.val_of(*t)?;
                    let ff = ctx.val_of(*f)?;
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Select { cond: cc, t: tt, f: ff }))
                }
                DxOp::Extract(agg, idx) => match *agg {
                    DxV::Inst(ai) => {
                        let mapped_agg = ctx.inst_map[ai as usize].clone()?;
                        match mapped_agg {
                            MappedVal::Fields(fields) => MappedVal::Val(*fields.get(*idx as usize)?),
                            MappedVal::UserDataRow { row_const, row_val, kind } => {
                                let (ety, elem_bytes, align, step) = match kind {
                                    CbufKind::I32 => (ctx.i32_ty, 4u64, 2u8, 4u32),
                                    CbufKind::F32 => (ctx.f32_ty, 4u64, 2u8, 4u32),
                                    CbufKind::I16 => (ctx.i16_ty, 2u64, 1u8, 8u32),
                                    CbufKind::F16 => (ctx.f16_ty, 2u64, 1u8, 8u32),
                                };
                                if *idx >= step {
                                    return None;
                                }
                                let pty = match kind {
                                    CbufKind::I32 => ctx.i32_p2,
                                    CbufKind::F32 => ctx.air.ptr(ctx.f32_ty, 2),
                                    CbufKind::I16 => ctx.i16_p2,
                                    CbufKind::F16 => ctx.f16_p2,
                                };
                                let base_p = ctx.top_ab_cbuf_ptr(kind)?;
                                let val = if let Some(r) = row_const {
                                    let el_idx = r.checked_mul(step)?.checked_add(*idx)?;
                                    let byte_end = (u64::from(el_idx) + 1) * elem_bytes;
                                    let in_ud = byte_end <= u64::from(ctx.user_data_dwords) * 4;
                                    if in_ud && let Some(&v) = ctx.userdata_cache.get(&(kind, el_idx)) {
                                        v
                                    } else {
                                        let target_ab = if in_ud { ctx.entry_ab } else { ab };
                                        let ptr = if el_idx == 0 {
                                            base_p
                                        } else {
                                            let off = ctx.air.c_i64(i64::from(el_idx));
                                            ctx.air.emit(
                                                target_ab,
                                                pty,
                                                AirOp::Gep { inbounds: true, pointee: ety, ptr: base_p, indices: vec![off] },
                                            )
                                        };
                                        let loaded = ctx.air.emit(
                                            target_ab,
                                            ety,
                                            AirOp::Load { ptr, align_log2: align, volatile: false },
                                        );
                                        if in_ud {
                                            ctx.userdata_cache.insert((kind, el_idx), loaded);
                                        }
                                        loaded
                                    }
                                } else {
                                    let c_step = ctx.air.c_i32(step as i32);
                                    let el_base = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Mul, a: row_val, b: c_step, fast_math: 0 });
                                    let el = if *idx == 0 {
                                        el_base
                                    } else {
                                        let ck = ctx.air.c_i32(*idx as i32);
                                        ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Add, a: el_base, b: ck, fast_math: 0 })
                                    };
                                    let el64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: el });
                                    let gep = ctx.air.emit(ab, pty, AirOp::Gep { inbounds: false, pointee: ety, ptr: base_p, indices: vec![el64] });
                                    ctx.air.emit(ab, ety, AirOp::Load { ptr: gep, align_log2: align, volatile: false })
                                };
                                MappedVal::Val(val)
                            }
                            MappedVal::Val(av) => {
                                let aty = ctx.ty_map[inst.ty.0 as usize]?;
                                MappedVal::Val(ctx.air.emit(ab, aty, AirOp::ExtractValue { agg: av, idx: *idx }))
                            }
                            MappedVal::Handle(_) | MappedVal::RayQuery { .. } => return None,
                        }
                    }
                    _ => return None,
                },
                DxOp::Gep(pointee, ptr, idxs) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let pty = ctx.ty_map[pointee.0 as usize]?;
                    let ap = ctx.val_of(*ptr)?;
                    let mut aidxs = Vec::with_capacity(idxs.len());
                    for &ix in idxs {
                        aidxs.push(ctx.val_of(ix)?);
                    }
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Gep { inbounds: false, pointee: pty, ptr: ap, indices: aidxs }))
                }
                DxOp::Load(ptr) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let ap = ctx.val_of(*ptr)?;
                    let align = ctx.natural_align_log2(inst.ty);
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Load { ptr: ap, align_log2: align, volatile: false }))
                }
                DxOp::Store(ptr, v) => {
                    let ap = ctx.val_of(*ptr)?;
                    let av = ctx.val_of(*v)?;
                    let align = match *v {
                        DxV::Inst(vi) => ctx.natural_align_log2(dx_insts[vi as usize].ty),
                        DxV::Const(ci) => ctx.natural_align_log2(dx_consts[ci as usize].0),
                        _ => 2,
                    };
                    MappedVal::Val(ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: ap, val: av, align_log2: align, volatile: false }))
                }
                DxOp::AtomicRmw(rmw, ptr, v) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let ap = ctx.val_of(*ptr)?;
                    let av = ctx.val_of(*v)?;
                    let aop = match rmw {
                        Rmw::Xchg => RmwOp::Xchg,
                        Rmw::Add => RmwOp::Add,
                        Rmw::Sub => RmwOp::Sub,
                        Rmw::And => RmwOp::And,
                        Rmw::Or => RmwOp::Or,
                        Rmw::Xor => RmwOp::Xor,
                        Rmw::Max => RmwOp::Max,
                        Rmw::Min => RmwOp::Min,
                        Rmw::UMax => RmwOp::UMax,
                        Rmw::UMin => RmwOp::UMin,
                    };
                    MappedVal::Val(ctx.air.emit(
                        ab,
                        aty,
                        AirOp::AtomicRmw { op: aop, ptr: ap, val: av, ordering: 6, scope: 1 },
                    ))
                }
                DxOp::CmpXchg(ptr, cmp, new) => {
                    let aty = ctx.air.anon_struct(vec![ctx.i32_ty, ctx.i1_ty]);
                    let ap = ctx.val_of(*ptr)?;
                    let ac = ctx.val_of(*cmp)?;
                    let an = ctx.val_of(*new)?;
                    MappedVal::Val(ctx.air.emit(
                        ab,
                        aty,
                        AirOp::CmpXchg { ptr: ap, cmp: ac, new: an, succ_order: 6, fail_order: 6, scope: 1 },
                    ))
                }
                DxOp::Call(fi, args) => {
                    let fname = dx_funcs[*fi as usize].name.as_str();
                    let opcode = ctx.const_u32(*args.first()?)?;
                    if let Some(res) = ctx.lower_wave_op(ab, fname, opcode, args) {
                        res
                    } else if let Some(res) = ctx.lower_gfx_op(&mut ab, fname, opcode, args) {
                        res
                    } else if let Some(res) = ctx.lower_rt_op(&mut ab, fname, opcode, args) {
                        res
                    } else {
                        match (fname, opcode) {
                            ("dx.op.createHandleFromBinding", 217) => {
                                let (kind, reg, space) = ctx.parse_bind_const(*args.get(1)?)?;
                                let idx_v = ctx.const_u32(*args.get(2)?)?;
                                if idx_v != reg && idx_v != 0 {
                                    return None;
                                }
                                if kind == 3 && space == crate::emit::SAMPLER_SPACE {
                                    MappedVal::Handle(Handle::StaticSampler { reg })
                                } else {
                                    let rk = match kind {
                                        0 => RootKind::Srv,
                                        1 => RootKind::Uav,
                                        2 => RootKind::Cbv,
                                        _ => return None,
                                    };
                                    if rk == RootKind::Cbv && space == 0 && reg == 0 {
                                        MappedVal::Handle(Handle::UserData)
                                    } else if let Some(&byte_offset) = ctx.root_ptrs.get(&(rk, space, reg)) {
                                        MappedVal::Handle(Handle::RootBuf { byte_offset })
                                    } else {
                                        return None;
                                    }
                                }
                            }
                            ("dx.op.createHandleFromHeap", 218) => {
                                let is_sampler = ctx.const_u32(*args.get(2)?)? != 0;
                                let idx = ctx.val_of(*args.get(1)?)?;
                                if is_sampler {
                                    MappedVal::Handle(Handle::HeapSampler { def_ab: ab, idx })
                                } else {
                                    MappedVal::Handle(Handle::Heap { def_ab: ab, idx, kind: 0, uav: false, stride: 0 })
                                }
                            }
                            ("dx.op.annotateHandle", 216) => {
                                let mut h = ctx.handle_of(*args.get(1)?)?;
                                if let Handle::Heap { ref mut kind, ref mut uav, ref mut stride, .. } = h {
                                    let (k, u, s) = ctx.parse_res_props(*args.get(2)?)?;
                                    *kind = k;
                                    *uav = u;
                                    *stride = s;
                                }
                                MappedVal::Handle(h)
                            }
                            ("dx.op.threadIdInGroup.i32", 95) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                let comp = ctx.val_of(*args.get(1)?)?;
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::ExtractElement { vec: ctx.arg_lid?, idx: comp }))
                            }
                            ("dx.op.groupId.i32", 94) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                let comp = ctx.val_of(*args.get(1)?)?;
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::ExtractElement { vec: ctx.arg_tg_id?, idx: comp }))
                            }
                            ("dx.op.threadId.i32", 93) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                let comp_i = ctx.const_u32(*args.get(1)?)? as usize;
                                if comp_i >= 3 {
                                    return None;
                                }
                                let comp = ctx.air.c_i32(comp_i as i32);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::ExtractElement { vec: ctx.arg_gid?, idx: comp }))
                            }
                            ("dx.op.flattenedThreadIdInGroup.i32", 96) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                MappedVal::Val(ctx.arg_tid_in_tg?)
                            }
                            (n, 59) if n.starts_with("dx.op.cbufferLoadLegacy.") => {
                                if !matches!(ctx.handle_of(*args.get(1)?), Some(Handle::UserData)) {
                                    return None;
                                }
                                let kind = match n {
                                    "dx.op.cbufferLoadLegacy.i32" => CbufKind::I32,
                                    "dx.op.cbufferLoadLegacy.f32" => CbufKind::F32,
                                    "dx.op.cbufferLoadLegacy.i16" => CbufKind::I16,
                                    "dx.op.cbufferLoadLegacy.f16" => CbufKind::F16,
                                    _ => return None,
                                };
                                let row_const = ctx.const_u32(*args.get(2)?);
                                let row_val = ctx.val_of(*args.get(2)?)?;
                                MappedVal::UserDataRow { row_const, row_val, kind }
                            }
                            (n, 139) if n.starts_with("dx.op.rawBufferLoad.") => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                    return None;
                                }
                                let (elem_ty, elem_p1, elem_bytes, elem_align) = match n {
                                    "dx.op.rawBufferLoad.i32" => (ctx.i32_ty, ctx.i32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferLoad.f32" => (ctx.f32_ty, ctx.f32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferLoad.i16" => (ctx.i16_ty, ctx.i16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferLoad.f16" => (ctx.f16_ty, ctx.f16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferLoad.i64" => (ctx.i64_ty, ctx.i64_p1, 8i64, 3u8),
                                    _ => return None,
                                };
                                let dxil_al = args.get(5).and_then(|&v| ctx.const_u32(v)).filter(|&a| a.is_power_of_two());
                                let base_al = dxil_al.map_or(elem_align, |a| a.trailing_zeros().min(4) as u8);
                                let idx = ctx.val_of(*args.get(2)?)?;
                                let idx64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx });
                                let base64 = if ctx.is_undef(*args.get(3)?) {
                                    idx64
                                } else if let Handle::Heap { kind: 12, stride, .. } = h
                                    && stride > 0
                                {
                                    let eo = ctx.val_of(*args.get(3)?)?;
                                    let eo64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: eo });
                                    let st64 = ctx.air.c_i64(i64::from(stride));
                                    let mul = ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Mul, a: idx64, b: st64, fast_math: 0 });
                                    ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: mul, b: eo64, fast_math: 0 })
                                } else {
                                    return None;
                                };
                                let mask = ctx.const_u32(*args.get(4)?)? as u8;
                                let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                let mut fields = Vec::with_capacity(5);
                                if buf_bounds.is_none()
                                    && let Some((start, count)) = contiguous_mask_run(mask)
                                    && (count as i64) * elem_bytes <= 16
                                {
                                    let vec_ty = ctx.air.vec(count as u32, elem_ty);
                                    let vec_p1 = ctx.air.ptr(vec_ty, 1);
                                    let off = if start == 0 {
                                        base64
                                    } else {
                                        let ck = ctx.air.c_i64((start as i64) * elem_bytes);
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: base64, b: ck, fast_math: 0 })
                                    };
                                    let vec_al = if start == 0 {
                                        base_al
                                    } else {
                                        base_al.min(((start as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                    };
                                    let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                        ptr_b
                                    } else {
                                        ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                    };
                                    let p_vec = ctx.air.emit(ab, vec_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                    let loaded_vec = ctx.air.emit(ab, vec_ty, AirOp::Load { ptr: p_vec, align_log2: vec_al, volatile: false });
                                    for k in 0..4usize {
                                        if k >= start && k < start + count {
                                            let lane = ctx.air.c_i32((k - start) as i32);
                                            fields.push(ctx.air.emit(ab, elem_ty, AirOp::ExtractElement { vec: loaded_vec, idx: lane }));
                                        } else {
                                            fields.push(ctx.air.c_undef(elem_ty));
                                        }
                                    }
                                } else {
                                    for k in 0..4usize {
                                        if (mask & (1 << k)) == 0 {
                                            fields.push(ctx.air.c_undef(elem_ty));
                                            continue;
                                        }
                                        let off = if k == 0 {
                                            base64
                                        } else {
                                            let ck = ctx.air.c_i64((k as i64) * elem_bytes);
                                            ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: base64, b: ck, fast_math: 0 })
                                        };
                                        let lane_al = if k == 0 {
                                            base_al
                                        } else {
                                            base_al.min(((k as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                        };
                                        let val = if let Some((sz, ptr_ok)) = buf_bounds {
                                            let cond = ctx.emit_buf_in_bounds(ab, off, elem_bytes, sz, ptr_ok);
                                            let ok_ab = ctx.air.add_block_after(ab);
                                            let cont_ab = ctx.air.add_block_after(ab);
                                            ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                            let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                                ptr_b
                                            } else {
                                                ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                            };
                                            let p_el = ctx.air.emit(ok_ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                            let loaded = ctx.air.emit(ok_ab, elem_ty, AirOp::Load { ptr: p_el, align_log2: lane_al, volatile: false });
                                            ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                            let zero = match n {
                                                "dx.op.rawBufferLoad.f32" => ctx.air.c_f32(0),
                                                "dx.op.rawBufferLoad.f16" => ctx.air.c_f16(0),
                                                "dx.op.rawBufferLoad.i64" => ctx.air.c_i64(0),
                                                "dx.op.rawBufferLoad.i16" => ctx.air.c_i16(0),
                                                _ => ctx.air.c_i32(0),
                                            };
                                            let phi = ctx.air.emit(cont_ab, elem_ty, AirOp::Phi(vec![(loaded, ok_ab), (zero, ab)]));
                                            ab = cont_ab;
                                            phi
                                        } else {
                                            let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                                ptr_b
                                            } else {
                                                ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                            };
                                            let p_el = ctx.air.emit(ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                            ctx.air.emit(ab, elem_ty, AirOp::Load { ptr: p_el, align_log2: lane_al, volatile: false })
                                        };
                                        fields.push(val);
                                    }
                                }
                                fields.push(ctx.air.c_i32(0));
                                MappedVal::Fields(fields)
                            }
                            (n, 140) if n.starts_with("dx.op.rawBufferStore.") => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                    return None;
                                }
                                let (elem_ty, elem_p1, elem_bytes, elem_align) = match n {
                                    "dx.op.rawBufferStore.i32" => (ctx.i32_ty, ctx.i32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferStore.f32" => (ctx.f32_ty, ctx.f32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferStore.i16" => (ctx.i16_ty, ctx.i16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferStore.f16" => (ctx.f16_ty, ctx.f16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferStore.i64" => (ctx.i64_ty, ctx.i64_p1, 8i64, 3u8),
                                    _ => return None,
                                };
                                let dxil_al = args.get(9).and_then(|&v| ctx.const_u32(v)).filter(|&a| a.is_power_of_two());
                                let base_al = dxil_al.map_or(elem_align, |a| a.trailing_zeros().min(4) as u8);
                                let idx = ctx.val_of(*args.get(2)?)?;
                                let idx64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx });
                                let base64 = if ctx.is_undef(*args.get(3)?) {
                                    idx64
                                } else if let Handle::Heap { kind: 12, stride, .. } = h
                                    && stride > 0
                                {
                                    let eo = ctx.val_of(*args.get(3)?)?;
                                    let eo64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: eo });
                                    let st64 = ctx.air.c_i64(i64::from(stride));
                                    let mul = ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Mul, a: idx64, b: st64, fast_math: 0 });
                                    ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: mul, b: eo64, fast_math: 0 })
                                } else {
                                    return None;
                                };
                                let mask = ctx.const_u32(*args.get(8)?)? as u8;
                                let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                if buf_bounds.is_none()
                                    && let Some((start, count)) = contiguous_mask_run(mask)
                                    && (count as i64) * elem_bytes <= 16
                                {
                                    let vec_ty = ctx.air.vec(count as u32, elem_ty);
                                    let vec_p1 = ctx.air.ptr(vec_ty, 1);
                                    let mut vec_v = ctx.air.c_undef(vec_ty);
                                    for j in 0..count {
                                        let v = ctx.val_of(*args.get(4 + start + j)?)?;
                                        let lane = ctx.air.c_i32(j as i32);
                                        vec_v = ctx.air.emit(ab, vec_ty, AirOp::InsertElement { vec: vec_v, elt: v, idx: lane });
                                    }
                                    let off = if start == 0 {
                                        base64
                                    } else {
                                        let ck = ctx.air.c_i64((start as i64) * elem_bytes);
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: base64, b: ck, fast_math: 0 })
                                    };
                                    let vec_al = if start == 0 {
                                        base_al
                                    } else {
                                        base_al.min(((start as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                    };
                                    let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                        ptr_b
                                    } else {
                                        ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                    };
                                    let p_vec = ctx.air.emit(ab, vec_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: p_vec, val: vec_v, align_log2: vec_al, volatile: false });
                                } else {
                                    for k in 0..4usize {
                                        if (mask & (1 << k)) == 0 {
                                            continue;
                                        }
                                        let v = ctx.val_of(*args.get(4 + k)?)?;
                                        let off = if k == 0 {
                                            base64
                                        } else {
                                            let ck = ctx.air.c_i64((k as i64) * elem_bytes);
                                            ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: base64, b: ck, fast_math: 0 })
                                        };
                                        let lane_al = if k == 0 {
                                            base_al
                                        } else {
                                            base_al.min(((k as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                        };
                                        if let Some((sz, ptr_ok)) = buf_bounds {
                                            let cond = ctx.emit_buf_in_bounds(ab, off, elem_bytes, sz, ptr_ok);
                                            let ok_ab = ctx.air.add_block_after(ab);
                                            let cont_ab = ctx.air.add_block_after(ab);
                                            ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                            let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                                ptr_b
                                            } else {
                                                ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                            };
                                            let p_el = ctx.air.emit(ok_ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                            ctx.air.emit(ok_ab, ctx.void_ty, AirOp::Store { ptr: p_el, val: v, align_log2: lane_al, volatile: false });
                                            ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                            ab = cont_ab;
                                        } else {
                                            let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                                ptr_b
                                            } else {
                                                ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                            };
                                            let p_el = ctx.air.emit(ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                            ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: p_el, val: v, align_log2: lane_al, volatile: false });
                                        }
                                    }
                                }
                                MappedVal::Val(ctx.air.c_i32(0))
                            }
                            ("dx.op.atomicBinOp.i32", 78) => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if matches!(h, Handle::Heap { kind: 2 | 4 | 7 | 10, uav: true, .. }) {
                                    ctx.lower_tex_atomic_binop_i32(ab, h, args)?
                                } else {
                                    if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11, .. }) {
                                        return None;
                                    }
                                    let atom_op = ctx.const_u32(*args.get(2)?)?;
                                    if !ctx.is_undef(*args.get(4)?) {
                                        return None;
                                    }
                                    let air_name = match atom_op {
                                        0 => "air.atomic.global.add.s.i32",
                                        1 => "air.atomic.global.and.s.i32",
                                        2 => "air.atomic.global.or.s.i32",
                                        3 => "air.atomic.global.xor.s.i32",
                                        4 => "air.atomic.global.min.s.i32",
                                        5 => "air.atomic.global.max.s.i32",
                                        6 => "air.atomic.global.min.u.i32",
                                        7 => "air.atomic.global.max.u.i32",
                                        8 => "air.atomic.global.xchg.i32",
                                        _ => return None,
                                    };
                                    let byte_off = ctx.val_of(*args.get(3)?)?;
                                    let val = ctx.val_of(*args.get(6)?)?;
                                    let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                    let off64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off });
                                    let c0 = ctx.air.c_i32(0);
                                    let c2 = ctx.air.c_i32(2);
                                    let t = ctx.air.c_i1(true);
                                    let fn_id = ctx.air.declare_fn(air_name, ctx.i32_ty, vec![ctx.i32_p1, ctx.i32_ty, ctx.i32_ty, ctx.i32_ty, ctx.i1_ty], 6);
                                    if let Some((sz, ptr_ok)) = buf_bounds {
                                        let cond = ctx.emit_buf_in_bounds(ab, off64, 4, sz, ptr_ok);
                                        let ok_ab = ctx.air.add_block_after(ab);
                                        let cont_ab = ctx.air.add_block_after(ab);
                                        ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                        let p_i8 = ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ok_ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        let old = ctx.air.emit(ok_ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, val, c0, c2, t] });
                                        ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                        let phi = ctx.air.emit(cont_ab, ctx.i32_ty, AirOp::Phi(vec![(old, ok_ab), (c0, ab)]));
                                        ab = cont_ab;
                                        MappedVal::Val(phi)
                                    } else {
                                        let p_i8 = ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, val, c0, c2, t] }))
                                    }
                                }
                            }
                            ("dx.op.atomicBinOp.i64", 78) => {
                                // Apple GPUs support void (non-fetch) 64-bit unsigned min/max only.
                                if has_uses[ii as usize] {
                                    return None;
                                }
                                let atom_op = ctx.const_u32(*args.get(2)?)?;
                                if !matches!(atom_op, 6 | 7) {
                                    return None;
                                }
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if matches!(h, Handle::Heap { kind: 2 | 4 | 7, uav: true, .. }) {
                                    ctx.lower_tex_atomic_u64(ab, h, atom_op, args)?;
                                    MappedVal::Val(ctx.air.c_i64(0))
                                } else {
                                    if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11, .. }) {
                                        return None;
                                    }
                                    if !ctx.is_undef(*args.get(4)?) {
                                        return None;
                                    }
                                    let air_name = if atom_op == 6 {
                                        "air.atomic.global.min.u.i64"
                                    } else {
                                        "air.atomic.global.max.u.i64"
                                    };
                                    let byte_off = ctx.val_of(*args.get(3)?)?;
                                    let val = ctx.val_of(*args.get(6)?)?;
                                    let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                    let off64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off });
                                    let c0 = ctx.air.c_i32(0);
                                    let c2 = ctx.air.c_i32(2);
                                    let t = ctx.air.c_i1(true);
                                    let fn_id = ctx.air.declare_fn(
                                        air_name,
                                        ctx.void_ty,
                                        vec![ctx.i64_p1, ctx.i64_ty, ctx.i32_ty, ctx.i32_ty, ctx.i1_ty],
                                        6,
                                    );
                                    if let Some((sz, ptr_ok)) = buf_bounds {
                                        let cond = ctx.emit_buf_in_bounds(ab, off64, 8, sz, ptr_ok);
                                        let ok_ab = ctx.air.add_block_after(ab);
                                        let cont_ab = ctx.air.add_block_after(ab);
                                        ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                        let p_i8 = ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i64 = ctx.air.emit(ok_ab, ctx.i64_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ok_ab, ctx.void_ty, AirOp::Call { func: fn_id, args: vec![p_i64, val, c0, c2, t] });
                                        ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                        ab = cont_ab;
                                    } else {
                                        let p_i8 = ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i64 = ctx.air.emit(ab, ctx.i64_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: fn_id, args: vec![p_i64, val, c0, c2, t] });
                                    }
                                    MappedVal::Val(ctx.air.c_i64(0))
                                }
                            }
                            ("dx.op.atomicCompareExchange.i32", 79) => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if matches!(h, Handle::Heap { kind: 2 | 4 | 7 | 10, uav: true, .. }) {
                                    ctx.lower_tex_atomic_cas_i32(ab, h, args)?
                                } else {
                                    if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11, .. }) {
                                        return None;
                                    }
                                    if !ctx.is_undef(*args.get(3)?) {
                                        return None;
                                    }
                                    let byte_off = ctx.val_of(*args.get(2)?)?;
                                    let cmp_v = ctx.val_of(*args.get(5)?)?;
                                    let new_v = ctx.val_of(*args.get(6)?)?;
                                    let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                    let off64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off });
                                    let c1 = ctx.air.c_i32(1);
                                    let c0 = ctx.air.c_i32(0);
                                    let c2 = ctx.air.c_i32(2);
                                    let t = ctx.air.c_i1(true);
                                    let slot = ctx.air.emit_front(
                                        ctx.entry_ab,
                                        ctx.i32_p0,
                                        AirOp::Alloca { value_ty: ctx.i32_ty, size_ty: ctx.i32_ty, size: c1, align_log2: 2 },
                                    );
                                    let fn_id = ctx.air.declare_fn(
                                        "air.atomic.global.cmpxchg.weak.i32",
                                        ctx.i32_ty,
                                        vec![ctx.i32_p1, ctx.i32_p0, ctx.i32_ty, ctx.i32_ty, ctx.i32_ty, ctx.i32_ty, ctx.i1_ty],
                                        6,
                                    );
                                    if let Some((sz, ptr_ok)) = buf_bounds {
                                        let cond = ctx.emit_buf_in_bounds(ab, off64, 4, sz, ptr_ok);
                                        let ok_ab = ctx.air.add_block_after(ab);
                                        let cont_ab = ctx.air.add_block_after(ab);
                                        ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                        let p_i8 = ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ok_ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ok_ab, ctx.void_ty, AirOp::Store { ptr: slot, val: cmp_v, align_log2: 2, volatile: false });
                                        let _ = ctx.air.emit(ok_ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, slot, new_v, c0, c0, c2, t] });
                                        let old = ctx.air.emit(ok_ab, ctx.i32_ty, AirOp::Load { ptr: slot, align_log2: 2, volatile: false });
                                        ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                        let phi = ctx.air.emit(cont_ab, ctx.i32_ty, AirOp::Phi(vec![(old, ok_ab), (c0, ab)]));
                                        ab = cont_ab;
                                        MappedVal::Val(phi)
                                    } else {
                                        let p_i8 = ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: slot, val: cmp_v, align_log2: 2, volatile: false });
                                        let _ = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, slot, new_v, c0, c0, c2, t] });
                                        let old = ctx.air.emit(ab, ctx.i32_ty, AirOp::Load { ptr: slot, align_log2: 2, volatile: false });
                                        MappedVal::Val(old)
                                    }
                                }
                            }
                            ("dx.op.barrier", 80) => {
                                let mode = ctx.const_u32(*args.get(1)?)?;
                                let is_vs_ps = ctx.gfx.as_ref().is_some_and(|g| matches!(g.stage, StageKind::Vertex | StageKind::Fragment));
                                if is_vs_ps && (mode & 1) != 0 {
                                    return None;
                                }
                                let c0 = ctx.air.c_i32(0);
                                let c1 = ctx.air.c_i32(1);
                                let c2 = ctx.air.c_i32(2);
                                let c3 = ctx.air.c_i32(3);
                                let c4 = ctx.air.c_i32(4);
                                let c5 = ctx.air.c_i32(5);
                                let c7 = ctx.air.c_i32(7);
                                if (mode & 2) != 0 {
                                    let fence = ctx.air.declare_fn("air.atomic.fence", ctx.void_ty, vec![ctx.i32_ty, ctx.i32_ty, ctx.i32_ty], 2);
                                    let scope_flags = if is_vs_ps { c5 } else { c7 };
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: fence, args: vec![scope_flags, c4, c3] });
                                } else if (mode & 4) != 0 {
                                    let fence = ctx.air.declare_fn("air.atomic.fence", ctx.void_ty, vec![ctx.i32_ty, ctx.i32_ty, ctx.i32_ty], 2);
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: fence, args: vec![c5, c4, c3] });
                                }
                                if (mode & 1) != 0 {
                                    let wg = ctx.air.declare_fn("air.wg.barrier", ctx.void_ty, vec![ctx.i32_ty, ctx.i32_ty], 2);
                                    let mem_flags = if (mode & 8) != 0 { c2 } else { c0 };
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: wg, args: vec![mem_flags, c1] });
                                }
                                MappedVal::Val(c0)
                            }
                            ("dx.op.textureLoad.f32", 66) => ctx.lower_texture_load(ab, false, args)?,
                            ("dx.op.textureLoad.i32", 66) => ctx.lower_texture_load(ab, true, args)?,
                            ("dx.op.textureStore.f32", 67) => ctx.lower_texture_store(ab, false, args)?,
                            ("dx.op.textureStore.i32", 67) => ctx.lower_texture_store(ab, true, args)?,
                            ("dx.op.bufferLoad.f32", 68) => ctx.lower_tbuf_load(ab, false, args)?,
                            ("dx.op.bufferLoad.i32", 68) => ctx.lower_tbuf_load(ab, true, args)?,
                            ("dx.op.bufferStore.f32", 69) => ctx.lower_tbuf_store(ab, false, args)?,
                            ("dx.op.bufferStore.i32", 69) => ctx.lower_tbuf_store(ab, true, args)?,
                            (_, 60..=65) if fname.ends_with(".f32") => ctx.lower_sample(ab, opcode, args)?,
                            ("dx.op.textureGather.f32", 73) => ctx.lower_gather(ab, args)?,
                            ("dx.op.getDimensions", 72) => ctx.lower_get_dimensions(ab, args)?,
                            ("dx.op.unary.f32", op) => {
                                let air_name = match op {
                                    6 => "air.fast_fabs.f32",
                                    7 => "air.fast_saturate.f32",
                                    12 => "air.fast_cos.f32",
                                    13 => "air.fast_sin.f32",
                                    21 => "air.fast_exp2.f32",
                                    22 => "air.fast_fract.f32",
                                    23 => "air.fast_log2.f32",
                                    24 => "air.fast_sqrt.f32",
                                    25 => "air.fast_rsqrt.f32",
                                    26 => "air.fast_rint.f32",
                                    27 => "air.fast_floor.f32",
                                    28 => "air.fast_ceil.f32",
                                    29 => "air.fast_trunc.f32",
                                    _ => return None,
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f32_ty, vec![ctx.f32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                            }
                            ("dx.op.unary.f16", op) => {
                                let air_name = match op {
                                    6 => "air.fast_fabs.f16",
                                    7 => "air.fast_saturate.f16",
                                    12 => "air.fast_cos.f16",
                                    13 => "air.fast_sin.f16",
                                    21 => "air.fast_exp2.f16",
                                    22 => "air.fast_fract.f16",
                                    23 => "air.fast_log2.f16",
                                    24 => "air.fast_sqrt.f16",
                                    25 => "air.fast_rsqrt.f16",
                                    26 => "air.fast_rint.f16",
                                    27 => "air.fast_floor.f16",
                                    28 => "air.fast_ceil.f16",
                                    29 => "air.fast_trunc.f16",
                                    _ => return None,
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f16_ty, vec![ctx.f16_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f16_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                            }
                            ("dx.op.binary.f32", op) => {
                                let air_name = match op {
                                    35 => "air.fast_fmax.f32",
                                    36 => "air.fast_fmin.f32",
                                    _ => return None,
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f32_ty, vec![ctx.f32_ty, ctx.f32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                            }
                            ("dx.op.binary.f16", op) => {
                                let air_name = match op {
                                    35 => "air.fast_fmax.f16",
                                    36 => "air.fast_fmin.f16",
                                    _ => return None,
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f16_ty, vec![ctx.f16_ty, ctx.f16_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f16_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                            }
                            ("dx.op.binary.i32", op) => {
                                let air_name = match op {
                                    37 => "llvm.smax.i32",
                                    38 => "llvm.smin.i32",
                                    39 => "llvm.umax.i32",
                                    40 => "llvm.umin.i32",
                                    _ => return None,
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.i32_ty, vec![ctx.i32_ty, ctx.i32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                            }
                            ("dx.op.tertiary.f32", 46) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let a2 = ctx.val_of(*args.get(3)?)?;
                                let fn_id = ctx.air.declare_fn("air.fma.f32", ctx.f32_ty, vec![ctx.f32_ty, ctx.f32_ty, ctx.f32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1, a2] }))
                            }
                            ("dx.op.tertiary.f16", 46) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let a2 = ctx.val_of(*args.get(3)?)?;
                                let fn_id = ctx.air.declare_fn("air.fma.f16", ctx.f16_ty, vec![ctx.f16_ty, ctx.f16_ty, ctx.f16_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f16_ty, AirOp::Call { func: fn_id, args: vec![a0, a1, a2] }))
                            }
                            ("dx.op.unary.i32", 30) | ("dx.op.unaryBits.i32", 30) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let fn_id = ctx.air.declare_fn("air.reverse_bits.i32", ctx.i32_ty, vec![ctx.i32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                            }
                            ("dx.op.unaryBits.i32", 31) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let fn_id = ctx.air.declare_fn("air.popcount.i32", ctx.i32_ty, vec![ctx.i32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                            }
                            ("dx.op.unaryBits.i32", 32) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let c0 = ctx.air.c_i32(0);
                                let cm1 = ctx.air.c_i32(-1);
                                let is_zero = ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: 32, a: a0, b: c0 });
                                let fn_id = ctx.air.declare_fn("air.ctz.i32", ctx.i32_ty, vec![ctx.i32_ty, ctx.i1_ty], 3);
                                let f = ctx.air.c_i1(false);
                                let ctz = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, f] });
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Select { cond: is_zero, t: cm1, f: ctz }))
                            }
                            ("dx.op.unaryBits.i32", 33) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let c0 = ctx.air.c_i32(0);
                                let c31 = ctx.air.c_i32(31);
                                let cm1 = ctx.air.c_i32(-1);
                                let is_zero = ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: 32, a: a0, b: c0 });
                                let fn_id = ctx.air.declare_fn("air.clz.i32", ctx.i32_ty, vec![ctx.i32_ty, ctx.i1_ty], 3);
                                let f = ctx.air.c_i1(false);
                                let clz = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, f] });
                                let pos = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Sub, a: c31, b: clz, fast_math: 0 });
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Select { cond: is_zero, t: cm1, f: pos }))
                            }
                            ("dx.op.legacyF32ToF16", 130) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let h = ctx.air.emit(ab, ctx.f16_ty, AirOp::Cast { op: CastOp::FpTrunc, v: a0 });
                                let b16 = ctx.air.emit(ab, ctx.i16_ty, AirOp::Cast { op: CastOp::Bitcast, v: h });
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Cast { op: CastOp::ZExt, v: b16 }))
                            }
                            ("dx.op.legacyF16ToF32", 131) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let b16 = ctx.air.emit(ab, ctx.i16_ty, AirOp::Cast { op: CastOp::Trunc, v: a0 });
                                let h = ctx.air.emit(ab, ctx.f16_ty, AirOp::Cast { op: CastOp::Bitcast, v: b16 });
                                MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Cast { op: CastOp::FpExt, v: h }))
                            }
                            _ => return None,
                        }
                    }
                }
                DxOp::Phi(_) => unreachable!("phis handled in pre-pass"),
            };
            ctx.inst_map[ii as usize] = Some(mapped);
        }

        let term = match plan.terms[dx_bi]? {
            DxTerm::Ret => {
                if let Some(rv) = ctx.build_gfx_ret(ab) {
                    AirTerm::RetVal(rv)
                } else {
                    AirTerm::Ret
                }
            }
            DxTerm::Br(t) => AirTerm::Br(plan.target_pos[t] as usize),
            DxTerm::CondBr(c, t, f) => {
                let cc = ctx.val_of(c)?;
                AirTerm::CondBr(cc, plan.target_pos[t] as usize, plan.target_pos[f] as usize)
            }
        };
        ctx.air.terminate(ab, term);
        bb_exit[orig_ab] = ab;
    }

    // Fill in PHI incoming lists using exiting AIR block IDs (post mid-block splits).
    for (dx_bi, ii, phi) in phi_nodes {
        let DxOp::Phi(incoming) = &dx_insts[ii as usize].op else { continue };
        let mut pairs = Vec::with_capacity(incoming.len());
        for &(v, pred_bb) in incoming.iter().filter(|&&(_, pb)| plan.edge_fast(pb, dx_bi)) {
            let av = ctx.val_of(v)?;
            pairs.push((av, bb_exit[plan.src_pos[pred_bb] as usize]));
        }
        ctx.air.set_phi_incoming(phi, pairs);
    }
    ctx.air.finalize_block_order();
    super::opt::optimise(&mut ctx.air, ctx.fast_math);

    if let Some(spec) = gfx_spec {
        if ctx.gfx.as_ref().is_some_and(|g| !g.mesh_pending.is_empty()) {
            // Incomplete mesh vertex output write (e.g. partial branch store); fall back safely.
            return None;
        }
        if bounds_check && spec.stage == StageKind::Fragment && ctx.air.blocks.len() > 700 {
            // Protect Apple 7/8 (`HAYT_METAL_BOUNDS=1`) from MTLCompilerService diamond-CFG crashes.
            return None;
        }
        let extra_json = ctx.gfx.as_ref().map_or_else(String::new, |g| g.extra_json.clone());
        ctx.finish_gfx_metadata(spec.early_depth);
        return Some((ctx.air.write(), extra_json));
    }

    // Compute kernel argument metadata containing only live system and AB arguments.
    let (lid_i, tg_i, gid_i, tid_i, top_i, res_i, smp_i, lane_i) = cs_arg_indices?;
    let i32_ty = ctx.i32_ty;
    let c0 = ctx.air.c_i32(0);
    let c1 = ctx.air.c_i32(1);
    let c2 = ctx.air.c_i32(2);
    let empty = ctx.air.md_node(vec![]);
    let mk_sys = |air: &mut AirModule, idx: u32, kind: &str, ty_name: &str, name: &str| {
        let c_idx = air.c_u32(idx);
        let v = air.md_val(i32_ty, c_idx);
        let s1 = air.md_str(kind);
        let s2 = air.md_str("air.arg_type_name");
        let s3 = air.md_str(ty_name);
        let s4 = air.md_str("air.arg_name");
        let s5 = air.md_str(name);
        air.md_node(vec![Some(v), Some(s1), Some(s2), Some(s3), Some(s4), Some(s5)])
    };
    let mk_ab = |air: &mut AirModule, idx: u32, loc: AirV, name: &str| {
        let c_idx = air.c_u32(idx);
        let vi = air.md_val(i32_ty, c_idx);
        let vl = air.md_val(i32_ty, loc);
        let v1 = air.md_val(i32_ty, c1);
        let v2 = air.md_val(i32_ty, c2);
        let s_ind = air.md_str("air.indirect_buffer");
        let s_loc = air.md_str("air.location_index");
        let s_rd = air.md_str("air.read");
        let s_as = air.md_str("air.address_space");
        let s_sti = air.md_str("air.struct_type_info");
        let s_atn = air.md_str("air.arg_type_name");
        let s_tn = air.md_str(name);
        let s_an = air.md_str("air.arg_name");
        let s_nm = air.md_str(name);
        air.md_node(vec![
            Some(vi), Some(s_ind), Some(s_loc), Some(vl), Some(v1), Some(s_rd),
            Some(s_as), Some(v2), Some(s_sti), Some(empty), Some(s_atn), Some(s_tn),
            Some(s_an), Some(s_nm),
        ])
    };
    let mut args_md = Vec::new();
    if let Some(i) = lid_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_position_in_threadgroup", "uint3", "lid"));
    }
    if let Some(i) = tg_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.threadgroup_position_in_grid", "uint3", "tg_id"));
    }
    if let Some(i) = gid_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_position_in_grid", "uint3", "gid"));
    }
    if let Some(i) = tid_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_index_in_threadgroup", "uint", "tid_in_tg"));
    }
    if let Some(i) = top_i {
        args_md.push(mk_ab(&mut ctx.air, i, c2, "struct.top_level_global_ab"));
    }
    if let Some(i) = res_i {
        args_md.push(mk_ab(&mut ctx.air, i, c0, "struct.res_desc_heap_ab"));
    }
    if let Some(i) = smp_i {
        args_md.push(mk_ab(&mut ctx.air, i, c1, "struct.smp_desc_heap_ab"));
    }
    if let Some(i) = lane_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_index_in_simdgroup", "uint", "lane_index"));
    }

    let extra_json = format!(
        ",\"state\":{{\"tg_size\":[{},{},{}]}},\"heaps\":{}",
        tg_size[0],
        tg_size[1],
        tg_size[2],
        usage.heap_mask()
    );
    ctx.air.finish_kernel_metadata(total_threads, args_md);
    Some((ctx.air.write(), extra_json))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term};

    #[test]
    fn lowers_tier1_compute_and_falls_back_on_unsupported() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let void_t = m.void();
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2_i8 = m.i8(2);
        let c1_i8 = m.i8(1);
        let f = m.bool(false);
        let c217 = m.i32(217);
        let c93 = m.i32(93);
        let c59 = m.i32(59);
        let c140 = m.i32(140);
        let c4 = m.i32(4);
        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(bb, mk_h, vec![c217, cb_bind, c0, f]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let cb = m.call(bb, cb_f, vec![c59, h_cb, c0]);
        let k = m.extract(bb, cb, 0);
        let sum = m.bin(bb, Bin::Add, tid, k);
        let iu = m.undef(i32t);
        let _ = m.call(bb, st_f, vec![c140, h_uav, tid, iu, sum, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        let bc = lower_compute_module(&m, [64, 1, 1], &slots).expect("should lower Tier-1 compute");
        assert_eq!(&bc[0..4], b"BC\xC0\xDE");

        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if std::path::Path::new(dis).exists() {
            let tmp = std::env::temp_dir().join("hayt-air-tier1-unit.bc");
            std::fs::write(&tmp, &bc).unwrap();
            let out = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "llvm-dis failed: {}", String::from_utf8_lossy(&out.stderr));
            let txt = String::from_utf8_lossy(&out.stdout);
            assert!(txt.contains("define void @main("));
            assert!(txt.contains("addrspace(2)"));
            assert!(txt.contains("addrspace(1)"));
        }

        // Unsupported intrinsic -> must return None cleanly.
        let mut bad = DxModule::default();
        let bi32 = bad.int(32);
        let bbb = bad.new_block();
        let rty = bad.func_ty(bi32, vec![bi32]);
        let rf = bad.function("dx.op.rayQuery_TraceRayInline", rty, Some(Attr::NoUnwind), false);
        let c179 = bad.i32(179);
        bad.call(bbb, rf, vec![c179]);
        bad.terminate(bbb, Term::Ret);
        assert!(lower_compute_module(&bad, [64, 1, 1], &[]).is_none());
    }

    #[test]
    fn lowers_tier2_wave_cmpxchg_f16_and_samplers() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let dims_t = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let void_t = m.void();
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let lane_ty = m.func_ty(i32t, vec![i32t]);
        let lane_f = m.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadNone), false);
        let pref_ty = m.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let pref_f = m.function("dx.op.wavePrefixOp.i32", pref_ty, Some(Attr::NoUnwind), false);
        let quad_ty = m.func_ty(i32t, vec![i32t, i32t, i8t]);
        let quad_f = m.function("dx.op.quadOp.i32", quad_ty, Some(Attr::NoUnwind), false);
        let sl_ty = m.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
        let gd_ty = m.func_ty(dims_t, vec![i32t, handle_t, i32t]);
        let gd_f = m.function("dx.op.getDimensions", gd_ty, Some(Attr::ReadOnly), false);
        let cas_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas_f = m.function("dx.op.atomicCompareExchange.i32", cas_ty, Some(Attr::NoUnwind), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c0_i8 = m.i8(0);
        let c1_i8 = m.i8(1);
        let c3_i8 = m.i8(3);
        let f = m.bool(false);
        let f0 = m.f32(0);
        let fhalf = m.f32(0.5f32.to_bits());
        let fu = m.undef(f32t);
        let iu = m.undef(i32t);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c62 = m.i32(62);
        let c72 = m.i32(72);
        let c79 = m.i32(79);
        let c111 = m.i32(111);
        let c121 = m.i32(121);
        let c123 = m.i32(123);
        let c140 = m.i32(140);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let smp_bind = m.aggregate(bind_t, &[c0, c0, c0, c3_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let h_smp = m.call(bb, mk_h, vec![c217, smp_bind, c0, f]);
        let h_tex_raw = m.call(bb, mk_hp, vec![c218, c0, f, f]);
        let c2 = m.i32(2);
        let p_tex = m.aggregate(props_t, &[c2, c0]);
        let h_tex = m.call(bb, ann, vec![c216, h_tex_raw, p_tex]);

        let lane = m.call(bb, lane_f, vec![c111]);
        let pref = m.call(bb, pref_f, vec![c121, lane, c0_i8, c1_i8]);
        let qx = m.call(bb, quad_f, vec![c123, pref, c0_i8]);
        let smp = m.call(bb, sl_f, vec![c62, h_tex, h_smp, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let r0 = m.extract(bb, smp, 0);
        let r0i = m.cast(bb, Cast::Bitcast, r0, i32t);
        let dims = m.call(bb, gd_f, vec![c72, h_tex, c0]);
        let w = m.extract(bb, dims, 0);
        let old = m.call(bb, cas_f, vec![c79, h_uav, c0, iu, iu, c0, w]);
        let sum0 = m.bin(bb, Bin::Add, qx, old);
        let sum = m.bin(bb, Bin::Add, sum0, r0i);
        let off = m.bin(bb, Bin::Mul, lane, c4);
        let _ = m.call(bb, st_f, vec![c140, h_uav, off, iu, sum, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::StaticSamplersTable { byte_offset: 8 },
        ];
        let bc = lower_compute_module(&m, [32, 1, 1], &slots).expect("should lower Tier-2 compute");
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if std::path::Path::new(dis).exists() {
            let tmp = std::env::temp_dir().join("hayt-air-tier2-unit.bc");
            std::fs::write(&tmp, &bc).unwrap();
            let out = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "llvm-dis failed: {}", String::from_utf8_lossy(&out.stderr));
            let txt = String::from_utf8_lossy(&out.stdout);
            assert!(txt.contains("air.thread_index_in_simdgroup"));
            assert!(txt.contains("air.simd_prefix_exclusive_sum.u.i32"));
            assert!(txt.contains("air.quad_shuffle_xor.u.i32"));
            assert!(txt.contains("air.sample_texture_2d.v4f32"));
            assert!(
                txt.contains("<2 x i32> zeroinitializer"),
                "sample_texture_2d should pass zeroinitializer offset:\n{txt}"
            );
            assert!(
                txt.contains("convergent nounwind memory(argmem: read)"),
                "sample_texture_2d should carry convergent nounwind memory(argmem: read):\n{txt}"
            );
            assert!(txt.contains("air.is_null_texture_2d"));
            assert!(txt.contains("air.atomic.global.cmpxchg.weak.i32"));
        }
    }

    /// Writes direct-AIR `MTLB` v2.8 fixture metallibs to `HAYT_AIR_DUMP_DIR`
    /// for live Apple Silicon GPU parity verification (`tools/tests/air-direct.sh`).
    #[test]
    #[ignore]
    fn air_direct_dump_fixture() {
        let dir = std::path::PathBuf::from(
            std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"),
        );
        std::fs::create_dir_all(&dir).unwrap();

        // Kernel 1: reads user_data[0] (K), computes out[tid] = (tid * 3 + K) ^ 0x5A, writes root UAV 0.
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let void_t = m.void();
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c3 = m.i32(3);
        let c4 = m.i32(4);
        let c5a = m.i32(0x5a);
        let c2_i8 = m.i8(2);
        let c1_i8 = m.i8(1);
        let f = m.bool(false);
        let c217 = m.i32(217);
        let c93 = m.i32(93);
        let c59 = m.i32(59);
        let c140 = m.i32(140);
        let c1 = m.i32(1);
        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(bb, mk_h, vec![c217, cb_bind, c0, f]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let cb = m.call(bb, cb_f, vec![c59, h_cb, c0]);
        let k = m.extract(bb, cb, 0);
        let scaled = m.bin(bb, Bin::Mul, tid, c3);
        let added = m.bin(bb, Bin::Add, scaled, k);
        let mixed = m.bin(bb, Bin::Xor, added, c5a);
        let byte_off = m.bin(bb, Bin::Mul, tid, c4);
        let iu = m.undef(i32t);
        let _ = m.call(bb, st_f, vec![c140, h_uav, byte_off, iu, mixed, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        let bc = lower_compute_module(&m, [64, 1, 1], &slots).expect("lower fixture 1");
        let mtlb = super::super::metallib::build_mtlb(&bc, "main");
        let hair = super::super::metallib::wrap_hair("main", [64, 1, 1], &mtlb);
        std::fs::write(dir.join("alu_root_uav.metallib"), &mtlb).unwrap();
        std::fs::write(dir.join("alu_root_uav.hair"), &hair).unwrap();

        // Kernel 2: FirstbitLo (32) + FirstbitHi (33) + barrier + distinct root SRV t0 / UAV u0.
        let mut m2 = DxModule::default();
        let i32t = m2.int(32);
        let i8t = m2.int(8);
        let i1t = m2.int(1);
        let bind_t = m2.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m2.ptr(i8t);
        let handle_t = m2.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_i32 = m2.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = m2.void();
        let bb = m2.new_block();
        let mk_h_ty = m2.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m2.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m2.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m2.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ld_ty = m2.func_ty(res_ret_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m2.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let ub_ty = m2.func_ty(i32t, vec![i32t, i32t]);
        let ub_f = m2.function("dx.op.unaryBits.i32", ub_ty, Some(Attr::ReadNone), false);
        let st_ty = m2.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m2.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let bar_ty = m2.func_ty(void_t, vec![i32t, i32t]);
        let bar_f = m2.function("dx.op.barrier", bar_ty, Some(Attr::NoUnwind), false);

        let c0 = m2.i32(0);
        let c1 = m2.i32(1);
        let c4 = m2.i32(4);
        let c8 = m2.i32(8);
        let c32 = m2.i32(32);
        let c33 = m2.i32(33);
        let c80 = m2.i32(80);
        let c93 = m2.i32(93);
        let c139 = m2.i32(139);
        let c140 = m2.i32(140);
        let c217 = m2.i32(217);
        let c0_i8 = m2.i8(0);
        let c1_i8 = m2.i8(1);
        let c3_i8 = m2.i8(3);
        let f = m2.bool(false);
        let iu = m2.undef(i32t);
        let srv_bind = m2.aggregate(bind_t, &[c0, c0, c1, c0_i8]);
        let uav_bind = m2.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_srv = m2.call(bb, mk_h, vec![c217, srv_bind, c0, f]);
        let h_uav = m2.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m2.call(bb, tid_f, vec![c93, c0]);
        let in_off = m2.bin(bb, Bin::Mul, tid, c4);
        let ld = m2.call(bb, ld_f, vec![c139, h_srv, in_off, iu, c1_i8, c4]);
        let val = m2.extract(bb, ld, 0);
        let flo = m2.call(bb, ub_f, vec![c32, val]);
        let fhi = m2.call(bb, ub_f, vec![c33, val]);
        let _ = m2.call(bb, bar_f, vec![c80, c1]);
        let out_off = m2.bin(bb, Bin::Mul, tid, c8);
        let _ = m2.call(bb, st_f, vec![c140, h_uav, out_off, iu, flo, fhi, iu, iu, c3_i8, c4]);
        m2.terminate(bb, Term::Ret);
        let slots2 = vec![
            TopAbSlot::RootPtr { kind: RootKind::Srv, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 8 },
        ];
        let bc2 = lower_compute_module(&m2, [8, 1, 1], &slots2).expect("lower fixture 2");
        std::fs::write(dir.join("firstbit_check.metallib"), super::super::metallib::build_mtlb(&bc2, "main")).unwrap();

        // Kernel 3: Tier-2 wave ops (`waveGetLaneIndex`, `wavePrefixOp`, `quadOp` X) + `atomicCompareExchange.i32` + `f16` (`legacyF32ToF16`/`legacyF16ToF32`/`fma.f16`).
        let mut m3 = DxModule::default();
        let i32t = m3.int(32);
        let i8t = m3.int(8);
        let i1t = m3.int(1);
        let f32t = m3.float();
        let f16t = m3.half();
        let bind_t = m3.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m3.ptr(i8t);
        let handle_t = m3.named_struct("dx.types.Handle", vec![i8p]);
        let void_t = m3.void();
        let bb = m3.new_block();
        let mk_h_ty = m3.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m3.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let lane_ty = m3.func_ty(i32t, vec![i32t]);
        let lane_f = m3.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadNone), false);
        let pref_ty = m3.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let pref_f = m3.function("dx.op.wavePrefixOp.i32", pref_ty, Some(Attr::NoUnwind), false);
        let quad_ty = m3.func_ty(i32t, vec![i32t, i32t, i8t]);
        let quad_f = m3.function("dx.op.quadOp.i32", quad_ty, Some(Attr::NoUnwind), false);
        let cas_ty = m3.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas_f = m3.function("dx.op.atomicCompareExchange.i32", cas_ty, Some(Attr::NoUnwind), false);
        let f2h_ty = m3.func_ty(i32t, vec![i32t, f32t]);
        let f2h_f = m3.function("dx.op.legacyF32ToF16", f2h_ty, Some(Attr::ReadNone), false);
        let h2f_ty = m3.func_ty(f32t, vec![i32t, i32t]);
        let h2f_f = m3.function("dx.op.legacyF16ToF32", h2f_ty, Some(Attr::ReadNone), false);
        let fma16_ty = m3.func_ty(f16t, vec![i32t, f16t, f16t, f16t]);
        let fma16_f = m3.function("dx.op.tertiary.f16", fma16_ty, Some(Attr::ReadNone), false);
        let st_ty = m3.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m3.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m3.i32(0);
        let c1 = m3.i32(1);
        let c4 = m3.i32(4);
        let c16 = m3.i32(16);
        let c46 = m3.i32(46);
        let c79 = m3.i32(79);
        let c111 = m3.i32(111);
        let c121 = m3.i32(121);
        let c123 = m3.i32(123);
        let c130 = m3.i32(130);
        let c131 = m3.i32(131);
        let c140 = m3.i32(140);
        let c217 = m3.i32(217);
        let c0_i8 = m3.i8(0);
        let c1_i8 = m3.i8(1);
        let c15_i8 = m3.i8(15);
        let f = m3.bool(false);
        let iu = m3.undef(i32t);
        let uav_bind = m3.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m3.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let lane = m3.call(bb, lane_f, vec![c111]);
        let pref = m3.call(bb, pref_f, vec![c121, lane, c0_i8, c1_i8]);
        let qx = m3.call(bb, quad_f, vec![c123, lane, c0_i8]);
        // Lane 0 CASes offset 0 from 0 -> 777; others see 0 or 777. We store at offset 16 + lane*16.
        let f15 = m3.f32(1.5f32.to_bits());
        let f20 = m3.f32(2.0f32.to_bits());
        let f30 = m3.f32(3.0f32.to_bits());
        let one_f16 = m3.cast(bb, Cast::FpTrunc, f15, f16t);
        let two_f16 = m3.cast(bb, Cast::FpTrunc, f20, f16t);
        let three_f16 = m3.cast(bb, Cast::FpTrunc, f30, f16t);
        let hres = m3.call(bb, fma16_f, vec![c46, two_f16, three_f16, one_f16]); // 7.5
        let f32r = m3.cast(bb, Cast::FpExt, hres, f32t);
        let hbits = m3.call(bb, f2h_f, vec![c130, f32r]);
        let fback = m3.call(bb, h2f_f, vec![c131, hbits]);
        let iback = m3.cast(bb, Cast::FpToUi, fback, i32t); // 7
        let c_777 = m3.i32(777);
        let _old = m3.call(bb, cas_f, vec![c79, h_uav, c0, iu, iu, c0, c_777]);
        let l16 = m3.bin(bb, Bin::Mul, lane, c16);
        let out_off = m3.bin(bb, Bin::Add, c16, l16);
        let _ = m3.call(bb, st_f, vec![c140, h_uav, out_off, iu, lane, pref, qx, iback, c15_i8, c4]);
        m3.terminate(bb, Term::Ret);
        let slots3 = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc3 = lower_compute_module(&m3, [32, 1, 1], &slots3).expect("lower fixture 3 (wave+cas+f16)");
        std::fs::write(dir.join("tier2_wave_cas_f16.metallib"), super::super::metallib::build_mtlb(&bc3, "main")).unwrap();

        // Kernel 4: Tier-2 texture sampleLevel (heap sampler + static sampler table) + getDimensions (valid + null).
        let mut m4 = DxModule::default();
        let i32t = m4.int(32);
        let i8t = m4.int(8);
        let i1t = m4.int(1);
        let f32t = m4.float();
        let bind_t = m4.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m4.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m4.ptr(i8t);
        let handle_t = m4.named_struct("dx.types.Handle", vec![i8p]);
        let res_f32 = m4.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let dims_t = m4.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let void_t = m4.void();
        let bb = m4.new_block();
        let mk_h_ty = m4.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m4.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m4.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m4.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m4.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m4.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let sl_ty = m4.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m4.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
        let gd_ty = m4.func_ty(dims_t, vec![i32t, handle_t, i32t]);
        let gd_f = m4.function("dx.op.getDimensions", gd_ty, Some(Attr::ReadOnly), false);
        let st_ty = m4.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m4.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m4.i32(0);
        let c1 = m4.i32(1);
        let c2 = m4.i32(2);
        let c4 = m4.i32(4);
        let c16 = m4.i32(16);
        let c62 = m4.i32(62);
        let c72 = m4.i32(72);
        let c140 = m4.i32(140);
        let c216 = m4.i32(216);
        let c217 = m4.i32(217);
        let c218 = m4.i32(218);
        let c1_i8 = m4.i8(1);
        let c3_i8 = m4.i8(3);
        let c15_i8 = m4.i8(15);
        let f = m4.bool(false);
        let tr = m4.bool(true);
        let f0 = m4.f32(0);
        let fhalf = m4.f32(0.5f32.to_bits());
        let fu = m4.undef(f32t);
        let iu = m4.undef(i32t);

        let uav_bind = m4.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let smp_bind = m4.aggregate(bind_t, &[c0, c0, c0, c3_i8]);
        let h_uav = m4.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let h_st_smp = m4.call(bb, mk_h, vec![c217, smp_bind, c0, f]);
        let h_hp_smp = m4.call(bb, mk_hp, vec![c218, c0, tr, f]);
        let p_tex = m4.aggregate(props_t, &[c2, c0]);
        let h_t0_r = m4.call(bb, mk_hp, vec![c218, c0, f, f]);
        let h_t0 = m4.call(bb, ann, vec![c216, h_t0_r, p_tex]);
        let h_t1_r = m4.call(bb, mk_hp, vec![c218, c1, f, f]);
        let h_t1 = m4.call(bb, ann, vec![c216, h_t1_r, p_tex]);

        let s_st = m4.call(bb, sl_f, vec![c62, h_t0, h_st_smp, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let s_hp = m4.call(bb, sl_f, vec![c62, h_t0, h_hp_smp, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let e0 = m4.extract(bb, s_st, 0);
        let e1 = m4.extract(bb, s_hp, 1);
        let r0 = m4.cast(bb, Cast::Bitcast, e0, i32t);
        let r1 = m4.cast(bb, Cast::Bitcast, e1, i32t);
        let d0 = m4.call(bb, gd_f, vec![c72, h_t0, c0]);
        let d1 = m4.call(bb, gd_f, vec![c72, h_t1, c0]);
        let w0 = m4.extract(bb, d0, 0);
        let h0 = m4.extract(bb, d0, 1);
        let w1 = m4.extract(bb, d1, 0); // null texture -> 0
        let m0 = m4.extract(bb, d0, 3);
        let _ = m4.call(bb, st_f, vec![c140, h_uav, c0, iu, r0, r1, w0, h0, c15_i8, c4]);
        let _ = m4.call(bb, st_f, vec![c140, h_uav, c16, iu, w1, m0, iu, iu, c3_i8, c4]);
        m4.terminate(bb, Term::Ret);
        let slots4 = vec![
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::StaticSamplersTable { byte_offset: 8 },
        ];
        let bc4 = lower_compute_module(&m4, [1, 1, 1], &slots4).expect("lower fixture 4 (tex+smp+dims)");
        std::fs::write(dir.join("tier2_tex_smp_dims.metallib"), super::super::metallib::build_mtlb(&bc4, "main")).unwrap();

        // Kernel 5: heap buffer bounds check (in-bounds, OOB, null slot) + texture min_lod clamp (`Entry + 16`).
        let mut m5 = DxModule::default();
        let i32t = m5.int(32);
        let i8t = m5.int(8);
        let i1t = m5.int(1);
        let f32t = m5.float();
        let bind_t = m5.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m5.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m5.ptr(i8t);
        let handle_t = m5.named_struct("dx.types.Handle", vec![i8p]);
        let res_i32 = m5.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let res_f32 = m5.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let void_t = m5.void();
        let bb = m5.new_block();
        let mk_h_ty = m5.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m5.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m5.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m5.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m5.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m5.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ld_ty = m5.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m5.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let sl_ty = m5.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m5.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
        let st_ty = m5.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m5.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m5.i32(0);
        let c1 = m5.i32(1);
        let c2 = m5.i32(2);
        let c4 = m5.i32(4);
        let c8 = m5.i32(8);
        let c11 = m5.i32(11);
        let c62 = m5.i32(62);
        let c139 = m5.i32(139);
        let c140 = m5.i32(140);
        let c216 = m5.i32(216);
        let c217 = m5.i32(217);
        let c218 = m5.i32(218);
        let c1_i8 = m5.i8(1);
        let c15_i8 = m5.i8(15);
        let f = m5.bool(false);
        let tr = m5.bool(true);
        let f0 = m5.f32(0);
        let fhalf = m5.f32(0.5f32.to_bits());
        let fu = m5.undef(f32t);
        let iu = m5.undef(i32t);

        let uav_bind = m5.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m5.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let p_buf = m5.aggregate(props_t, &[c11, c0]);
        let p_tex = m5.aggregate(props_t, &[c2, c0]);
        let hb0_r = m5.call(bb, mk_hp, vec![c218, c0, f, f]);
        let hb0 = m5.call(bb, ann, vec![c216, hb0_r, p_buf]);
        let hb1_r = m5.call(bb, mk_hp, vec![c218, c1, f, f]);
        let hb1 = m5.call(bb, ann, vec![c216, hb1_r, p_buf]);
        let ht2_r = m5.call(bb, mk_hp, vec![c218, c2, f, f]);
        let ht2 = m5.call(bb, ann, vec![c216, ht2_r, p_tex]);
        let hs = m5.call(bb, mk_hp, vec![c218, c0, tr, f]);

        let in_b = m5.call(bb, ld_f, vec![c139, hb0, c0, iu, c1_i8, c4]);
        let oob = m5.call(bb, ld_f, vec![c139, hb0, c8, iu, c1_i8, c4]);
        let nul = m5.call(bb, ld_f, vec![c139, hb1, c0, iu, c1_i8, c4]);
        let smp = m5.call(bb, sl_f, vec![c62, ht2, hs, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let v_in = m5.extract(bb, in_b, 0);
        let v_oob = m5.extract(bb, oob, 0);
        let v_nul = m5.extract(bb, nul, 0);
        let v_lod_f = m5.extract(bb, smp, 0);
        let v_lod = m5.cast(bb, Cast::Bitcast, v_lod_f, i32t);
        let _ = m5.call(bb, st_f, vec![c140, h_uav, c0, iu, v_in, v_oob, v_nul, v_lod, c15_i8, c4]);
        m5.terminate(bb, Term::Ret);
        let slots5 = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc5 = lower_compute_module(&m5, [1, 1, 1], &slots5).expect("lower fixture 5 (bounds+minlod)");
        std::fs::write(dir.join("tier2_bounds_minlod.metallib"), super::super::metallib::build_mtlb(&bc5, "main")).unwrap();

        // Kernel 6 (Tier-3 inline ray query): traces ray from origin (0,0,-1) + (tid*10,0,0) toward +Z
        // against a single triangle at z=0 with contrib=0x1234, user_id=77, prim=0, geom=0.
        // Writes 8 dwords per thread: [status, t_bits, u_bits, v_bits, front, inst_idx, inst_id, contrib].
        let mut m6 = DxModule::default();
        let i32t = m6.int(32);
        let i8t = m6.int(8);
        let i1t = m6.int(1);
        let f32t = m6.float();
        let void_t = m6.void();
        let bind_t = m6.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m6.ptr(i8t);
        let handle_t = m6.named_struct("dx.types.Handle", vec![i8p]);
        let bb0 = m6.new_block();
        let bb_step = m6.new_block();
        let bb_done = m6.new_block();

        let mk_h_ty = m6.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m6.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m6.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m6.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let alloc_ty = m6.func_ty(i32t, vec![i32t, i32t]);
        let alloc_rq = m6.function("dx.op.allocateRayQuery", alloc_ty, Some(Attr::NoUnwind), false);
        let trace_ty = m6.func_ty(void_t, vec![i32t, i32t, handle_t, i32t, i32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        let trace_rq = m6.function("dx.op.rayQuery_TraceRayInline", trace_ty, Some(Attr::NoUnwind), false);
        let proc_ty = m6.func_ty(i1t, vec![i32t, i32t]);
        let proceed_rq = m6.function("dx.op.rayQuery_Proceed.i1", proc_ty, Some(Attr::NoUnwind), false);
        let sti32_ty = m6.func_ty(i32t, vec![i32t, i32t]);
        let st_i32 = m6.function("dx.op.rayQuery_StateScalar.i32", sti32_ty, Some(Attr::ReadOnly), false);
        let sti1_ty = m6.func_ty(i1t, vec![i32t, i32t]);
        let st_i1 = m6.function("dx.op.rayQuery_StateScalar.i1", sti1_ty, Some(Attr::ReadOnly), false);
        let stf32_ty = m6.func_ty(f32t, vec![i32t, i32t]);
        let st_f32 = m6.function("dx.op.rayQuery_StateScalar.f32", stf32_ty, Some(Attr::ReadOnly), false);
        let stvec_ty = m6.func_ty(f32t, vec![i32t, i32t, i8t]);
        let st_vec = m6.function("dx.op.rayQuery_StateVector.f32", stvec_ty, Some(Attr::ReadOnly), false);
        let st_ty = m6.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m6.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m6.i32(0);
        let c1 = m6.i32(1);
        let c4 = m6.i32(4);
        let c16 = m6.i32(16);
        let c32 = m6.i32(32);
        let c93 = m6.i32(93);
        let c140 = m6.i32(140);
        let c178 = m6.i32(178);
        let c179 = m6.i32(179);
        let c180 = m6.i32(180);
        let c184 = m6.i32(184);
        let c192 = m6.i32(192);
        let c194 = m6.i32(194);
        let c200 = m6.i32(200);
        let c207 = m6.i32(207);
        let c208 = m6.i32(208);
        let c215 = m6.i32(215);
        let c217 = m6.i32(217);
        let c255 = m6.i32(0xff);
        let c0_i8 = m6.i8(0);
        let c1_i8 = m6.i8(1);
        let c15_i8 = m6.i8(15);
        let f = m6.bool(false);
        let iu = m6.undef(i32t);
        let f0 = m6.f32(0);
        let f1 = m6.f32(1.0f32.to_bits());
        let fm1 = m6.f32((-1.0f32).to_bits());
        let f10 = m6.f32(10.0f32.to_bits());
        let f001 = m6.f32(0.01f32.to_bits());
        let f100 = m6.f32(100.0f32.to_bits());

        let rtas_bind = m6.aggregate(bind_t, &[c0, c0, c1, c0_i8]);
        let uav_bind = m6.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_rtas = m6.call(bb0, mk_h, vec![c217, rtas_bind, c0, f]);
        let h_uav = m6.call(bb0, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m6.call(bb0, tid_f, vec![c93, c0]);
        let tid_f32 = m6.cast(bb0, Cast::UiToFp, tid, f32t);
        let ox = m6.bin(bb0, Bin::Mul, tid_f32, f10);
        let rq = m6.call(bb0, alloc_rq, vec![c178, c0]);
        let _ = m6.call(bb0, trace_rq, vec![c179, rq, h_rtas, c0, c255, ox, f0, fm1, f001, f0, f0, f1, f100]);
        m6.terminate(bb0, Term::Br(bb_step));

        let more = m6.call(bb_step, proceed_rq, vec![c180, rq]);
        m6.terminate(bb_step, Term::CondBr(more, bb_step, bb_done));

        let status = m6.call(bb_done, st_i32, vec![c184, rq]);
        let t_f = m6.call(bb_done, st_f32, vec![c200, rq]);
        let u_f = m6.call(bb_done, st_vec, vec![c194, rq, c0_i8]);
        let v_f = m6.call(bb_done, st_vec, vec![c194, rq, c1_i8]);
        let ff_b = m6.call(bb_done, st_i1, vec![c192, rq]);
        let inst_idx = m6.call(bb_done, st_i32, vec![c207, rq]);
        let inst_id = m6.call(bb_done, st_i32, vec![c208, rq]);
        let contrib = m6.call(bb_done, st_i32, vec![c215, rq]);
        let t_i = m6.cast(bb_done, Cast::Bitcast, t_f, i32t);
        let u_i = m6.cast(bb_done, Cast::Bitcast, u_f, i32t);
        let v_i = m6.cast(bb_done, Cast::Bitcast, v_f, i32t);
        let ff_i = m6.cast(bb_done, Cast::ZExt, ff_b, i32t);
        let base_off = m6.bin(bb_done, Bin::Mul, tid, c32);
        let off1 = m6.bin(bb_done, Bin::Add, base_off, c16);
        let _ = m6.call(bb_done, st_f, vec![c140, h_uav, base_off, iu, status, t_i, u_i, v_i, c15_i8, c4]);
        let _ = m6.call(bb_done, st_f, vec![c140, h_uav, off1, iu, ff_i, inst_idx, inst_id, contrib, c15_i8, c4]);
        m6.terminate(bb_done, Term::Ret);
        let slots6 = vec![
            TopAbSlot::RootPtr { kind: RootKind::Srv, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 8 },
        ];
        let bc6 = lower_compute_module(&m6, [2, 1, 1], &slots6).expect("lower fixture 6 (ray_query)");
        std::fs::write(dir.join("tier3_ray_query.metallib"), super::super::metallib::build_mtlb(&bc6, "main")).unwrap();

        // Graphics fixtures: VS (fullscreen tri w=2 from SV_VertexID) + PS (reads 2 attrs + SV_Position.w, leaves alpha unwritten) + MS (2 attrs).
        let (vs_bc, ps_bc, ms_bc, ms_json) = build_gfx_test_modules();
        assert!(ms_json.contains("\"num_threads\":[1,1,1]"), "mesh json missing num_threads: {ms_json}");
        std::fs::write(dir.join("gfx_vs.metallib"), super::super::metallib::build_mtlb_for(&vs_bc, "main", super::super::metallib::StageKind::Vertex)).unwrap();
        std::fs::write(dir.join("gfx_ps.metallib"), super::super::metallib::build_mtlb_for(&ps_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();
        std::fs::write(dir.join("gfx_ms.metallib"), super::super::metallib::build_mtlb_for(&ms_bc, "main", super::super::metallib::StageKind::Mesh)).unwrap();
        let ps_ff_pad_bc = build_ps_ff_pad_module();
        std::fs::write(dir.join("gfx_ps_ff_pad.metallib"), super::super::metallib::build_mtlb_for(&ps_ff_pad_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();

        // Kernel 7 (M6): bounds_check=false, threadId.i32, lazy cbufferLoadLegacy lane 2,
        // constant-index heap buffer reused across a 4-iter loop (no sampler heap):
        // - <4 x i32> load/store at non-16-aligned byte offset 4 (align 4)
        // - <3 x i32> (mask 0x7) at exact last 12 bytes of a 28-byte buffer (offset 16)
        // - <2 x i32> (mask 0x6) middle lanes
        // - <2 x i64> (mask 0x3) at offset 8 (align 8)
        let m6_bc = build_m6_lean_vec_hoist_module().0;
        std::fs::write(dir.join("m6_lean_vec_hoist.metallib"), super::super::metallib::build_mtlb(&m6_bc, "main")).unwrap();

        // Mesh shader using dx.op.threadId.i32(0) to verify air.thread_position_in_grid on live Metal air.mesh.
        let ms_tid_bc = build_ms_tid_module();
        std::fs::write(dir.join("gfx_ms_tid.metallib"), super::super::metallib::build_mtlb_for(&ms_tid_bc, "main", super::super::metallib::StageKind::Mesh)).unwrap();

        // M7: 2,048-thread native 64-bit/32-bit texture & global atomic contention test.
        let m7_cs_bc = build_m7_tex_atomic64_contention_module();
        std::fs::write(dir.join("m7_tex_atomic64_contention.metallib"), super::super::metallib::build_mtlb(&m7_cs_bc, "main")).unwrap();

        // M7: bindless fragment 64-bit RG32Uint texture umax + helper-lane suppression test.
        let m7_ps_bc = build_m7_frag_tex_atomic64_module();
        std::fs::write(dir.join("m7_frag_tex_atomic64.metallib"), super::super::metallib::build_mtlb_for(&m7_ps_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();

        // M8: live Metal GPU parity checks for !invariant.load + LICM + pre-clamped heap idx,
        // narrowed native half ALU, and live-range shrinking / remat across air.wg.barrier.
        let m8_licm_bc = build_m8_invariant_licm_noclamp_module();
        std::fs::write(dir.join("m8_invariant_licm_noclamp.metallib"), super::super::metallib::build_mtlb(&m8_licm_bc, "main")).unwrap();
        let m8_half_bc = build_m8_half_narrow_alu_module();
        std::fs::write(dir.join("m8_half_narrow_alu.metallib"), super::super::metallib::build_mtlb(&m8_half_bc, "main")).unwrap();
        let m8_bar_bc = build_m8_live_range_shrink_barrier_module();
        std::fs::write(dir.join("m8_live_range_shrink_barrier.metallib"), super::super::metallib::build_mtlb(&m8_bar_bc, "main")).unwrap();
    }

    fn build_ps_ff_pad_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        use super::super::metallib::StageKind;
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let f32t = ps.float();
        let void_t = ps.void();
        let bb = ps.new_block();
        let li_ty = ps.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c4 = ps.i32(4);
        let c5 = ps.i32(5);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let iu = ps.undef(i32t);
        let ff = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let ff_f = ps.cast(bb, Cast::UiToFp, ff, f32t);
        let f025 = ps.f32(0.25f32.to_bits());
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b0, ff_f]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b1, f025]);
        ps.terminate(bb, Term::Ret);
        // DXIL declares SV_IsFrontFace with comp=5 (uint) and 2-col SV_Target.
        let ps_in = [mk_sig("SV_IsFrontFace", 0, 13, 5, 1)];
        let ps_out = [mk_sig("SV_Target", 0, 16, 9, 2)];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false };
        lower_graphics_module(&ps, &ps_spec, &[]).expect("lower PS ff+pad").0
    }

    fn build_gfx_test_modules() -> (Vec<u8>, Vec<u8>, Vec<u8>, String) {
        use crate::emit::container::SigElement;
        use crate::emit::shader::Mesh;
        use super::super::metallib::StageKind;

        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };

        // VS: outputs SV_Position (fullscreen tri at clip w=2 covering NDC [-1,3]x[-1,3]),
        // color0 = (0.25, 0.5, 0.0, 1.0), texcoord0 = (0.375, 0.0).
        let mut vs = DxModule::default();
        let i32t = vs.int(32);
        let i8t = vs.int(8);
        let f32t = vs.float();
        let void_t = vs.void();
        let bb = vs.new_block();
        let li_ty = vs.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = vs.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = vs.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = vs.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = vs.i32(0);
        let c1 = vs.i32(1);
        let c2 = vs.i32(2);
        let c4 = vs.i32(4);
        let c5 = vs.i32(5);
        let iu = vs.undef(i32t);
        let b0 = vs.i8(0);
        let b1 = vs.i8(1);
        let b2 = vs.i8(2);
        let b3 = vs.i8(3);
        let vid = vs.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let x_bit = vs.bin(bb, Bin::And, vid, c1);
        let x_sh = vs.bin(bb, Bin::Shl, x_bit, c2);
        let xf = vs.cast(bb, Cast::UiToFp, x_sh, f32t);
        let fm1 = vs.f32((-1.0f32).to_bits());
        let f2 = vs.f32(2.0f32.to_bits());
        let px0 = vs.bin(bb, Bin::Add, xf, fm1);
        let px = vs.bin(bb, Bin::Mul, px0, f2);
        let y_bit = vs.bin(bb, Bin::And, vid, c2);
        let y_sh = vs.bin(bb, Bin::Shl, y_bit, c1);
        let yf = vs.cast(bb, Cast::UiToFp, y_sh, f32t);
        let py0 = vs.bin(bb, Bin::Add, yf, fm1);
        let py = vs.bin(bb, Bin::Mul, py0, f2);
        let f0 = vs.f32(0);
        let f1 = vs.f32(1.0f32.to_bits());
        let f025 = vs.f32(0.25f32.to_bits());
        let f050 = vs.f32(0.50f32.to_bits());
        let f0375 = vs.f32(0.375f32.to_bits());
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b0, px]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b1, py]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b2, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b3, f2]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b0, f025]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b1, f050]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b2, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b3, f1]);
        let _ = vs.call(bb, so_f, vec![c5, c2, c0, b0, f0375]);
        let _ = vs.call(bb, so_f, vec![c5, c2, c0, b1, f0]);
        vs.terminate(bb, Term::Ret);
        let vs_in = [mk_sig("SV_VertexID", 0, 1, 5, 1)];
        let vs_out = [
            mk_sig("SV_Position", 0, 3, 9, 4),
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
        ];
        let vs_spec = GfxSpec { stage: StageKind::Vertex, inputs: &vs_in, outputs: &vs_out, prims: &[], mesh: None, threads: None, early_depth: false };
        let (vs_bc, _) = lower_graphics_module(&vs, &vs_spec, &[]).expect("lower VS");

        // PS: reads color0, texcoord0, and SV_Position.w (inverted from Metal's 1/w -> 2.0).
        // Outputs (color0.r, color0.g, texcoord0.x * pos.w) = (0.25, 0.5, 0.75) and leaves alpha unwritten (zero-init -> 0).
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let f32t = ps.float();
        let void_t = ps.void();
        let bb = ps.new_block();
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c1 = ps.i32(1);
        let c2 = ps.i32(2);
        let c4 = ps.i32(4);
        let c5 = ps.i32(5);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let b2 = ps.i8(2);
        let b3 = ps.i8(3);
        let iu = ps.undef(i32t);
        let r = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let g = ps.call(bb, li_f, vec![c4, c0, c0, b1, iu]);
        let u = ps.call(bb, li_f, vec![c4, c1, c0, b0, iu]);
        let pw = ps.call(bb, li_f, vec![c4, c2, c0, b3, iu]);
        let b = ps.bin(bb, Bin::Mul, u, pw);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b0, r]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b1, g]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b2, b]);
        ps.terminate(bb, Term::Ret);
        let ps_in = [
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
            mk_sig("SV_Position", 0, 3, 9, 4),
        ];
        let ps_out = [mk_sig("SV_Target", 0, 16, 9, 4)];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: true };
        let (ps_bc, _) = lower_graphics_module(&ps, &ps_spec, &[]).expect("lower PS");

        // MS: 1 thread emits 3 vertices + 1 fullscreen triangle at clip w=2 with
        // attr 0 (color0 = (0.25, 0.5, 0.0, 1.0)) and attr 1 (texcoord0 = (0.375, 0.0)).
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let f32t = ms.float();
        let void_t = ms.void();
        let bb = ms.new_block();
        let cnt_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let cnt_f = ms.function("dx.op.setMeshOutputCounts", cnt_ty, Some(Attr::NoUnwind), false);
        let em_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i32t, i32t]);
        let em_f = ms.function("dx.op.emitIndices", em_ty, Some(Attr::NoUnwind), false);
        let sv_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let sv_f = ms.function("dx.op.storeVertexOutput.f32", sv_ty, Some(Attr::NoUnwind), false);
        let c0 = ms.i32(0);
        let c1 = ms.i32(1);
        let c2 = ms.i32(2);
        let c3 = ms.i32(3);
        let c168 = ms.i32(168);
        let c169 = ms.i32(169);
        let c171 = ms.i32(171);
        let b0 = ms.i8(0);
        let b1 = ms.i8(1);
        let b2 = ms.i8(2);
        let b3 = ms.i8(3);
        let _ = ms.call(bb, cnt_f, vec![c168, c3, c1]);
        let _ = ms.call(bb, em_f, vec![c169, c0, c0, c1, c2]);
        let fm2 = ms.f32((-2.0f32).to_bits());
        let f6 = ms.f32(6.0f32.to_bits());
        let f0 = ms.f32(0);
        let f1 = ms.f32(1.0f32.to_bits());
        let f2 = ms.f32(2.0f32.to_bits());
        let f025 = ms.f32(0.25f32.to_bits());
        let f050 = ms.f32(0.50f32.to_bits());
        let f0375 = ms.f32(0.375f32.to_bits());
        for (vi, x, y) in [(c0, fm2, fm2), (c1, f6, fm2), (c2, fm2, f6)] {
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b0, x, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b1, y, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b3, f2, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b0, f025, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b1, f050, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b3, f1, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b0, f0375, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b1, f0, vi]);
        }
        ms.terminate(bb, Term::Ret);
        let ms_out = [
            mk_sig("SV_Position", 0, 3, 9, 4),
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
        ];
        let ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &ms_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }),
            threads: Some([1, 1, 1]),
            early_depth: false,
        };
        let (ms_bc, ms_json) = lower_graphics_module(&ms, &ms_spec, &[]).expect("lower MS");
        (vs_bc, ps_bc, ms_bc, ms_json)
    }

    #[test]
    fn lowers_graphics_vs_ps_ms_and_verifies() {
        let (vs_bc, ps_bc, ms_bc, ms_json) = build_gfx_test_modules();
        assert!(ms_json.contains("\"num_threads\":[1,1,1]"), "mesh json missing num_threads: {ms_json}");
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(opt).exists() {
            return;
        }
        for (name, bc) in [("vs", &vs_bc), ("ps", &ps_bc), ("ms", &ms_bc)] {
            let tmp = std::env::temp_dir().join(format!("hayt-air-gfx-{name}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let out = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            let ll_out = std::path::Path::new(dis).exists().then(|| {
                std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap()
            });
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "{name} LLVM verify failed: {}", String::from_utf8_lossy(&out.stderr));
            if let Some(d) = ll_out {
                assert!(d.status.success(), "{name} llvm-dis failed");
                let ll = String::from_utf8_lossy(&d.stdout);
                match name {
                    "vs" => assert!(ll.contains("sub i32 %0, %1"), "VS missing base_vertex sub:\n{ll}"),
                    "ps" => assert!(ll.contains("fdiv") && ll.contains("1.000000e+00"), "PS missing SV_Position.w inversion:\n{ll}"),
                    "ms" => {
                        assert!(ll.contains("air.set_vertex_data_mesh.v4f32(ptr addrspace(7) %0, i32 0,"), "MS attr 0 arg order wrong:\n{ll}");
                        assert!(ll.contains("air.set_vertex_data_mesh.v2f32(ptr addrspace(7) %0, i32 1,"), "MS attr 1 arg order wrong:\n{ll}");
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn lowers_graphics_extended_features_and_verifies() {
        use crate::emit::container::SigElement;
        use crate::emit::shader::Mesh;
        use super::super::metallib::StageKind;

        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let verify_and_dis = |name: &str, bc: &[u8]| -> Option<String> {
            if !std::path::Path::new(opt).exists() {
                return None;
            }
            let tmp = std::env::temp_dir().join(format!("hayt-air-gfx-ext-{name}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let out = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            let ll = std::path::Path::new(dis).exists().then(|| {
                let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
                assert!(d.status.success(), "{name} llvm-dis failed");
                String::from_utf8_lossy(&d.stdout).into_owned()
            });
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "{name} LLVM verify failed: {}", String::from_utf8_lossy(&out.stderr));
            ll
        };
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8, col: u8, half: bool| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col, cols, usage: (1u8 << cols) - 1, half,
        };

        // 1. VS with SV_ClipDistance (2 floats) + col!=0 + half=true.
        let mut vs = DxModule::default();
        let i32t = vs.int(32);
        let i8t = vs.int(8);
        let f32t = vs.float();
        let void_t = vs.void();
        let bb = vs.new_block();
        let so_ty = vs.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = vs.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = vs.i32(0);
        let c1 = vs.i32(1);
        let c5 = vs.i32(5);
        let b0 = vs.i8(0);
        let b1 = vs.i8(1);
        let b2 = vs.i8(2);
        let b3 = vs.i8(3);
        let f0 = vs.f32(0);
        let f1 = vs.f32(1.0f32.to_bits());
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b0, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b1, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b2, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b3, f1]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b0, f1]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b1, f0]);
        vs.terminate(bb, Term::Ret);
        let vs_out = [
            mk_sig("SV_Position", 0, 3, 9, 4, 0, false),
            mk_sig("SV_ClipDistance", 0, 6, 9, 2, 2, true),
        ];
        let vs_spec = GfxSpec { stage: StageKind::Vertex, inputs: &[], outputs: &vs_out, prims: &[], mesh: None, threads: None, early_depth: false };
        let (vs_bc, _) = lower_graphics_module(&vs, &vs_spec, &[]).expect("lower VS clip");
        if let Some(ll) = verify_and_dis("vs-clip", &vs_bc) {
            assert!(ll.contains("[2 x float]"), "VS clip missing [2 x float]:\n{ll}");
            assert!(ll.contains("air.clip_distance"), "VS clip missing metadata:\n{ll}");
        }

        // 2. PS with SV_Barycentrics + isHelperLane + SV_ClipDistance + waveGetLaneIndex + SV_DepthLessEqual.
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let i1t = ps.int(1);
        let f32t = ps.float();
        let void_t = ps.void();
        let bb = ps.new_block();
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let hl_ty = ps.func_ty(i1t, vec![i32t]);
        let hl_f = ps.function("dx.op.isHelperLane.i1", hl_ty, Some(Attr::ReadNone), false);
        let ln_ty = ps.func_ty(i32t, vec![i32t]);
        let ln_f = ps.function("dx.op.waveGetLaneIndex", ln_ty, Some(Attr::ReadNone), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c1 = ps.i32(1);
        let c4 = ps.i32(4);
        let c5 = ps.i32(5);
        let c111 = ps.i32(111);
        let c221 = ps.i32(221);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let iu = ps.undef(i32t);
        let by = ps.call(bb, li_f, vec![c4, c0, c0, b1, iu]);
        let cl = ps.call(bb, li_f, vec![c4, c1, c0, b0, iu]);
        let hl = ps.call(bb, hl_f, vec![c221]);
        let ln = ps.call(bb, ln_f, vec![c111]);
        let lnf = ps.cast(bb, Cast::UiToFp, ln, f32t);
        let sum = ps.bin(bb, Bin::Add, by, cl);
        let out_v = ps.select(bb, hl, sum, lnf);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b0, out_v]);
        ps.terminate(bb, Term::Ret);
        let ps_in = [
            mk_sig("SV_Barycentrics", 0, 28, 9, 3, 0, false),
            mk_sig("SV_ClipDistance", 0, 6, 9, 1, 2, false),
        ];
        let ps_out = [mk_sig("SV_DepthLessEqual", 0, 19, 9, 1, 0, false)];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false };
        let (ps_bc, _) = lower_graphics_module(&ps, &ps_spec, &[]).expect("lower PS ext");
        if let Some(ll) = verify_and_dis("ps-ext", &ps_bc) {
            assert!(ll.contains("air.barycentric_coord"), "PS missing barycentric_coord:\n{ll}");
            assert!(ll.contains("air.simd_is_helper_thread"), "PS missing simd_is_helper_thread:\n{ll}");
            assert!(ll.contains("air.thread_index_in_simdgroup"), "PS missing lane index:\n{ll}");
            assert!(ll.contains("air.depth_qualifier") && ll.contains("air.less"), "PS missing depth_qualifier:\n{ll}");
        }

        // 3. 0-output void Fragment shader with discard.
        let mut ps_void = DxModule::default();
        let i32t = ps_void.int(32);
        let i1t = ps_void.int(1);
        let void_t = ps_void.void();
        let bb = ps_void.new_block();
        let d_ty = ps_void.func_ty(void_t, vec![i32t, i1t]);
        let d_f = ps_void.function("dx.op.discard", d_ty, Some(Attr::NoUnwind), false);
        let c82 = ps_void.i32(82);
        let tr = ps_void.bool(true);
        let _ = ps_void.call(bb, d_f, vec![c82, tr]);
        ps_void.terminate(bb, Term::Ret);
        let psv_spec = GfxSpec { stage: StageKind::Fragment, inputs: &[], outputs: &[], prims: &[], mesh: None, threads: None, early_depth: false };
        let (psv_bc, _) = lower_graphics_module(&ps_void, &psv_spec, &[]).expect("lower void PS");
        if let Some(ll) = verify_and_dis("ps-void", &psv_bc) {
            assert!(ll.contains("define void @main("), "void PS should return void:\n{ll}");
            assert!(ll.contains("air.discard_fragment"), "void PS missing discard:\n{ll}");
        }

        // 4. Mesh shader with integer vertex attribute (v2i32) + SV_ClipDistance.
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let f32t = ms.float();
        let void_t = ms.void();
        let bb = ms.new_block();
        let cnt_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let cnt_f = ms.function("dx.op.setMeshOutputCounts", cnt_ty, Some(Attr::NoUnwind), false);
        let svf_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let svf_f = ms.function("dx.op.storeVertexOutput.f32", svf_ty, Some(Attr::NoUnwind), false);
        let svi_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, i32t, i32t]);
        let svi_f = ms.function("dx.op.storeVertexOutput.i32", svi_ty, Some(Attr::NoUnwind), false);
        let c0 = ms.i32(0);
        let c1 = ms.i32(1);
        let c2 = ms.i32(2);
        let c3 = ms.i32(3);
        let c168 = ms.i32(168);
        let c171 = ms.i32(171);
        let b0 = ms.i8(0);
        let b1 = ms.i8(1);
        let b2 = ms.i8(2);
        let b3 = ms.i8(3);
        let f1 = ms.f32(1.0f32.to_bits());
        let _ = ms.call(bb, cnt_f, vec![c168, c3, c1]);
        for k in [b0, b1, b2, b3] {
            let _ = ms.call(bb, svf_f, vec![c171, c0, c0, k, f1, c0]);
        }
        let _ = ms.call(bb, svi_f, vec![c171, c1, c0, b0, c1, c0]);
        let _ = ms.call(bb, svi_f, vec![c171, c1, c0, b1, c2, c0]);
        let _ = ms.call(bb, svf_f, vec![c171, c2, c0, b0, f1, c0]);
        ms.terminate(bb, Term::Ret);
        let ms_out = [
            mk_sig("SV_Position", 0, 3, 9, 4, 0, false),
            mk_sig("TEXCOORD", 0, 0, 5, 2, 0, false),
            mk_sig("SV_ClipDistance", 0, 6, 9, 1, 0, false),
        ];
        let ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &ms_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }),
            threads: Some([1, 1, 1]),
            early_depth: false,
        };
        let (ms_bc, _) = lower_graphics_module(&ms, &ms_spec, &[]).expect("lower MS ext");
        if let Some(ll) = verify_and_dis("ms-ext", &ms_bc) {
            assert!(ll.contains("air.set_vertex_data_mesh.v2i32"), "MS missing v2i32:\n{ll}");
            assert!(ll.contains("air.set_clip_distance_mesh"), "MS missing set_clip_distance_mesh:\n{ll}");
            assert!(ll.contains("air.clip_distance"), "MS missing clip_distance metadata:\n{ll}");
        }

        // 5. PS with SV_IsFrontFace (bool/i1 -> zext i32), 2-col SV_Target padded to float4, and barrier(mode=2) -> fence(5,4,3).
        let mut ps_ff = DxModule::default();
        let i32t = ps_ff.int(32);
        let i8t = ps_ff.int(8);
        let f32t = ps_ff.float();
        let void_t = ps_ff.void();
        let bb = ps_ff.new_block();
        let li_ty = ps_ff.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps_ff.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let bar_ty = ps_ff.func_ty(void_t, vec![i32t, i32t]);
        let bar_f = ps_ff.function("dx.op.barrier", bar_ty, Some(Attr::NoUnwind), false);
        let fma_ty = ps_ff.func_ty(f32t, vec![f32t, f32t, f32t]);
        let fma_f = ps_ff.function("dx.op.tertiary.f32", fma_ty, Some(Attr::ReadNone), false);
        let so_ty = ps_ff.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps_ff.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps_ff.i32(0);
        let c2 = ps_ff.i32(2);
        let c4 = ps_ff.i32(4);
        let c5 = ps_ff.i32(5);
        let c46 = ps_ff.i32(46);
        let c80 = ps_ff.i32(80);
        let b0 = ps_ff.i8(0);
        let b1 = ps_ff.i8(1);
        let iu = ps_ff.undef(i32t);
        let ff = ps_ff.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let _ = ps_ff.call(bb, bar_f, vec![c80, c2]);
        let ff_f = ps_ff.cast(bb, Cast::UiToFp, ff, f32t);
        let f1 = ps_ff.f32(1.0f32.to_bits());
        let f05 = ps_ff.f32(0.5f32.to_bits());
        let y = ps_ff.call(bb, fma_f, vec![c46, ff_f, f05, f1]);
        let _ = ps_ff.call(bb, so_f, vec![c5, c0, c0, b0, ff_f]);
        let _ = ps_ff.call(bb, so_f, vec![c5, c0, c0, b1, y]);
        ps_ff.terminate(bb, Term::Ret);
        let ps_ff_in = [mk_sig("SV_IsFrontFace", 0, 13, 5, 1, 0, false)];
        let ps_ff_out = [mk_sig("SV_Target", 0, 16, 9, 2, 0, false)];
        let ps_ff_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_ff_in, outputs: &ps_ff_out, prims: &[], mesh: None, threads: None, early_depth: false };
        let (ps_ff_bc, _) = lower_graphics_module(&ps_ff, &ps_ff_spec, &[]).expect("lower PS ff+pad+bar");
        if let Some(ll) = verify_and_dis("ps-ff-pad-bar", &ps_ff_bc) {
            assert!(ll.contains("i1 %0"), "SV_IsFrontFace param should be i1:\n{ll}");
            assert!(ll.contains("\"air.front_facing\", !\"air.arg_type_name\", !\"bool\""), "SV_IsFrontFace metadata should be bool:\n{ll}");
            assert!(ll.contains("zext i1 %0 to i32"), "SV_IsFrontFace load should zext i1 to i32:\n{ll}");
            assert!(ll.contains("define { <4 x float> } @main("), "2-col SV_Target should pad to <4 x float>:\n{ll}");
            assert!(ll.contains("!\"air.arg_type_name\", !\"float4\""), "2-col SV_Target metadata should be float4:\n{ll}");
            assert!(ll.contains("call void @air.atomic.fence(i32 5, i32 4, i32 3)"), "Fragment barrier(2) should use fence(5,4,3):\n{ll}");
            assert!(ll.contains("declare float @air.fma.f32(float, float, float) local_unnamed_addr #") && ll.contains("memory(none)"), "air.fma.f32 should have memory(none):\n{ll}");
        }

        // 6. Oversized Mesh shader (128 verts * 18 float4 outputs > 32 KB) returns None.
        let mut big_out = Vec::with_capacity(18);
        big_out.push(mk_sig("SV_Position", 0, 3, 9, 4, 0, false));
        for k in 0..17u32 {
            big_out.push(mk_sig("TEXCOORD", k, 0, 9, 4, 0, false));
        }
        let big_ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &big_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 128, max_primitives: 128, topology: 2 }),
            threads: Some([128, 1, 1]),
            early_depth: false,
        };
        assert!(lower_graphics_module(&ms, &big_ms_spec, &[]).is_none(), "oversized >32KB mesh should return None");

        // 7. Heap raw buffer load omits ptrtoint/bounds branch when bounds_check=false, emits it when true.
        let mut hb = DxModule::default();
        let i32t = hb.int(32);
        let i8t = hb.int(8);
        let i1t = hb.int(1);
        let i8p = hb.ptr(i8t);
        let handle_t = hb.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = hb.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = hb.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret_t = hb.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = hb.void();
        let bb = hb.new_block();
        let ch_ty = hb.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = hb.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = hb.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = hb.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let mk_h_ty = hb.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = hb.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let ld_ty = hb.func_ty(res_ret_t, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = hb.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let st_ty = hb.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = hb.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let c0 = hb.i32(0);
        let c1 = hb.i32(1);
        let c4 = hb.i32(4);
        let c11 = hb.i32(11);
        let c139 = hb.i32(139);
        let c140 = hb.i32(140);
        let c216 = hb.i32(216);
        let c217 = hb.i32(217);
        let c218 = hb.i32(218);
        let c1_i8 = hb.i8(1);
        let fl = hb.bool(false);
        let iu = hb.undef(i32t);
        let raw_h = hb.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_buf = hb.aggregate(props_t, &[c11, c0]);
        let h_srv = hb.call(bb, ann_f, vec![c216, raw_h, p_buf]);
        let uav_bind = hb.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = hb.call(bb, mk_h, vec![c217, uav_bind, c0, fl]);
        let r = hb.call(bb, ld_f, vec![c139, h_srv, c0, iu, c1_i8, c4]);
        let v = hb.extract(bb, r, 0);
        let _ = hb.call(bb, st_f, vec![c140, h_uav, c0, iu, v, iu, iu, iu, c1_i8, c4]);
        hb.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc_on = lower_compute_module(&hb, [1, 1, 1], &slots).expect("lower bounds on");
        let bc_off = lower_compute_module_opts(&hb, [1, 1, 1], &slots, false).expect("lower bounds off");
        if let Some(ll_on) = verify_and_dis("hb-on", &bc_on) {
            assert!(ll_on.contains("ptrtoint") && ll_on.contains("br i1"), "bounds_check=true should emit ptrtoint+branch:\n{ll_on}");
        }
        if let Some(ll_off) = verify_and_dis("hb-off", &bc_off) {
            assert!(!ll_off.contains("ptrtoint") && !ll_off.contains("br i1"), "bounds_check=false should omit ptrtoint+branch:\n{ll_off}");
        }
    }

    #[test]
    fn lowers_tier3_ray_query_and_verifies() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let void_t = m.void();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let bb0 = m.new_block();
        let bb_step = m.new_block();
        let bb_done = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let alloc_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let alloc_rq = m.function("dx.op.allocateRayQuery", alloc_ty, Some(Attr::NoUnwind), false);
        let trace_ty = m.func_ty(void_t, vec![i32t, i32t, handle_t, i32t, i32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        let trace_rq = m.function("dx.op.rayQuery_TraceRayInline", trace_ty, Some(Attr::NoUnwind), false);
        let proc_ty = m.func_ty(i1t, vec![i32t, i32t]);
        let proceed_rq = m.function("dx.op.rayQuery_Proceed.i1", proc_ty, Some(Attr::NoUnwind), false);
        let commit_ty = m.func_ty(void_t, vec![i32t, i32t]);
        let commit_rq = m.function("dx.op.rayQuery_CommitNonOpaqueTriangleHit", commit_ty, Some(Attr::NoUnwind), false);
        let sti32_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let st_i32 = m.function("dx.op.rayQuery_StateScalar.i32", sti32_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c140 = m.i32(140);
        let c178 = m.i32(178);
        let c179 = m.i32(179);
        let c180 = m.i32(180);
        let c182 = m.i32(182);
        let c184 = m.i32(184);
        let c215 = m.i32(215);
        let c217 = m.i32(217);
        let c255 = m.i32(255);
        let c0_i8 = m.i8(0);
        let c1_i8 = m.i8(1);
        let c3_i8 = m.i8(3);
        let f = m.bool(false);
        let iu = m.undef(i32t);
        let f0 = m.f32(0);
        let f1 = m.f32(1.0f32.to_bits());
        let rtas_bind = m.aggregate(bind_t, &[c0, c0, c1, c0_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_rtas = m.call(bb0, mk_h, vec![c217, rtas_bind, c0, f]);
        let h_uav = m.call(bb0, mk_h, vec![c217, uav_bind, c0, f]);
        let rq = m.call(bb0, alloc_rq, vec![c178, c0]);
        let _ = m.call(bb0, trace_rq, vec![c179, rq, h_rtas, c0, c255, f0, f0, f0, f0, f0, f0, f1, f1]);
        m.terminate(bb0, Term::Br(bb_step));
        let more = m.call(bb_step, proceed_rq, vec![c180, rq]);
        let _ = m.call(bb_step, commit_rq, vec![c182, rq]);
        m.terminate(bb_step, Term::CondBr(more, bb_step, bb_done));
        let status = m.call(bb_done, st_i32, vec![c184, rq]);
        let contrib = m.call(bb_done, st_i32, vec![c215, rq]);
        let _ = m.call(bb_done, st_f, vec![c140, h_uav, c0, iu, status, contrib, c0, c0, c3_i8, c4]);
        m.terminate(bb_done, Term::Ret);
        let slots = vec![
            TopAbSlot::RootPtr { kind: RootKind::Srv, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 8 },
        ];
        let bc = lower_compute_module(&m, [1, 1, 1], &slots).expect("should lower Tier-3 ray query");
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        if std::path::Path::new(opt).exists() {
            let tmp = std::env::temp_dir().join("hayt-air-tier3-rt.bc");
            std::fs::write(&tmp, &bc).unwrap();
            let out = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "LLVM verify failed: {}", String::from_utf8_lossy(&out.stderr));
        }
    }

    fn build_m6_lean_vec_hoist_module() -> (Vec<u8>, String) {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i64t = m.int(64);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let void_t = m.void();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let res_i64 = m.named_struct("dx.types.ResRet.i64", vec![i64t, i64t, i64t, i64t, i32t]);

        let bb0 = m.new_block();
        let bb_loop = m.new_block();
        let bb_exit = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let ld32_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld32_f = m.function("dx.op.rawBufferLoad.i32", ld32_ty, Some(Attr::ReadOnly), false);
        let ld64_ty = m.func_ty(res_i64, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld64_f = m.function("dx.op.rawBufferLoad.i64", ld64_ty, Some(Attr::ReadOnly), false);
        let st32_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st32_f = m.function("dx.op.rawBufferStore.i32", st32_ty, Some(Attr::NoUnwind), false);
        let st64_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i64t, i64t, i64t, i64t, i8t, i32t]);
        let st64_f = m.function("dx.op.rawBufferStore.i64", st64_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let c32 = m.i32(32);
        let c48 = m.i32(48);
        let c59 = m.i32(59);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let c2_i8 = m.i8(2);
        let c3_i8 = m.i8(3);
        let c6_i8 = m.i8(6);
        let c7_i8 = m.i8(7);
        let c15_i8 = m.i8(15);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let lu = m.undef(i64t);

        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let p_buf = m.aggregate(props_t, &[c11, c0]);
        let h_cb = m.call(bb0, mk_h, vec![c217, cb_bind, c0, fl]);
        let h_uav = m.call(bb0, mk_h, vec![c217, uav_bind, c0, fl]);
        let h_in_r = m.call(bb0, mk_hp, vec![c218, c0, fl, fl]);
        let h_in = m.call(bb0, ann, vec![c216, h_in_r, p_buf]);
        let _tid = m.call(bb0, tid_f, vec![c93, c0]);
        let cb = m.call(bb0, cb_f, vec![c59, h_cb, c0]);
        let add_k = m.extract(bb0, cb, 2); // Only lane 2 is extracted!
        m.terminate(bb0, Term::Br(bb_loop));

        let i_phi = m.phi(bb_loop, i32t);
        let acc_phi = m.phi(bb_loop, i32t);
        // Re-create constant-index heap handle inside loop to verify hoisting into entry_ab!
        let h_in_l_r = m.call(bb_loop, mk_hp, vec![c218, c0, fl, fl]);
        let h_in_l = m.call(bb_loop, ann, vec![c216, h_in_l_r, p_buf]);
        let v4 = m.call(bb_loop, ld32_f, vec![c139, h_in_l, c4, iu, c15_i8, c4]);
        let e0 = m.extract(bb_loop, v4, 0);
        let e1 = m.extract(bb_loop, v4, 1);
        let e2 = m.extract(bb_loop, v4, 2);
        let e3 = m.extract(bb_loop, v4, 3);
        let s0 = m.bin(bb_loop, Bin::Add, e0, add_k);
        let acc_next = m.bin(bb_loop, Bin::Add, acc_phi, s0);
        let i_next = m.bin(bb_loop, Bin::Add, i_phi, c1);
        let done = m.cmp(bb_loop, 36, i_next, c4); // ICMP_ULT
        m.set_phi(i_phi, vec![(c0, bb0), (i_next, bb_loop)]);
        m.set_phi(acc_phi, vec![(c0, bb0), (acc_next, bb_loop)]);
        m.terminate(bb_loop, Term::CondBr(done, bb_loop, bb_exit));

        // Write <4 x i32> at non-16-aligned offset 4 (align 4)
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c4, iu, acc_next, e1, e2, e3, c15_i8, c4]);
        // Load <3 x i32> (mask 0x7) at exact last 12 bytes of a 28-byte input buffer (offset 16)
        let v3 = m.call(bb_exit, ld32_f, vec![c139, h_in, c16, iu, c7_i8, c4]);
        let t0 = m.extract(bb_exit, v3, 0);
        let t1 = m.extract(bb_exit, v3, 1);
        let t2 = m.extract(bb_exit, v3, 2);
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c32, iu, t0, t1, t2, iu, c7_i8, c4]);
        // Load <2 x i32> with middle lanes (mask 0x6) at offset 0 -> reads bytes 4..12
        let v2m = m.call(bb_exit, ld32_f, vec![c139, h_in, c0, iu, c6_i8, c4]);
        let m1 = m.extract(bb_exit, v2m, 1);
        let m2 = m.extract(bb_exit, v2m, 2);
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c48, iu, iu, m1, m2, iu, c6_i8, c4]);
        // Load & store <2 x i64> (mask 0x3) at offset 8 (align 8)
        let v2l = m.call(bb_exit, ld64_f, vec![c139, h_in, c8, iu, c3_i8, c8]);
        let l0 = m.extract(bb_exit, v2l, 0);
        let l1 = m.extract(bb_exit, v2l, 1);
        let _ = m.call(bb_exit, st64_f, vec![c140, h_uav, c8, iu, l0, l1, lu, lu, c3_i8, c8]);
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c0, iu, _tid, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb_exit, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        lower_compute_module_with_meta(&m, [1, 1, 1], &slots, false).expect("lower m6_lean_vec_hoist")
    }

    fn build_ms_tid_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        use crate::emit::shader::Mesh;
        use super::super::metallib::StageKind;
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let f32t = ms.float();
        let void_t = ms.void();
        let bb = ms.new_block();
        let tid_ty = ms.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = ms.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cnt_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let cnt_f = ms.function("dx.op.setMeshOutputCounts", cnt_ty, Some(Attr::NoUnwind), false);
        let em_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i32t, i32t]);
        let em_f = ms.function("dx.op.emitIndices", em_ty, Some(Attr::NoUnwind), false);
        let sv_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let sv_f = ms.function("dx.op.storeVertexOutput.f32", sv_ty, Some(Attr::NoUnwind), false);
        let c0 = ms.i32(0);
        let c1 = ms.i32(1);
        let c2 = ms.i32(2);
        let c3 = ms.i32(3);
        let c93 = ms.i32(93);
        let c168 = ms.i32(168);
        let c169 = ms.i32(169);
        let c171 = ms.i32(171);
        let b0 = ms.i8(0);
        let b1 = ms.i8(1);
        let b2 = ms.i8(2);
        let b3 = ms.i8(3);
        let tid = ms.call(bb, tid_f, vec![c93, c0]);
        let tid_f32 = ms.cast(bb, Cast::UiToFp, tid, f32t);
        let f025 = ms.f32(0.25f32.to_bits());
        let r_col = ms.bin(bb, Bin::Add, tid_f32, f025);
        let _ = ms.call(bb, cnt_f, vec![c168, c3, c1]);
        let _ = ms.call(bb, em_f, vec![c169, c0, c0, c1, c2]);
        let fm2 = ms.f32((-2.0f32).to_bits());
        let f6 = ms.f32(6.0f32.to_bits());
        let f0 = ms.f32(0);
        let f1 = ms.f32(1.0f32.to_bits());
        let f2 = ms.f32(2.0f32.to_bits());
        let f050 = ms.f32(0.50f32.to_bits());
        let f0375 = ms.f32(0.375f32.to_bits());
        for (vi, x, y) in [(c0, fm2, fm2), (c1, f6, fm2), (c2, fm2, f6)] {
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b0, x, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b1, y, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b3, f2, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b0, r_col, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b1, f050, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b3, f1, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b0, f0375, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b1, f0, vi]);
        }
        ms.terminate(bb, Term::Ret);
        let ms_out = [
            mk_sig("SV_Position", 0, 3, 9, 4),
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
        ];
        let ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &ms_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }),
            threads: Some([1, 1, 1]),
            early_depth: false,
        };
        lower_graphics_module(&ms, &ms_spec, &[]).expect("lower MS tid").0
    }

    #[test]
    fn lean_bindings_hoist_dedup_vectorize_and_prune() {
        let (bc, extra_json) = build_m6_lean_vec_hoist_module();
        assert!(extra_json.contains("\"heaps\":5"), "expected heaps=5 (res|top_ab), got {extra_json}");

        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
            return;
        }
        let tmp = std::env::temp_dir().join("hayt-air-m6-lean.bc");
        std::fs::write(&tmp, &bc).unwrap();
        let v = std::process::Command::new(opt)
            .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
            .arg(&tmp)
            .output()
            .unwrap();
        let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(v.status.success(), "LLVM verify failed: {}", String::from_utf8_lossy(&v.stderr));
        assert!(d.status.success(), "llvm-dis failed");
        let ll = String::from_utf8_lossy(&d.stdout);

        // Pruned unused system & sampler-heap args + direct thread_position_in_grid.
        assert!(ll.contains("air.thread_position_in_grid"), "missing direct gid:\n{ll}");
        for dead in ["tid_in_quad", "tg_pos", "\"lid\"", "\"tg_id\"", "tid_in_tg", "smp_desc_heap_ab"] {
            assert!(!ll.contains(dead), "unexpected dead arg {dead}:\n{ll}");
        }
        // Constant heap index -> zero llvm.umin.i32, zero mul by 24, exactly 1 load from res_desc_heap_ab.
        assert!(!ll.contains("llvm.umin.i32"), "const heap index should skip umin:\n{ll}");
        assert!(!ll.contains("mul i32"), "const heap index should skip mul 24:\n{ll}");
        let res_heap_loads = ll.matches("load ptr addrspace(1), ptr addrspace(2) %").count();
        assert!(res_heap_loads == 2, "expected 2 addrspace(1) ptr loads (1 hoisted root_uav + 1 hoisted heap[0]), got {res_heap_loads}:\n{ll}");
        // Lazy cbufferLoadLegacy -> only 1 i32 load from top_ab (lane 2).
        let ud_loads = ll.matches("load i32, ptr addrspace(2)").count();
        assert_eq!(ud_loads, 1, "expected 1 lazy UserData load (lane 2), got {ud_loads}:\n{ll}");
        // Vectorized contiguous loads & stores.
        assert!(ll.contains("load <4 x i32>, ptr addrspace(1)") && ll.contains("align 4"), "missing <4 x i32> align 4 load:\n{ll}");
        assert!(ll.contains("store <4 x i32>"), "missing <4 x i32> store:\n{ll}");
        assert!(ll.contains("load <3 x i32>, ptr addrspace(1)"), "missing <3 x i32> load:\n{ll}");
        assert!(ll.contains("store <3 x i32>"), "missing <3 x i32> store:\n{ll}");
        assert!(ll.contains("load <2 x i32>, ptr addrspace(1)"), "missing <2 x i32> load:\n{ll}");
        assert!(ll.contains("store <2 x i32>"), "missing <2 x i32> store:\n{ll}");
        assert!(ll.contains("load <2 x i64>, ptr addrspace(1)") && ll.contains("align 8"), "missing <2 x i64> align 8 load:\n{ll}");
        assert!(ll.contains("store <2 x i64>"), "missing <2 x i64> store:\n{ll}");
    }

    fn build_m7_tex_atomic64_contention_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i64t = m.int(64);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let bb = m.new_block();
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = m.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = m.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let ab32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let ab32_f = m.function("dx.op.atomicBinOp.i32", ab32_ty, Some(Attr::NoUnwind), false);
        let cas32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas32_f = m.function("dx.op.atomicCompareExchange.i32", cas32_ty, Some(Attr::NoUnwind), false);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let c6 = m.i32(6);
        let c7 = m.i32(7);
        let c78 = m.i32(78);
        let c79 = m.i32(79);
        let c93 = m.i32(93);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let c64_1 = m.int_const(i64t, 1);
        let c64_7 = m.int_const(i64t, 7);
        let c64_32 = m.int_const(i64t, 32);

        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let tid64 = m.cast(bb, Cast::ZExt, tid, i64t);
        let hi_base = m.bin(bb, Bin::Add, tid64, c64_1);
        let hi = m.bin(bb, Bin::Shl, hi_base, c64_32);
        let lo = m.bin(bb, Bin::Mul, tid64, c64_7);
        let v64 = m.bin(bb, Bin::Or, hi, lo);
        let tid_p1 = m.bin(bb, Bin::Add, tid, c1);

        let h0_raw = m.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_t2d_k = m.i32(2 | 0x1000);
        let p_t2d_uav = m.aggregate(props_t, &[p_t2d_k, c0]);
        let h_rg32 = m.call(bb, ann_f, vec![c216, h0_raw, p_t2d_uav]);

        let h1_raw = m.call(bb, ch_f, vec![c218, c1, fl, fl]);
        let h_r32 = m.call(bb, ann_f, vec![c216, h1_raw, p_t2d_uav]);

        let h2_raw = m.call(bb, ch_f, vec![c218, c2, fl, fl]);
        let p_tbuf_k = m.i32(10 | 0x1000);
        let p_tbuf_uav = m.aggregate(props_t, &[p_tbuf_k, c0]);
        let h_tbuf = m.call(bb, ann_f, vec![c216, h2_raw, p_tbuf_uav]);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_raw = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);

        let _ = m.call(bb, ab64_f, vec![c78, h_rg32, c7, c0, c0, iu, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, h_rg32, c6, c1, c0, iu, v64]);
        let _ = m.call(bb, ab32_f, vec![c78, h_r32, c0, c2, c0, iu, c1]);
        let _ = m.call(bb, cas32_f, vec![c79, h_r32, c3, c0, iu, c0, tid_p1]);
        let _ = m.call(bb, ab32_f, vec![c78, h_tbuf, c0, c0, iu, iu, c1]);
        let _ = m.call(bb, ab64_f, vec![c78, h_raw, c7, c0, iu, iu, v64]);
        m.terminate(bb, Term::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m7 contention")
    }

    fn build_m7_frag_tex_atomic64_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        use super::super::metallib::StageKind;
        let mut ps = DxModule::default();
        let i1t = ps.int(1);
        let i8t = ps.int(8);
        let i32t = ps.int(32);
        let i64t = ps.int(64);
        let f32t = ps.float();
        let i8p = ps.ptr(i8t);
        let handle_t = ps.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = ps.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bb = ps.new_block();
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let ch_ty = ps.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = ps.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = ps.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = ps.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = ps.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = ps.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c4 = ps.i32(4);
        let c7 = ps.i32(7);
        let c78 = ps.i32(78);
        let c216 = ps.i32(216);
        let c218 = ps.i32(218);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let fl = ps.bool(false);
        let iu = ps.undef(i32t);
        let c64_1 = ps.int_const(i64t, 1);
        let c64_32 = ps.int_const(i64t, 32);
        let c64_tag = ps.int_const(i64t, 0xCAFE_BABEu64 as i64);

        let px = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let py = ps.call(bb, li_f, vec![c4, c0, c0, b1, iu]);
        let cx = ps.cast(bb, Cast::FpToUi, px, i32t);
        let cy = ps.cast(bb, Cast::FpToUi, py, i32t);
        let row = ps.bin(bb, Bin::Mul, cy, c4);
        let idx = ps.bin(bb, Bin::Add, row, cx);
        let idx64 = ps.cast(bb, Cast::ZExt, idx, i64t);
        let hi_base = ps.bin(bb, Bin::Add, idx64, c64_1);
        let hi = ps.bin(bb, Bin::Shl, hi_base, c64_32);
        let v64 = ps.bin(bb, Bin::Or, hi, c64_tag);

        let h0_raw = ps.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_t2d_k = ps.i32(2 | 0x1000);
        let p_t2d_uav = ps.aggregate(props_t, &[p_t2d_k, c0]);
        let h_rg32 = ps.call(bb, ann_f, vec![c216, h0_raw, p_t2d_uav]);
        let _ = ps.call(bb, ab64_f, vec![c78, h_rg32, c7, cx, cy, iu, v64]);
        ps.terminate(bb, Term::Ret);

        let ps_in = [SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 4, row: Some(0), col: 0, cols: 4, usage: 0xf, half: false }];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &[], prims: &[], mesh: None, threads: None, early_depth: false };
        lower_graphics_module_opts(&ps, &ps_spec, &[], false).expect("lower m7 frag tex atomic64").0
    }

    #[test]
    fn native_tex_atomic64_and_32_lowering() {
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let verify_bc = |tag: &str, bc: &[u8]| -> Option<String> {
            if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
                return None;
            }
            let tmp = std::env::temp_dir().join(format!("hayt-air-m7-{tag}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let v = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(v.status.success(), "{tag} LLVM verify failed: {}", String::from_utf8_lossy(&v.stderr));
            assert!(d.status.success(), "{tag} llvm-dis failed");
            Some(String::from_utf8_lossy(&d.stdout).into_owned())
        };

        // 1. All 2D / 2DArray / 3D / RawBuf 64-bit void umin/umax + 32-bit tex/tbuf ops 0..=8 + CAS + global xchg.
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i64t = m.int(64);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let bb = m.new_block();
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = m.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = m.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let ab32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let ab32_f = m.function("dx.op.atomicBinOp.i32", ab32_ty, Some(Attr::NoUnwind), false);
        let cas32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas32_f = m.function("dx.op.atomicCompareExchange.i32", cas32_ty, Some(Attr::NoUnwind), false);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c6 = m.i32(6);
        let c7 = m.i32(7);
        let c8 = m.i32(8);
        let c78 = m.i32(78);
        let c79 = m.i32(79);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let v64 = m.int_const(i64t, 42);
        let mk_uav = |m: &mut DxModule, idx: u32, kind: u32| {
            let idx_c = m.i32(idx);
            let r = m.call(bb, ch_f, vec![c218, idx_c, fl, fl]);
            let pk = m.i32(kind | 0x1000);
            let p = m.aggregate(props_t, &[pk, c0]);
            m.call(bb, ann_f, vec![c216, r, p])
        };
        let h2d = mk_uav(&mut m, 0, 2);
        let h2da = mk_uav(&mut m, 1, 7);
        let h3d = mk_uav(&mut m, 2, 4);
        let htbuf = mk_uav(&mut m, 3, 10);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let hraw = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);

        let _ = m.call(bb, ab64_f, vec![c78, h2d, c7, c0, c0, iu, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, h2da, c6, c0, c0, c1, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, h3d, c7, c0, c0, c2, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, hraw, c7, c0, iu, iu, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, hraw, c6, c8, iu, iu, v64]);
        let _ = m.call(bb, ab32_f, vec![c78, hraw, c8, c0, iu, iu, c1]);
        for op in 0..=8u32 {
            let op_c = m.i32(op);
            let _ = m.call(bb, ab32_f, vec![c78, h2d, op_c, c0, c0, iu, c1]);
        }
        let _ = m.call(bb, ab32_f, vec![c78, htbuf, c0, c0, iu, iu, c1]);
        let _ = m.call(bb, cas32_f, vec![c79, h2d, c0, c0, iu, c0, c1]);
        let _ = m.call(bb, cas32_f, vec![c79, htbuf, c0, iu, iu, c0, c1]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module_opts(&m, [1, 1, 1], &slots, false).expect("lower all atomics");
        if let Some(ll) = verify_bc("all", &bc) {
            for needle in [
                "air.atomic_max_explicit_texture_2d.u.v4i64",
                "air.atomic_min_explicit_texture_2d_array.u.v4i64",
                "air.atomic_max_explicit_texture_3d.u.v4i64",
                "air.atomic.global.max.u.i64",
                "air.atomic.global.min.u.i64",
                "air.atomic.global.xchg.i32",
                "air.atomic_fetch_add_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_and_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_or_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_xor_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_min_explicit_texture_2d.s.v4i32",
                "air.atomic_fetch_max_explicit_texture_2d.s.v4i32",
                "air.atomic_fetch_min_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_max_explicit_texture_2d.u.v4i32",
                "air.atomic_exchange_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_add_explicit_texture_buffer_1d.u.v4i32",
                "air.atomic_compare_exchange_weak_explicit_texture_2d.u.v4i32",
                "air.atomic_compare_exchange_weak_explicit_texture_buffer_1d.u.v4i32",
            ] {
                assert!(ll.contains(needle), "missing {needle} in:\n{ll}");
            }
        }

        // 2. Fetch (used-result) 64-bit atomic MUST return None.
        let mut used_m = DxModule::default();
        let i1t = used_m.int(1);
        let i8t = used_m.int(8);
        let i32t = used_m.int(32);
        let i64t = used_m.int(64);
        let i8p = used_m.ptr(i8t);
        let handle_t = used_m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = used_m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = used_m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let bb = used_m.new_block();
        let ch_ty = used_m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = used_m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let bh_ty = used_m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = used_m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ann_ty = used_m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = used_m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = used_m.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = used_m.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let void_t = used_m.void();
        let st_ty = used_m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = used_m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let c0 = used_m.i32(0);
        let c1 = used_m.i32(1);
        let c4 = used_m.i32(4);
        let c7 = used_m.i32(7);
        let c78 = used_m.i32(78);
        let c140 = used_m.i32(140);
        let c216 = used_m.i32(216);
        let c217 = used_m.i32(217);
        let c218 = used_m.i32(218);
        let c1_i8 = used_m.i8(1);
        let fl = used_m.bool(false);
        let iu = used_m.undef(i32t);
        let raw_h = used_m.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let pk = used_m.i32(2 | 0x1000);
        let p_t2d = used_m.aggregate(props_t, &[pk, c0]);
        let h2d = used_m.call(bb, ann_f, vec![c216, raw_h, p_t2d]);
        let uav_bind = used_m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let hraw = used_m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);
        let v99 = used_m.int_const(i64t, 99);
        let old64 = used_m.call(bb, ab64_f, vec![c78, h2d, c7, c0, c0, iu, v99]);
        let old32 = used_m.cast(bb, Cast::Trunc, old64, i32t);
        let _ = used_m.call(bb, st_f, vec![c140, hraw, c0, iu, old32, iu, iu, iu, c1_i8, c4]);
        used_m.terminate(bb, Term::Ret);
        assert!(lower_compute_module_opts(&used_m, [1, 1, 1], &slots, false).is_none(), "used-result atomicBinOp.i64 must return None");

        // 3. Contention + fragment fixtures verify under LLVM verifier.
        let cs_bc = build_m7_tex_atomic64_contention_module();
        let ps_bc = build_m7_frag_tex_atomic64_module();
        let _ = verify_bc("cs", &cs_bc);
        let _ = verify_bc("ps", &ps_bc);
    }

    fn build_m8_invariant_licm_noclamp_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);

        let entry = m.new_block();
        let hdr = m.new_block();
        let exit = m.new_block();
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2_i8 = m.i8(2);
        let c1_i8 = m.i8(1);
        let c4 = m.i32(4);
        let c59 = m.i32(59);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let cmax = m.i32(2_097_151);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(entry, bh_f, vec![c217, cb_bind, c0, fl]);
        let h_uav = m.call(entry, bh_f, vec![c217, uav_bind, c0, fl]);
        let tid = m.call(entry, tid_f, vec![c93, c0]);
        let gt_zero = m.cmp(entry, 34, c0, cmax); // pre-clamped via dynamic UserData below
        let _ = gt_zero;
        m.terminate(entry, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let acc = m.phi(hdr, i32t);
        // Loop-invariant UserData row + pre-clamped heap buffer index (select ugt).
        let row = m.call(hdr, cb_f, vec![c59, h_cb, c0]);
        let h_idx_raw = m.extract(hdr, row, 0);
        let k_add = m.extract(hdr, row, 1);
        let is_gt = m.cmp(hdr, 34, h_idx_raw, cmax);
        let h_idx = m.select(hdr, is_gt, cmax, h_idx_raw);
        let h_raw = m.call(hdr, ch_f, vec![c218, h_idx, fl, fl]);
        let pk = m.i32(11);
        let p_buf = m.aggregate(props_t, &[pk, c0]);
        let h_srv = m.call(hdr, ann_f, vec![c216, h_raw, p_buf]);
        let off = m.bin(hdr, Bin::Mul, iv, c4);
        let ld = m.call(hdr, rbl_f, vec![c139, h_srv, off, iu, c1_i8, c4]);
        let v = m.extract(hdr, ld, 0);
        let v_add = m.bin(hdr, Bin::Add, v, k_add);
        let acc_next = m.bin(hdr, Bin::Add, acc, v_add);
        let iv_next = m.bin(hdr, Bin::Add, iv, c1);
        let cond = m.cmp(hdr, 36, iv_next, c4);
        m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        m.set_phi(iv, vec![(c0, entry), (iv_next, hdr)]);
        m.set_phi(acc, vec![(c0, entry), (acc_next, hdr)]);

        let out_off = m.bin(exit, Bin::Mul, tid, c4);
        let _ = m.call(exit, rbs_f, vec![c140, h_uav, out_off, iu, acc_next, iu, iu, iu, c1_i8, c4]);
        m.terminate(exit, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m8 licm")
    }

    fn build_m8_half_narrow_alu_module() -> Vec<u8> {
        let mut m = DxModule::default();
        m.fast_math_flags = 1;
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f16t = m.half();
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();
        let bb = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);
        let fma_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let fma_f = m.function("dx.op.tertiary.f32", fma_ty, Some(Attr::ReadNone), false);
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        let un_f = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let l16_32_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let l16_32 = m.function("dx.op.legacyF16ToF32", l16_32_ty, Some(Attr::ReadNone), false);
        let l32_16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        let l32_16 = m.function("dx.op.legacyF32ToF16", l32_16_ty, Some(Attr::ReadNone), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c7 = m.i32(7);
        let c46 = m.i32(46);
        let c93 = m.i32(93);
        let c130 = m.i32(130);
        let c131 = m.i32(131);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c217 = m.i32(217);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let off = m.bin(bb, Bin::Mul, tid, c4);
        let ld = m.call(bb, rbl_f, vec![c139, h_uav, off, iu, c1_i8, c4]);
        let raw = m.extract(bb, ld, 0);
        let f_in = m.call(bb, l16_32, vec![c131, raw]);
        let half_k = m.f32(0.5f32.to_bits());
        let quarter_k = m.f32(0.25f32.to_bits());
        let fma = m.call(bb, fma_f, vec![c46, f_in, half_k, quarter_k]);
        let sat = m.call(bb, un_f, vec![c7, fma]);
        let is_big = m.cmp(bb, 2, f_in, half_k); // OGT
        let chosen = m.select(bb, is_big, sat, f_in);
        let back = m.call(bb, l32_16, vec![c130, chosen]);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, off, iu, back, iu, iu, iu, c1_i8, c4]);
        let _ = f16t;
        m.terminate(bb, Term::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m8 half")
    }

    fn build_m8_live_range_shrink_barrier_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();
        let bb = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let bar_ty = m.func_ty(void_t, vec![i32t, i32t]);
        let bar_f = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c4 = m.i32(4);
        let c9 = m.i32(9);
        let c59 = m.i32(59);
        let c80 = m.i32(80);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c217 = m.i32(217);
        let c1_i8 = m.i8(1);
        let c2_i8 = m.i8(2);
        let c31 = m.i32(31);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(bb, bh_f, vec![c217, cb_bind, c0, fl]);
        let h_uav = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);

        let r0 = m.call(bb, cb_f, vec![c59, h_cb, c0]);
        let k_both = m.extract(bb, r0, 0);
        let k_pre = m.extract(bb, r0, 1);
        let k_post = m.extract(bb, r0, 2);

        let my_off = m.bin(bb, Bin::Mul, tid, c4);
        let pre_v = m.bin(bb, Bin::Add, k_both, k_pre);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, my_off, iu, pre_v, iu, iu, iu, c1_i8, c4]);
        let _ = m.call(bb, bar_f, vec![c80, c9]); // SYNC_THREAD_GROUP_UAV_MEMORY | SYNC_THREAD_GROUP_TYPE
        let peer = m.bin(bb, Bin::Xor, tid, c31);
        let peer_off = m.bin(bb, Bin::Mul, peer, c4);
        let ld = m.call(bb, rbl_f, vec![c139, h_uav, peer_off, iu, c1_i8, c4]);
        let pv = m.extract(bb, ld, 0);
        let s0 = m.bin(bb, Bin::Add, pv, k_both);
        let s1 = m.bin(bb, Bin::Add, s0, k_post);
        let _ = m.call(bb, bar_f, vec![c80, c9]);
        let c32 = m.i32(32);
        let out_idx = m.bin(bb, Bin::Add, tid, c32);
        let out_off = m.bin(bb, Bin::Mul, out_idx, c4);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, out_off, iu, s1, iu, iu, iu, c1_i8, c4]);
        let _ = c2;
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m8 barrier")
    }
}
