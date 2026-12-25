//! Tier-1 compute lowering from post-opt DXIL `bitcode::Module` to AIR 2.7 `AirModule`.
//!
//! Strictly conservative: returns `None` immediately on any unsupported
//! instruction, intrinsic, binding kind, or type so the caller transparently
//! falls back to the standard DXIL -> MSC pipeline.
//!
//! Iterates `dx.air_plan()` (`plan.layout`, `plan.live`, `plan.terms`,
//! `plan.edge_fast`, `plan.target_pos`, `plan.src_pos`) for exact 1:1 parity
//! with `bitcode::Module::write_with_uses`.

use std::collections::HashMap;

use super::{RootKind, TopAbSlot};
use super::bitcode::{AirModule, BinOp, CastOp, Const as AirConst, Op as AirOp, RmwOp, Term as AirTerm, Ty as AirTy, V as AirV};
use crate::emit::bitcode::{Bin, Cast, Const as DxConst, Module as DxModule, Op as DxOp, Rmw, Term as DxTerm, TypeDef as DxTypeDef, V as DxV};

/// Maximum resource descriptor heap index (`HEAP_VIEWS - 1`).
const HEAP_MAX_IDX: i32 = (1 << 21) - 1;

/// Tracked origin of a DXIL handle (`dx.op.createHandleFromBinding` /
/// `createHandleFromHeap` / `annotateHandle`).
#[derive(Debug, Clone, Copy)]
enum Handle {
    /// Root constants (`b0, space 0`) -> `%top_ab` offset 0.
    UserData,
    /// Root descriptor pointer in `top_ab` at `byte_offset`.
    RootBuf { byte_offset: u32 },
    /// Heap-indexed resource (`idx` in AIR `i32`, `kind` and `uav` from `annotateHandle`).
    Heap { idx: AirV, kind: u8, uav: bool },
}

#[derive(Debug, Clone)]
enum MappedVal {
    Val(AirV),
    /// A DXIL handle does not materialize as a value until dereferenced.
    Handle(Handle),
    /// Deferred aggregate (e.g. `cbufferLoadLegacy`, `rawBufferLoad`, `textureLoad`, `waveActiveBallot`).
    Fields(Vec<AirV>),
}

/// Lowers a post-opt compute `DxModule` into AIR 2.7 LLVM bitcode.
/// Returns `None` cleanly whenever an unsupported feature is encountered.
pub(crate) fn lower_compute_module(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
) -> Option<Vec<u8>> {
    let total_threads = tg_size[0]
        .checked_mul(tg_size[1])?
        .checked_mul(tg_size[2])?;
    if total_threads == 0 || total_threads > 1024 {
        return None;
    }

    let plan = dx.air_plan();
    if plan.layout.is_empty() {
        return None;
    }

    // Build root pointer byte-offset lookup table `(kind, space, reg) -> offset`.
    let mut root_ptrs: HashMap<(RootKind, u32, u32), u32> = HashMap::new();
    for &slot in top_ab_slots {
        if let TopAbSlot::RootPtr { kind, space, register, byte_offset } = slot {
            root_ptrs.insert((kind, space, register), byte_offset);
        }
    }

    let mut air = AirModule::new();
    let i1_ty = air.i1();
    let i8_ty = air.i8();
    let i16_ty = air.i16();
    let i32_ty = air.i32();
    let i64_ty = air.i64();
    let f16_ty = air.half();
    let f32_ty = air.f32();
    let void_ty = air.void();
    let v2i32_ty = air.vec(2, i32_ty);
    let v3i32_ty = air.vec(3, i32_ty);
    let v4i32_ty = air.vec(4, i32_ty);
    let v4f32_ty = air.vec(4, f32_ty);
    let i8_p1 = air.ptr(i8_ty, 1);
    let i8_p2 = air.ptr(i8_ty, 2);
    let i32_p1 = air.ptr(i32_ty, 1);
    let f32_p1 = air.ptr(f32_ty, 1);
    let i32_p2 = air.ptr(i32_ty, 2);
    let p1_i32_p2 = air.ptr(i32_p1, 2);
    let top_ab_s = air.opaque("struct.top_level_global_ab");
    let top_ab_p = air.ptr(top_ab_s, 2);
    let res_heap_s = air.opaque("struct.res_desc_heap_ab");
    let res_heap_p = air.ptr(res_heap_s, 2);
    let smp_heap_s = air.opaque("struct.smp_desc_heap_ab");
    let smp_heap_p = air.ptr(smp_heap_s, 2);
    let tex2d_s = air.opaque("struct._texture_2d_t");
    let tex2d_p = air.ptr(tex2d_s, 1);
    let tex2d_p2 = air.ptr(tex2d_p, 2);
    let tbuf_s = air.opaque("struct._texture_buffer_1d_t");
    let tbuf_p = air.ptr(tbuf_s, 1);
    let tbuf_p2 = air.ptr(tbuf_p, 2);
    let read_f32_ret = air.anon_struct(vec![v4f32_ty, i8_ty]);
    let read_i32_ret = air.anon_struct(vec![v4i32_ty, i8_ty]);

    // Standard compute kernel signature matching Metal shader converter ABI:
    // %0 lid, %1 tg_id, %2 tid_in_quad, %3 tid_in_tg, %4 tg_pos,
    // %5 top_ab (buffer 2), %6 res_heap (buffer 0), %7 smp_heap (buffer 1).
    air.define_entry(
        "main",
        vec![v3i32_ty, v3i32_ty, i16_ty, i32_ty, v3i32_ty, top_ab_p, res_heap_p, smp_heap_p],
    );
    let arg_lid = AirV::Arg(0);
    let arg_tg_id = AirV::Arg(1);
    let arg_tid_in_tg = AirV::Arg(3);
    let arg_top_ab = AirV::Arg(5);
    let arg_res_heap = AirV::Arg(6);

    // Map DXIL types -> AIR types (only scalars, pointers, arrays).
    let mut ty_map: Vec<Option<AirTy>> = vec![None; dx.air_types().len()];
    for (idx, td) in dx.air_types().iter().enumerate() {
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

    // Lower module globals (only live LDS addrspace(3) with no initializer).
    let mut global_map: Vec<Option<AirV>> = vec![None; dx.air_globals().len()];
    for (idx, g) in dx.air_globals().iter().enumerate() {
        if g.space != 3 || g.init.is_some() {
            // Skip dead non-LDS globals if unreferenced; bail only if used.
            continue;
        }
        let vty = ty_map[g.ty.0 as usize]?;
        let undef = match air.c_undef(vty) {
            AirV::Const(ci) => ci,
            _ => unreachable!(),
        };
        let gv = air.add_global(&g.name, vty, 3, Some(undef), true, 2);
        global_map[idx] = Some(gv);
    }

    let dx_consts = dx.air_consts();
    let dx_types = dx.air_types();
    let mut const_cache: HashMap<u32, AirV> = HashMap::new();
    let lower_const = |air: &mut AirModule, cache: &mut HashMap<u32, AirV>, ci: u32| -> Option<AirV> {
        if let Some(&v) = cache.get(&ci) {
            return Some(v);
        }
        let (cty, c) = &dx_consts[ci as usize];
        let aty = ty_map[cty.0 as usize]?;
        let av = match c {
            DxConst::Int(v) => air.const_val(aty, AirConst::Int(*v)),
            DxConst::Float(bits) => {
                if matches!(dx_types[cty.0 as usize], DxTypeDef::Half) {
                    air.const_val(aty, AirConst::Half(*bits as u16))
                } else {
                    air.const_val(aty, AirConst::Float(*bits))
                }
            }
            DxConst::Undef => air.c_undef(aty),
            DxConst::Aggregate(_) => return None,
        };
        cache.insert(ci, av);
        Some(av)
    };

    // Create AIR basic blocks strictly in `plan.layout` order.
    let dx_blocks = dx.air_blocks();
    let mut bb_map: Vec<Option<usize>> = vec![None; dx_blocks.len()];
    for &dx_bi in &plan.layout {
        bb_map[dx_bi] = Some(air.add_block());
    }

    let dx_insts = dx.air_insts();
    let dx_funcs = dx.air_funcs();
    // Convert DXIL LLVM 3.7 fast-math flag presence into LLVM VERSION=2 bitmask
    // matching MSC: `reassoc (0x80) | afn (0x40) | contract (0x20) | arcp (0x10) | nsz (0x08) = 0xf8`.
    let fast_math = if dx.air_fast_math() != 0 { 0xf8 } else { 0 };
    let mut inst_map: Vec<Option<MappedVal>> = vec![None; dx_insts.len()];

    let parse_bind_const = |v: DxV| -> Option<(u32, u32, u32)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &dx_consts[ci as usize] else { return None };
        if elts.len() < 4 {
            return None;
        }
        let get_i = |e: u32| -> Option<u32> {
            match dx_consts[e as usize].1 {
                DxConst::Int(n) => Some(n as u32),
                _ => None,
            }
        };
        Some((get_i(elts[3])?, get_i(elts[0])?, get_i(elts[2])?))
    };

    let parse_res_props = |v: DxV| -> Option<(u8, bool)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &dx_consts[ci as usize] else { return None };
        match dx_consts[*elts.first()? as usize].1 {
            DxConst::Int(n) => {
                let w = n as u32;
                Some(((w & 0xff) as u8, (w & 0x1000) != 0))
            }
            _ => None,
        }
    };

    let val_of = |air: &mut AirModule, cache: &mut HashMap<u32, AirV>, inst_map: &[Option<MappedVal>], v: DxV| -> Option<AirV> {
        match v {
            DxV::Global(gi) => global_map[gi as usize],
            DxV::Const(ci) => lower_const(air, cache, ci),
            DxV::Inst(ii) => match inst_map[ii as usize].as_ref()? {
                MappedVal::Val(av) => Some(*av),
                _ => None,
            },
            DxV::Func(_) => None,
        }
    };

    let const_u32 = |v: DxV| -> Option<u32> {
        let DxV::Const(ci) = v else { return None };
        match dx_consts[ci as usize].1 {
            DxConst::Int(n) => Some(n as u32),
            _ => None,
        }
    };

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
                let aty = ty_map[inst.ty.0 as usize]?;
                let phi = air.emit(ab, aty, AirOp::Phi(Vec::new()));
                inst_map[ii as usize] = Some(MappedVal::Val(phi));
                phi_nodes.push((dx_bi, ii, phi));
            }
        }
    }

    let resolve_buf_ptr = |air: &mut AirModule, ab: usize, h: Handle| -> Option<AirV> {
        match h {
            Handle::UserData => None,
            Handle::RootBuf { byte_offset } => {
                let base_i8 = air.emit(ab, i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg_top_ab });
                let off = air.c_i64(i64::from(byte_offset));
                let slot_i8 = air.emit(
                    ab,
                    i8_p2,
                    AirOp::Gep { inbounds: true, pointee: i8_ty, ptr: base_i8, indices: vec![off] },
                );
                let slot_p = air.emit(ab, p1_i32_p2, AirOp::Cast { op: CastOp::Bitcast, v: slot_i8 });
                Some(air.emit(ab, i32_p1, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false }))
            }
            Handle::Heap { idx, .. } => {
                let umin_f = air.declare_fn("llvm.umin.i32", i32_ty, vec![i32_ty, i32_ty], 0);
                let max_c = air.c_i32(HEAP_MAX_IDX);
                let clamped = air.emit(ab, i32_ty, AirOp::Call { func: umin_f, args: vec![idx, max_c] });
                let c24 = air.c_i32(24);
                let byte_off32 = air.emit(ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: clamped, b: c24, fast_math: 0 });
                let byte_off64 = air.emit(ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off32 });
                let heap_i8 = air.emit(ab, i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg_res_heap });
                let entry_i8 = air.emit(
                    ab,
                    i8_p2,
                    AirOp::Gep { inbounds: true, pointee: i8_ty, ptr: heap_i8, indices: vec![byte_off64] },
                );
                let entry_p = air.emit(ab, p1_i32_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
                Some(air.emit(ab, i32_p1, AirOp::Load { ptr: entry_p, align_log2: 3, volatile: false }))
            }
        }
    };

    let resolve_tex_ptr = |air: &mut AirModule, ab: usize, h: Handle, is_tbuf: bool| -> Option<AirV> {
        let Handle::Heap { idx, .. } = h else { return None };
        let umin_f = air.declare_fn("llvm.umin.i32", i32_ty, vec![i32_ty, i32_ty], 0);
        let max_c = air.c_i32(HEAP_MAX_IDX);
        let clamped = air.emit(ab, i32_ty, AirOp::Call { func: umin_f, args: vec![idx, max_c] });
        let c24 = air.c_i32(24);
        let byte_off32 = air.emit(ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: clamped, b: c24, fast_math: 0 });
        let byte_off64 = air.emit(ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off32 });
        let heap_i8 = air.emit(ab, i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg_res_heap });
        let entry_i8 = air.emit(
            ab,
            i8_p2,
            AirOp::Gep { inbounds: true, pointee: i8_ty, ptr: heap_i8, indices: vec![byte_off64] },
        );
        let c8 = air.c_i64(8);
        let tex_i8 = air.emit(
            ab,
            i8_p2,
            AirOp::Gep { inbounds: true, pointee: i8_ty, ptr: entry_i8, indices: vec![c8] },
        );
        if is_tbuf {
            let slot_p = air.emit(ab, tbuf_p2, AirOp::Cast { op: CastOp::Bitcast, v: tex_i8 });
            Some(air.emit(ab, tbuf_p, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false }))
        } else {
            let slot_p = air.emit(ab, tex2d_p2, AirOp::Cast { op: CastOp::Bitcast, v: tex_i8 });
            Some(air.emit(ab, tex2d_p, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false }))
        }
    };

    // Main instruction lowering pass over live instructions in `plan.layout`.
    for &dx_bi in &plan.layout {
        let ab = bb_map[dx_bi]?;
        for &ii in &dx_blocks[dx_bi].body {
            if !plan.live[ii as usize] {
                continue;
            }
            let inst = &dx_insts[ii as usize];
            let mapped = match &inst.op {
                DxOp::Bin(op, a, b_) => {
                    let aty = ty_map[inst.ty.0 as usize]?;
                    let aa = val_of(&mut air, &mut const_cache, &inst_map, *a)?;
                    let bb = val_of(&mut air, &mut const_cache, &inst_map, *b_)?;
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
                        fast_math
                    } else {
                        0
                    };
                    MappedVal::Val(air.emit(ab, aty, AirOp::Bin { op: aop, a: aa, b: bb, fast_math: fm }))
                }
                DxOp::Cast(op, v) => {
                    let aty = ty_map[inst.ty.0 as usize]?;
                    let av = val_of(&mut air, &mut const_cache, &inst_map, *v)?;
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
                    MappedVal::Val(air.emit(ab, aty, AirOp::Cast { op: aop, v: av }))
                }
                DxOp::Cmp(pred, a, b_) => {
                    let aa = val_of(&mut air, &mut const_cache, &inst_map, *a)?;
                    let bb = val_of(&mut air, &mut const_cache, &inst_map, *b_)?;
                    MappedVal::Val(air.emit(ab, i1_ty, AirOp::Cmp { pred: *pred, a: aa, b: bb }))
                }
                DxOp::Select(c, t, f) => {
                    let aty = ty_map[inst.ty.0 as usize]?;
                    let cc = val_of(&mut air, &mut const_cache, &inst_map, *c)?;
                    let tt = val_of(&mut air, &mut const_cache, &inst_map, *t)?;
                    let ff = val_of(&mut air, &mut const_cache, &inst_map, *f)?;
                    MappedVal::Val(air.emit(ab, aty, AirOp::Select { cond: cc, t: tt, f: ff }))
                }
                DxOp::Extract(agg, idx) => match *agg {
                    DxV::Inst(ai) => match inst_map[ai as usize].as_ref()? {
                        MappedVal::Fields(fields) => MappedVal::Val(*fields.get(*idx as usize)?),
                        MappedVal::Val(av) => {
                            let aty = ty_map[inst.ty.0 as usize]?;
                            MappedVal::Val(air.emit(ab, aty, AirOp::ExtractValue { agg: *av, idx: *idx }))
                        }
                        MappedVal::Handle(_) => return None,
                    },
                    _ => return None,
                },
                DxOp::Gep(pointee, ptr, idxs) => {
                    let aty = ty_map[inst.ty.0 as usize]?;
                    let pty = ty_map[pointee.0 as usize]?;
                    let ap = val_of(&mut air, &mut const_cache, &inst_map, *ptr)?;
                    let mut aidxs = Vec::with_capacity(idxs.len());
                    for &ix in idxs {
                        aidxs.push(val_of(&mut air, &mut const_cache, &inst_map, ix)?);
                    }
                    MappedVal::Val(air.emit(ab, aty, AirOp::Gep { inbounds: false, pointee: pty, ptr: ap, indices: aidxs }))
                }
                DxOp::Load(ptr) => {
                    let aty = ty_map[inst.ty.0 as usize]?;
                    let ap = val_of(&mut air, &mut const_cache, &inst_map, *ptr)?;
                    MappedVal::Val(air.emit(ab, aty, AirOp::Load { ptr: ap, align_log2: 2, volatile: false }))
                }
                DxOp::Store(ptr, v) => {
                    let ap = val_of(&mut air, &mut const_cache, &inst_map, *ptr)?;
                    let av = val_of(&mut air, &mut const_cache, &inst_map, *v)?;
                    MappedVal::Val(air.emit(ab, void_ty, AirOp::Store { ptr: ap, val: av, align_log2: 2, volatile: false }))
                }
                DxOp::AtomicRmw(rmw, ptr, v) => {
                    let aty = ty_map[inst.ty.0 as usize]?;
                    let ap = val_of(&mut air, &mut const_cache, &inst_map, *ptr)?;
                    let av = val_of(&mut air, &mut const_cache, &inst_map, *v)?;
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
                    MappedVal::Val(air.emit(
                        ab,
                        aty,
                        AirOp::AtomicRmw { op: aop, ptr: ap, val: av, ordering: 6, scope: 1 },
                    ))
                }
                DxOp::CmpXchg(ptr, cmp, new) => {
                    let aty = air.anon_struct(vec![i32_ty, i1_ty]);
                    let ap = val_of(&mut air, &mut const_cache, &inst_map, *ptr)?;
                    let ac = val_of(&mut air, &mut const_cache, &inst_map, *cmp)?;
                    let an = val_of(&mut air, &mut const_cache, &inst_map, *new)?;
                    MappedVal::Val(air.emit(
                        ab,
                        aty,
                        AirOp::CmpXchg { ptr: ap, cmp: ac, new: an, succ_order: 6, fail_order: 6, scope: 1 },
                    ))
                }
                DxOp::Call(fi, args) => {
                    let fname = &dx_funcs[*fi as usize].name;
                    let opcode = const_u32(*args.first()?)?;
                    match (fname.as_str(), opcode) {
                        // createHandleFromBinding(217, bind, idx, nonUniform)
                        ("dx.op.createHandleFromBinding", 217) => {
                            let (kind, reg, space) = parse_bind_const(*args.get(1)?)?;
                            let idx_v = const_u32(*args.get(2)?)?;
                            if idx_v != reg && idx_v != 0 {
                                return None;
                            }
                            let rk = match kind {
                                0 => RootKind::Srv,
                                1 => RootKind::Uav,
                                2 => RootKind::Cbv,
                                _ => return None,
                            };
                            if rk == RootKind::Cbv && space == 0 && reg == 0 {
                                MappedVal::Handle(Handle::UserData)
                            } else if let Some(&byte_offset) = root_ptrs.get(&(rk, space, reg)) {
                                MappedVal::Handle(Handle::RootBuf { byte_offset })
                            } else {
                                return None;
                            }
                        }
                        // createHandleFromHeap(218, idx, isSampler, nonUniform)
                        ("dx.op.createHandleFromHeap", 218) => {
                            let is_sampler = const_u32(*args.get(2)?)? != 0;
                            if is_sampler {
                                return None;
                            }
                            let idx = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            MappedVal::Handle(Handle::Heap { idx, kind: 0, uav: false })
                        }
                        // annotateHandle(216, handle, props)
                        ("dx.op.annotateHandle", 216) => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let mut h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            if let Handle::Heap { ref mut kind, ref mut uav, .. } = h {
                                let (k, u) = parse_res_props(*args.get(2)?)?;
                                *kind = k;
                                *uav = u;
                            }
                            MappedVal::Handle(h)
                        }
                        // threadIdInGroup(95, comp)
                        ("dx.op.threadIdInGroup.i32", 95) => {
                            let comp = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::ExtractElement { vec: arg_lid, idx: comp }))
                        }
                        // groupId(94, comp)
                        ("dx.op.groupId.i32", 94) => {
                            let comp = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::ExtractElement { vec: arg_tg_id, idx: comp }))
                        }
                        // threadId(93, comp) = tg_id[comp] * tg_size[comp] + lid[comp]
                        ("dx.op.threadId.i32", 93) => {
                            let comp_i = const_u32(*args.get(1)?)? as usize;
                            if comp_i >= 3 {
                                return None;
                            }
                            let comp = air.c_i32(comp_i as i32);
                            let gid = air.emit(ab, i32_ty, AirOp::ExtractElement { vec: arg_tg_id, idx: comp });
                            let lid = air.emit(ab, i32_ty, AirOp::ExtractElement { vec: arg_lid, idx: comp });
                            let tgs = air.c_u32(tg_size[comp_i]);
                            let base = air.emit(ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: gid, b: tgs, fast_math: 0 });
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: base, b: lid, fast_math: 0 }))
                        }
                        // flattenedThreadIdInGroup(96)
                        ("dx.op.flattenedThreadIdInGroup.i32", 96) => MappedVal::Val(arg_tid_in_tg),
                        // cbufferLoadLegacy(59, handle, row) on user_data (b0, space 0)
                        ("dx.op.cbufferLoadLegacy.i32", 59) => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let Some(MappedVal::Handle(Handle::UserData)) = inst_map[hi as usize].as_ref() else {
                                return None;
                            };
                            let row = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let c4 = air.c_i32(4);
                            let dw_base = air.emit(ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: row, b: c4, fast_math: 0 });
                            let base_p = air.emit(ab, i32_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg_top_ab });
                            let mut fields = Vec::with_capacity(4);
                            for k in 0..4i32 {
                                let ck = air.c_i32(k);
                                let dw = air.emit(ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: dw_base, b: ck, fast_math: 0 });
                                let dw64 = air.emit(ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: dw });
                                let gep = air.emit(ab, i32_p2, AirOp::Gep { inbounds: false, pointee: i32_ty, ptr: base_p, indices: vec![dw64] });
                                fields.push(air.emit(ab, i32_ty, AirOp::Load { ptr: gep, align_log2: 2, volatile: false }));
                            }
                            MappedVal::Fields(fields)
                        }
                        // rawBufferLoad(139, handle, index, elemOff, mask, align)
                        (n, 139) if n == "dx.op.rawBufferLoad.i32" || n == "dx.op.rawBufferLoad.f32" => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                return None;
                            }
                            let is_f32 = n.ends_with(".f32");
                            let idx = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let elem_off = args.get(3).copied()?;
                            if !matches!(elem_off, DxV::Const(ci) if matches!(dx_consts[ci as usize].1, DxConst::Undef)) {
                                return None;
                            }
                            let mask = const_u32(*args.get(4)?)? as u8;
                            let ptr_i32 = resolve_buf_ptr(&mut air, ab, h)?;
                            let ptr_b = air.emit(ab, i8_p1, AirOp::Cast { op: CastOp::Bitcast, v: ptr_i32 });
                            let base64 = air.emit(ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx });
                            let elem_ty = if is_f32 { f32_ty } else { i32_ty };
                            let elem_p1 = if is_f32 { f32_p1 } else { i32_p1 };
                            let mut fields = Vec::with_capacity(5);
                            for k in 0..4usize {
                                if (mask & (1 << k)) == 0 {
                                    fields.push(air.c_undef(elem_ty));
                                    continue;
                                }
                                let off = if k == 0 {
                                    base64
                                } else {
                                    let ck = air.c_i64((k as i64) * 4);
                                    air.emit(ab, i64_ty, AirOp::Bin { op: BinOp::Add, a: base64, b: ck, fast_math: 0 })
                                };
                                let p_i8 = air.emit(ab, i8_p1, AirOp::Gep { inbounds: false, pointee: i8_ty, ptr: ptr_b, indices: vec![off] });
                                let p_el = air.emit(ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                fields.push(air.emit(ab, elem_ty, AirOp::Load { ptr: p_el, align_log2: 2, volatile: false }));
                            }
                            fields.push(air.c_i32(0));
                            MappedVal::Fields(fields)
                        }
                        // rawBufferStore(140, handle, index, elemOff, v0..v3, mask, align)
                        (n, 140) if n == "dx.op.rawBufferStore.i32" || n == "dx.op.rawBufferStore.f32" => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                return None;
                            }
                            let is_f32 = n.ends_with(".f32");
                            let idx = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let elem_off = args.get(3).copied()?;
                            if !matches!(elem_off, DxV::Const(ci) if matches!(dx_consts[ci as usize].1, DxConst::Undef)) {
                                return None;
                            }
                            let mask = const_u32(*args.get(8)?)? as u8;
                            let ptr_i32 = resolve_buf_ptr(&mut air, ab, h)?;
                            let ptr_b = air.emit(ab, i8_p1, AirOp::Cast { op: CastOp::Bitcast, v: ptr_i32 });
                            let base64 = air.emit(ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx });
                            let elem_p1 = if is_f32 { f32_p1 } else { i32_p1 };
                            for k in 0..4usize {
                                if (mask & (1 << k)) == 0 {
                                    continue;
                                }
                                let v = val_of(&mut air, &mut const_cache, &inst_map, *args.get(4 + k)?)?;
                                let off = if k == 0 {
                                    base64
                                } else {
                                    let ck = air.c_i64((k as i64) * 4);
                                    air.emit(ab, i64_ty, AirOp::Bin { op: BinOp::Add, a: base64, b: ck, fast_math: 0 })
                                };
                                let p_i8 = air.emit(ab, i8_p1, AirOp::Gep { inbounds: false, pointee: i8_ty, ptr: ptr_b, indices: vec![off] });
                                let p_el = air.emit(ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                air.emit(ab, void_ty, AirOp::Store { ptr: p_el, val: v, align_log2: 2, volatile: false });
                            }
                            MappedVal::Val(air.c_i32(0))
                        }
                        // atomicBinOp.i32(78, handle, op, c0, c1, c2, val) on raw buffer
                        ("dx.op.atomicBinOp.i32", 78) => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11, .. }) {
                                return None;
                            }
                            let atom_op = const_u32(*args.get(2)?)?;
                            // Only handle raw buffer (c1 and c2 undef).
                            if !matches!(args.get(4), Some(DxV::Const(ci)) if matches!(dx_consts[*ci as usize].1, DxConst::Undef)) {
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
                                // `air.atomic.global.xchg.s.i32` is not lowered on Apple GPUs; fall back.
                                _ => return None,
                            };
                            let byte_off = val_of(&mut air, &mut const_cache, &inst_map, *args.get(3)?)?;
                            let val = val_of(&mut air, &mut const_cache, &inst_map, *args.get(6)?)?;
                            let ptr_i32 = resolve_buf_ptr(&mut air, ab, h)?;
                            let ptr_b = air.emit(ab, i8_p1, AirOp::Cast { op: CastOp::Bitcast, v: ptr_i32 });
                            let off64 = air.emit(ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off });
                            let p_i8 = air.emit(ab, i8_p1, AirOp::Gep { inbounds: false, pointee: i8_ty, ptr: ptr_b, indices: vec![off64] });
                            let p_i32 = air.emit(ab, i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                            let c0 = air.c_i32(0); // memory_order_relaxed
                            let c2 = air.c_i32(2); // device scope (matches MSC)
                            let t = air.c_i1(true); // volatile/device-visible (matches MSC)
                            let fn_id = air.declare_fn(air_name, i32_ty, vec![i32_p1, i32_ty, i32_ty, i32_ty, i1_ty], 0);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, val, c0, c2, t] }))
                        }
                        // barrier(80, mode): bit 1 = SyncThreadGroup, bit 2 = UAVFenceGlobal,
                        // bit 4 = UAVFenceThreadGroup, bit 8 = TGSMFence.
                        ("dx.op.barrier", 80) => {
                            let mode = const_u32(*args.get(1)?)?;
                            let c0 = air.c_i32(0);
                            let c1 = air.c_i32(1);
                            let c2 = air.c_i32(2);
                            let c3 = air.c_i32(3);
                            let c4 = air.c_i32(4);
                            let c5 = air.c_i32(5);
                            let c7 = air.c_i32(7);
                            if (mode & 2) != 0 {
                                let fence = air.declare_fn("air.atomic.fence", void_ty, vec![i32_ty, i32_ty, i32_ty], 2);
                                air.emit(ab, void_ty, AirOp::Call { func: fence, args: vec![c7, c4, c3] });
                            } else if (mode & 4) != 0 {
                                let fence = air.declare_fn("air.atomic.fence", void_ty, vec![i32_ty, i32_ty, i32_ty], 2);
                                air.emit(ab, void_ty, AirOp::Call { func: fence, args: vec![c5, c4, c3] });
                            }
                            if (mode & 1) != 0 {
                                let wg = air.declare_fn("air.wg.barrier", void_ty, vec![i32_ty, i32_ty], 2);
                                let mem_flags = if (mode & 8) != 0 { c2 } else { c0 };
                                air.emit(ab, void_ty, AirOp::Call { func: wg, args: vec![mem_flags, c1] });
                            }
                            MappedVal::Val(c0)
                        }
                        // textureLoad(66, handle, mip, c0, c1, c2, o0, o1, o2) for 2D textures
                        (n, 66) if n == "dx.op.textureLoad.f32" || n == "dx.op.textureLoad.i32" => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            let Handle::Heap { kind: 2, uav, .. } = h else { return None };
                            // Bail on 2D-array slice coord (`c2`) or texel offsets (`o0..o2`) in Tier 1.
                            for arg_idx in 5..9 {
                                if let Some(DxV::Const(ci)) = args.get(arg_idx) {
                                    if !matches!(dx_consts[*ci as usize].1, DxConst::Undef) {
                                        return None;
                                    }
                                } else if args.get(arg_idx).is_some() {
                                    return None;
                                }
                            }
                            let is_i32 = n.ends_with(".i32");
                            let tex = resolve_tex_ptr(&mut air, ab, h, false)?;
                            let mip = match args.get(2).copied()? {
                                DxV::Const(ci) if matches!(dx_consts[ci as usize].1, DxConst::Undef) => air.c_i32(0),
                                other => val_of(&mut air, &mut const_cache, &inst_map, other)?,
                            };
                            let cx = val_of(&mut air, &mut const_cache, &inst_map, *args.get(3)?)?;
                            let cy = val_of(&mut air, &mut const_cache, &inst_map, *args.get(4)?)?;
                            let c0 = air.c_i32(0);
                            let c1 = air.c_i32(1);
                            let v2u = air.c_undef(v2i32_ty);
                            let coord0 = air.emit(ab, v2i32_ty, AirOp::InsertElement { vec: v2u, elt: cx, idx: c0 });
                            let coord = air.emit(ab, v2i32_ty, AirOp::InsertElement { vec: coord0, elt: cy, idx: c1 });
                            let (air_name, rty, vty, ety) = if is_i32 {
                                ("air.read_texture_2d.s.v4i32", read_i32_ret, v4i32_ty, i32_ty)
                            } else {
                                ("air.read_texture_2d.v4f32", read_f32_ret, v4f32_ty, f32_ty)
                            };
                            let acc = air.c_i32(if uav { 3 } else { 0 });
                            let fn_id = air.declare_fn(air_name, rty, vec![tex2d_p, v2i32_ty, i32_ty, i32_ty], 1);
                            let res = air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tex, coord, mip, acc] });
                            let vec4 = air.emit(ab, vty, AirOp::ExtractValue { agg: res, idx: 0 });
                            let mut fields = Vec::with_capacity(5);
                            for k in 0..4i32 {
                                let ck = air.c_i32(k);
                                fields.push(air.emit(ab, ety, AirOp::ExtractElement { vec: vec4, idx: ck }));
                            }
                            fields.push(c0);
                            MappedVal::Fields(fields)
                        }
                        // textureStore(67, handle, c0, c1, c2, v0..v3, mask) for 2D textures
                        (n, 67) if n == "dx.op.textureStore.f32" || n == "dx.op.textureStore.i32" => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            let Handle::Heap { kind: 2, .. } = h else { return None };
                            if let Some(DxV::Const(ci)) = args.get(4) {
                                if !matches!(dx_consts[*ci as usize].1, DxConst::Undef) {
                                    return None;
                                }
                            } else if args.get(4).is_some() {
                                return None;
                            }
                            let is_i32 = n.ends_with(".i32");
                            let tex = resolve_tex_ptr(&mut air, ab, h, false)?;
                            let cx = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let cy = val_of(&mut air, &mut const_cache, &inst_map, *args.get(3)?)?;
                            let c0 = air.c_i32(0);
                            let c1 = air.c_i32(1);
                            let v2u = air.c_undef(v2i32_ty);
                            let coord0 = air.emit(ab, v2i32_ty, AirOp::InsertElement { vec: v2u, elt: cx, idx: c0 });
                            let coord = air.emit(ab, v2i32_ty, AirOp::InsertElement { vec: coord0, elt: cy, idx: c1 });
                            let (air_name, vty) = if is_i32 {
                                ("air.write_texture_2d.s.v4i32", v4i32_ty)
                            } else {
                                ("air.write_texture_2d.v4f32", v4f32_ty)
                            };
                            let mut val_vec = air.c_undef(vty);
                            for k in 0..4usize {
                                let vk = val_of(&mut air, &mut const_cache, &inst_map, *args.get(5 + k)?)?;
                                let ck = air.c_i32(k as i32);
                                val_vec = air.emit(ab, vty, AirOp::InsertElement { vec: val_vec, elt: vk, idx: ck });
                            }
                            let c3 = air.c_i32(3); // read_write access flag (matches MSC)
                            let fn_id = air.declare_fn(air_name, void_ty, vec![tex2d_p, v2i32_ty, vty, i32_ty, i32_ty], 1);
                            air.emit(ab, void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, val_vec, c0, c3] });
                            MappedVal::Val(c0)
                        }
                        // bufferLoad(68, handle, index, undef) for typed 1D texture buffer
                        (n, 68) if n == "dx.op.bufferLoad.f32" || n == "dx.op.bufferLoad.i32" => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            let Handle::Heap { kind: 10, uav, .. } = h else { return None };
                            let is_i32 = n.ends_with(".i32");
                            let tbuf = resolve_tex_ptr(&mut air, ab, h, true)?;
                            let idx = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let c0 = air.c_i32(0);
                            let (air_name, rty, vty, ety) = if is_i32 {
                                ("air.read_texture_buffer_1d.s.v4i32", read_i32_ret, v4i32_ty, i32_ty)
                            } else {
                                ("air.read_texture_buffer_1d.v4f32", read_f32_ret, v4f32_ty, f32_ty)
                            };
                            let acc = air.c_i32(if uav { 3 } else { 0 });
                            let fn_id = air.declare_fn(air_name, rty, vec![tbuf_p, i32_ty, i32_ty], 1);
                            let res = air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tbuf, idx, acc] });
                            let vec4 = air.emit(ab, vty, AirOp::ExtractValue { agg: res, idx: 0 });
                            let mut fields = Vec::with_capacity(5);
                            for k in 0..4i32 {
                                let ck = air.c_i32(k);
                                fields.push(air.emit(ab, ety, AirOp::ExtractElement { vec: vec4, idx: ck }));
                            }
                            fields.push(c0);
                            MappedVal::Fields(fields)
                        }
                        // bufferStore(69, handle, index, undef, v0..v3, mask) for typed 1D texture buffer
                        (n, 69) if n == "dx.op.bufferStore.f32" || n == "dx.op.bufferStore.i32" => {
                            let DxV::Inst(hi) = *args.get(1)? else { return None };
                            let h = match inst_map[hi as usize].as_ref()? {
                                MappedVal::Handle(h) => *h,
                                _ => return None,
                            };
                            let Handle::Heap { kind: 10, .. } = h else { return None };
                            let is_i32 = n.ends_with(".i32");
                            let tbuf = resolve_tex_ptr(&mut air, ab, h, true)?;
                            let idx = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let c0 = air.c_i32(0);
                            let (air_name, vty) = if is_i32 {
                                ("air.write_texture_buffer_1d.s.v4i32", v4i32_ty)
                            } else {
                                ("air.write_texture_buffer_1d.v4f32", v4f32_ty)
                            };
                            let mut val_vec = air.c_undef(vty);
                            for k in 0..4usize {
                                let vk = val_of(&mut air, &mut const_cache, &inst_map, *args.get(4 + k)?)?;
                                let ck = air.c_i32(k as i32);
                                val_vec = air.emit(ab, vty, AirOp::InsertElement { vec: val_vec, elt: vk, idx: ck });
                            }
                            let c3 = air.c_i32(3); // read_write access flag (matches MSC)
                            let fn_id = air.declare_fn(air_name, void_ty, vec![tbuf_p, i32_ty, vty, i32_ty], 1);
                            air.emit(ab, void_ty, AirOp::Call { func: fn_id, args: vec![tbuf, idx, val_vec, c3] });
                            MappedVal::Val(c0)
                        }
                        // unary float math (`dx.op.unary.f32`)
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
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let fn_id = air.declare_fn(air_name, f32_ty, vec![f32_ty], 0);
                            MappedVal::Val(air.emit(ab, f32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                        }
                        // binary float/half/int min/max
                        ("dx.op.binary.f32", op) => {
                            let air_name = match op {
                                35 => "air.fast_fmax.f32",
                                36 => "air.fast_fmin.f32",
                                _ => return None,
                            };
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let a1 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let fn_id = air.declare_fn(air_name, f32_ty, vec![f32_ty, f32_ty], 0);
                            MappedVal::Val(air.emit(ab, f32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                        }
                        ("dx.op.binary.f16", op) => {
                            let air_name = match op {
                                35 => "air.fast_fmax.f16",
                                36 => "air.fast_fmin.f16",
                                _ => return None,
                            };
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let a1 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let fn_id = air.declare_fn(air_name, f16_ty, vec![f16_ty, f16_ty], 0);
                            MappedVal::Val(air.emit(ab, f16_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                        }
                        ("dx.op.binary.i32", op) => {
                            let air_name = match op {
                                37 => "llvm.smax.i32",
                                38 => "llvm.smin.i32",
                                39 => "llvm.umax.i32",
                                40 => "llvm.umin.i32",
                                _ => return None,
                            };
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let a1 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let fn_id = air.declare_fn(air_name, i32_ty, vec![i32_ty, i32_ty], 0);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                        }
                        // tertiary FMA (`dx.op.tertiary.f32`, 46)
                        ("dx.op.tertiary.f32", 46) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let a1 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let a2 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(3)?)?;
                            let fn_id = air.declare_fn("air.fma.f32", f32_ty, vec![f32_ty, f32_ty, f32_ty], 0);
                            MappedVal::Val(air.emit(ab, f32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1, a2] }))
                        }
                        // unaryBits (`dx.op.unaryBits.i32`)
                        ("dx.op.unaryBits.i32", 30) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let fn_id = air.declare_fn("air.reverse_bits.i32", i32_ty, vec![i32_ty], 0);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                        }
                        ("dx.op.unaryBits.i32", 31) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let fn_id = air.declare_fn("air.popcount.i32", i32_ty, vec![i32_ty], 0);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                        }
                        ("dx.op.unaryBits.i32", 32) => {
                            // DXIL FirstbitLo: index of lowest set bit, or -1 (0xffffffff) when x == 0.
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let c0 = air.c_i32(0);
                            let cm1 = air.c_i32(-1);
                            let is_zero = air.emit(ab, i1_ty, AirOp::Cmp { pred: 32, a: a0, b: c0 }); // ICMP_EQ = 32
                            let fn_id = air.declare_fn("air.ctz.i32", i32_ty, vec![i32_ty, i1_ty], 1);
                            let f = air.c_i1(false);
                            let ctz = air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0, f] });
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Select { cond: is_zero, t: cm1, f: ctz }))
                        }
                        ("dx.op.unaryBits.i32", 33) => {
                            // DXIL FirstbitHi: index of highest set bit (31 - clz), or -1 when x == 0.
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let c0 = air.c_i32(0);
                            let c31 = air.c_i32(31);
                            let cm1 = air.c_i32(-1);
                            let is_zero = air.emit(ab, i1_ty, AirOp::Cmp { pred: 32, a: a0, b: c0 }); // ICMP_EQ = 32
                            let fn_id = air.declare_fn("air.clz.i32", i32_ty, vec![i32_ty, i1_ty], 1);
                            let f = air.c_i1(false);
                            let clz = air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0, f] });
                            let pos = air.emit(ab, i32_ty, AirOp::Bin { op: BinOp::Sub, a: c31, b: clz, fast_math: 0 });
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Select { cond: is_zero, t: cm1, f: pos }))
                        }
                        // waveReadLaneFirst (118)
                        ("dx.op.waveReadLaneFirst.i32", 118) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let fn_id = air.declare_fn("air.simd_broadcast_first.u.i32", i32_ty, vec![i32_ty], 2);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                        }
                        // waveReadLaneAt (117)
                        ("dx.op.waveReadLaneAt.i32", 117) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let lane32 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(2)?)?;
                            let lane16 = air.emit(ab, i16_ty, AirOp::Cast { op: CastOp::Trunc, v: lane32 });
                            let fn_id = air.declare_fn("air.simd_shuffle.u.i32", i32_ty, vec![i32_ty, i16_ty], 2);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0, lane16] }))
                        }
                        // waveActiveBallot (116) -> {i32, 0, 0, 0}
                        ("dx.op.waveActiveBallot", 116) => {
                            let pred = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let fn_id = air.declare_fn("air.simd_ballot.i32", i32_ty, vec![i1_ty], 2);
                            let mask = air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![pred] });
                            let z = air.c_i32(0);
                            MappedVal::Fields(vec![mask, z, z, z])
                        }
                        // waveActiveBit.i32 (120): 1 = OR
                        ("dx.op.waveActiveBit.i32", 120) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let op_k = const_u32(*args.get(2)?)?;
                            let air_name = match op_k {
                                1 => "air.simd_or.u.i32",
                                _ => return None,
                            };
                            let fn_id = air.declare_fn(air_name, i32_ty, vec![i32_ty], 2);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                        }
                        // waveActiveOp.i32/f32 (119)
                        ("dx.op.waveActiveOp.i32", 119) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let op_k = const_u32(*args.get(2)?)?;
                            let air_name = match op_k {
                                0 => "air.simd_sum.u.i32",
                                _ => return None,
                            };
                            let fn_id = air.declare_fn(air_name, i32_ty, vec![i32_ty], 2);
                            MappedVal::Val(air.emit(ab, i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                        }
                        ("dx.op.waveActiveOp.f32", 119) => {
                            let a0 = val_of(&mut air, &mut const_cache, &inst_map, *args.get(1)?)?;
                            let op_k = const_u32(*args.get(2)?)?;
                            let air_name = match op_k {
                                0 => "air.simd_sum.f32",
                                2 => "air.simd_min.f32",
                                _ => return None,
                            };
                            let fn_id = air.declare_fn(air_name, f32_ty, vec![f32_ty], 2);
                            MappedVal::Val(air.emit(ab, f32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                        }
                        // Anything else -> clean fallback to DXIL -> MSC.
                        _ => return None,
                    }
                }
                DxOp::Phi(_) => unreachable!("phis handled in pre-pass"),
            };
            inst_map[ii as usize] = Some(mapped);
        }

        let term = match plan.terms[dx_bi]? {
            DxTerm::Ret => AirTerm::Ret,
            DxTerm::Br(t) => AirTerm::Br(plan.target_pos[t] as usize),
            DxTerm::CondBr(c, t, f) => {
                let cc = val_of(&mut air, &mut const_cache, &inst_map, c)?;
                AirTerm::CondBr(cc, plan.target_pos[t] as usize, plan.target_pos[f] as usize)
            }
        };
        air.terminate(ab, term);
    }

    // Fill in PHI incoming lists using `plan.edge_fast` and `plan.src_pos`.
    for (dx_bi, ii, phi) in phi_nodes {
        let DxOp::Phi(incoming) = &dx_insts[ii as usize].op else { continue };
        let mut pairs = Vec::with_capacity(incoming.len());
        for &(v, pred_bb) in incoming.iter().filter(|&&(_, pb)| plan.edge_fast(pb, dx_bi)) {
            let av = val_of(&mut air, &mut const_cache, &inst_map, v)?;
            pairs.push((av, plan.src_pos[pred_bb] as usize));
        }
        air.set_phi_incoming(phi, pairs);
    }

    // Kernel argument metadata matching Metal shader converter's exact layout.
    let c0 = air.c_i32(0);
    let c1 = air.c_i32(1);
    let c2 = air.c_i32(2);
    let c3 = air.c_i32(3);
    let c4 = air.c_i32(4);
    let c5 = air.c_i32(5);
    let c6 = air.c_i32(6);
    let c7 = air.c_i32(7);
    let empty = air.md_node(vec![]);
    let mk_sys = |air: &mut AirModule, idx: AirV, kind: &str, ty_name: &str, name: &str| {
        let v = air.md_val(i32_ty, idx);
        let s1 = air.md_str(kind);
        let s2 = air.md_str("air.arg_type_name");
        let s3 = air.md_str(ty_name);
        let s4 = air.md_str("air.arg_name");
        let s5 = air.md_str(name);
        air.md_node(vec![Some(v), Some(s1), Some(s2), Some(s3), Some(s4), Some(s5)])
    };
    let a0 = mk_sys(&mut air, c0, "air.thread_position_in_threadgroup", "uint3", "lid");
    let a1 = mk_sys(&mut air, c1, "air.threadgroup_position_in_grid", "uint3", "tg_id");
    let a2 = mk_sys(&mut air, c2, "air.thread_index_in_quadgroup", "ushort", "tid_in_quad");
    let a3 = mk_sys(&mut air, c3, "air.thread_index_in_threadgroup", "uint", "tid_in_tg");
    let a4 = mk_sys(&mut air, c4, "air.threadgroup_position_in_grid", "uint3", "tg_pos");

    let mk_ab = |air: &mut AirModule, idx: AirV, loc: AirV, name: &str| {
        let vi = air.md_val(i32_ty, idx);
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
    let a5 = mk_ab(&mut air, c5, c2, "struct.top_level_global_ab");
    let a6 = mk_ab(&mut air, c6, c0, "struct.res_desc_heap_ab");
    let a7 = mk_ab(&mut air, c7, c1, "struct.smp_desc_heap_ab");

    air.finish_kernel_metadata(total_threads, vec![a0, a1, a2, a3, a4, a5, a6, a7]);
    Some(air.write())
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
            assert!(
                out.status.success(),
                "llvm-dis failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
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

        // Kernel 2: reads input[tid] from root SRV 0, writes FirstbitLo (32) and FirstbitHi (33) pairs to root UAV 0.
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
        let bc2 = lower_compute_module(&m2, [8, 1, 1], &slots2).expect("lower fixture 2 (firstbit+barrier)");
        let mtlb2 = super::super::metallib::build_mtlb(&bc2, "main");
        std::fs::write(dir.join("firstbit_check.metallib"), &mtlb2).unwrap();
    }
}
