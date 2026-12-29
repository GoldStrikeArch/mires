//! Inter-procedural identity-free array parameter analysis.
//!
//! Computes the per-function bitmask (bits `0..64`) of parameters proven never to observe pointer
//! identity (`===`, `ptr_eq`, `addr`, `offset_from`, `unwindow`, `dealloc`, `transmute`, or escape
//! via return/global/opaque call), enabling zero-Proxy `TypedArray.prototype.subarray` views for
//! `&[E; N]` chunks passed into pure leaf helpers.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, DropGlue, ItemId, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{RepresentationCandidate, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use super::boxes::{canonicalize_field_ref_deps, FieldRefCallDep, FieldRefParamSummary};
use super::chunk_shape::{
    is_chunk_elem_deref_index_path, is_pure_value_ty, is_same_chunk_slice, same_scalar_ptr_family,
    step_chunk_agg_common_op, step_chunk_agg_ref_use, step_chunk_field_ref_use, ChunkFieldPath,
    ChunkTracked, ChunkUseSite, ChunkWindowWorklist,
};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

#[derive(Clone, Copy)]
enum IdFreeUse<'a> {
    Op(&'a mires_jir_ssa::repr::Op),
    EdgeArg(ValueId),
    Return,
    Escape,
}

impl<'a> IdFreeUse<'a> {
    fn as_chunk_site(self) -> ChunkUseSite<'a> {
        match self {
            Self::Op(op) => ChunkUseSite::Op(op),
            Self::EdgeArg(param) => ChunkUseSite::EdgeArg(param),
            Self::Return | Self::Escape => ChunkUseSite::Escape,
        }
    }
}

struct IdFreeFnUses<'a> {
    func: &'a Func,
    interns: &'a Interns,
    pod_flat: Option<&'a PodFlatPlan>,
    val_uses: Vec<Vec<IdFreeUse<'a>>>,
    cell_uses: Vec<Vec<&'a mires_jir_ssa::repr::Op>>,
}

impl<'a> IdFreeFnUses<'a> {
    fn build(func: &'a Func, interns: &'a Interns, pod_flat: Option<&'a PodFlatPlan>) -> Self {
        let mut val_uses: Vec<Vec<IdFreeUse<'a>>> = vec![Vec::new(); func.values.len()];
        let mut cell_uses: Vec<Vec<&'a mires_jir_ssa::repr::Op>> =
            vec![Vec::new(); func.cells.len()];
        let push_edge =
            |val_uses: &mut [Vec<IdFreeUse<'a>>], target_id: RBlockId, args: &[ValueId]| {
                let target = &func.blocks[target_id];
                for (arg, param) in args.iter().zip(target.params.iter()) {
                    val_uses[arg.0 as usize].push(IdFreeUse::EdgeArg(*param));
                }
            };
        for block in &func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|v| {
                    val_uses[v.0 as usize].push(IdFreeUse::Op(op));
                });
                match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        cell_uses[c.0 as usize].push(op);
                    }
                    _ => {}
                }
            }
            match &block.term {
                RTerm::Goto(target) => push_edge(&mut val_uses, target.block, &target.args),
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    val_uses[scrut.0 as usize].push(IdFreeUse::Escape);
                    for case in cases {
                        push_edge(&mut val_uses, case.target.block, &case.target.args);
                    }
                    push_edge(&mut val_uses, default.block, &default.args);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    // `op` is already visited via `block.all_ops()` above.
                    push_edge(&mut val_uses, normal.block, &normal.args);
                    push_edge(&mut val_uses, unwind.block, &unwind.args);
                }
                RTerm::Return(Some(v)) => {
                    val_uses[v.0 as usize].push(IdFreeUse::Return);
                }
                RTerm::Throw(Some(v)) => {
                    val_uses[v.0 as usize].push(IdFreeUse::Escape);
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }
        Self {
            func,
            interns,
            pod_flat,
            val_uses,
            cell_uses,
        }
    }
}

/// Non-pointer scalar types whose `BinaryOp::Eq` / `BinaryOp::Ne` compare only values and never
/// observe JS object or raw-pointer identity (strictly rejecting references, raw pointers, and
/// function pointers).
fn is_non_pointer_scalar_eq_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_))
    )
}

/// True iff `ty` is `&Rc<T>` / `&Arc<T>` (or `Rc<T>` / `Arc<T>` by value) eligible for read-only
/// `NativeRcDeref` / `RcDeref` into the `Rc`'s own heap allocation.
fn is_rc_deref_arg_ty(table: &TypeTable, ty: TypeId) -> bool {
    let candidate_ty = value::pointee_of(table, table.peeled(ty)).unwrap_or(ty);
    table.get(candidate_ty).is_some_and(|d| {
        matches!(
            d.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        )
    })
}

const MAX_SPEC_ID_FREE_DEPTH: u8 = 4;

fn collect_identity_free_param_deps_inner(
    f: &IdFreeFnUses<'_>,
    seed: ValueId,
    allow_return: bool,
    deps_out: Option<&mut BTreeSet<FieldRefCallDep>>,
    spec_depth: u8,
) -> bool {
    if f.val_uses[seed.0 as usize].is_empty() {
        return true;
    }
    let mut deps_out = deps_out;
    let ty_table = &f.interns.types;
    let mut seen_vals: HashSet<ValueId> = HashSet::new();
    let mut seen_cells: HashSet<CellId> = HashSet::new();
    let mut queue = vec![seed];
    while let Some(v) = queue.pop() {
        if !seen_vals.insert(v) {
            continue;
        }
        for &use_site in &f.val_uses[v.0 as usize] {
            match use_site {
                IdFreeUse::EdgeArg(param) => queue.push(param),
                IdFreeUse::Return => {
                    if !allow_return {
                        return false;
                    }
                }
                IdFreeUse::Escape => return false,
                IdFreeUse::Op(op) => match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Deref(p) if *p == v => {
                        if let Some(r) = op.result {
                            if !is_pure_value_ty(ty_table, f.pod_flat, f.func.values[r].ty) {
                                queue.push(r);
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {}
                    OpKind::SetField { base, v: val, .. } if *base == v && *val != v => {}
                    OpKind::CellStore { cell, v: val } if *val == v => {
                        if seen_cells.insert(*cell) {
                            for &cop in &f.cell_uses[cell.0 as usize] {
                                let Some(r) = cop.result else { return false };
                                queue.push(r);
                            }
                        }
                    }
                    OpKind::Field { base, .. } if *base == v => {
                        if let Some(r) = op.result {
                            if !is_pure_value_ty(ty_table, f.pod_flat, f.func.values[r].ty) {
                                queue.push(r);
                            }
                        }
                    }
                    OpKind::Aggregate { .. } => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::SliceView { ptr, len } if *ptr == v && *len != v => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::BorrowView {
                        root: Root::Value(root_v),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(root_v),
                        path,
                        ..
                    } if *root_v == v
                        && path.iter().all(|pr| {
                            matches!(
                                pr,
                                Proj::Deref
                                    | Proj::Index(_)
                                    | Proj::ConstantIndex { .. }
                                    | Proj::Subslice { .. }
                                    | Proj::Field { .. }
                                    | Proj::Downcast { .. }
                            )
                        })
                        && !path
                            .iter()
                            .any(|pr| matches!(pr, Proj::Index(iv) if *iv == v)) =>
                    {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        r,
                        ..
                    } if *l == v && *r != v => {
                        let Some(res) = op.result else { return false };
                        queue.push(res);
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ty,
                    } if is_non_pointer_scalar_eq_ty(ty_table, *ty)
                        && f.func
                            .ty(*l)
                            .is_some_and(|t| is_non_pointer_scalar_eq_ty(ty_table, t))
                        && f.func
                            .ty(*r)
                            .is_some_and(|t| is_non_pointer_scalar_eq_ty(ty_table, t)) => {}
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: u,
                        ..
                    } if *u == v => {}
                    OpKind::Intrinsic { name, .. }
                        if matches!(
                            f.interns.str(*name),
                            Some("ptr_metadata" | "discriminant_value")
                        ) => {}
                    OpKind::Cast {
                        kind:
                            CastKind::PointerCoercion
                            | CastKind::PtrToPtr
                            | CastKind::Transmute
                            | CastKind::Subtype,
                        from,
                        to,
                        ..
                    } if same_scalar_ptr_family(ty_table, f.pod_flat, *from, *to) => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        ..
                    } => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                    | OpKind::Discriminant(_) => {}
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::NativeRcDeref | StandardOperation::RcDeref,
                            ),
                        args,
                        ..
                    } if args.len() == 1
                        && args[0] == v
                        && f.func
                            .ty(v)
                            .is_some_and(|t| is_rc_deref_arg_ty(ty_table, t)) =>
                    {
                        // `Rc::deref(&Rc<T>) -> &T` follows the `Rc` handle to its own heap
                        // allocation, never observing or returning a pointer into the outer
                        // array's backing buffer.
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic,
                        args,
                        ..
                    } if !semantic.is_host() => {
                        let Some(deps) = deps_out.as_deref_mut() else {
                            return false;
                        };
                        let Some(callee_str) = f.interns.str(*link_name) else {
                            return false;
                        };
                        let mut needs_no_ret = false;
                        if let Some(r) = op.result {
                            if !f.val_uses[r.0 as usize].is_empty() {
                                if collect_identity_free_param_deps_inner(
                                    f,
                                    r,
                                    allow_return,
                                    None,
                                    spec_depth,
                                ) {
                                    // Result stays identity-free locally with zero call deps.
                                } else if !is_pure_value_ty(
                                    ty_table,
                                    f.pod_flat,
                                    f.func.values[r].ty,
                                ) && spec_depth < MAX_SPEC_ID_FREE_DEPTH
                                {
                                    let mut sub_deps = BTreeSet::new();
                                    if collect_identity_free_param_deps_inner(
                                        f,
                                        r,
                                        allow_return,
                                        Some(&mut sub_deps),
                                        spec_depth + 1,
                                    ) {
                                        deps.extend(sub_deps);
                                    } else {
                                        needs_no_ret = true;
                                    }
                                } else {
                                    needs_no_ret = true;
                                }
                            }
                        }
                        for (arg_idx, arg) in args.iter().enumerate() {
                            if *arg != v {
                                continue;
                            }
                            if arg_idx >= 64 {
                                return false;
                            }
                            deps.insert(FieldRefCallDep {
                                callee: JsName::new(callee_str.to_owned()),
                                arg_idx: arg_idx as u8,
                                needs_no_ret,
                            });
                        }
                    }
                    _ => return false,
                },
            }
        }
    }
    true
}

/// Extracts partition-serializable per-parameter identity-free dependency summaries for one JIR
/// function, shared by monolithic [`compute_identity_free_array_params`] and ThinLTO
/// `partition_facts` scanning for bit-for-bit parity.
pub(in crate::analysis::heap) fn extract_func_identity_free_param_summaries(
    func: &Func,
    interns: &Interns,
    pod_flat: Option<&PodFlatPlan>,
) -> Vec<FieldRefParamSummary> {
    let n_params = func.params().len().min(64);
    if n_params == 0 {
        return Vec::new();
    }
    let uses = IdFreeFnUses::build(func, interns, pod_flat);
    let mut out = Vec::new();
    for i in 0..n_params {
        let param = func.params()[i];
        let mut may_ret_deps = BTreeSet::new();
        if !collect_identity_free_param_deps_inner(&uses, param, true, Some(&mut may_ret_deps), 0) {
            continue;
        }
        let mut no_ret_deps = BTreeSet::new();
        let deps_no_ret =
            collect_identity_free_param_deps_inner(&uses, param, false, Some(&mut no_ret_deps), 0)
                .then(|| canonicalize_field_ref_deps(no_ret_deps));
        out.push(FieldRefParamSummary {
            param_idx: i as u8,
            deps_may_ret: canonicalize_field_ref_deps(may_ret_deps),
            deps_no_ret,
        });
    }
    out
}

pub(super) fn compute_identity_free_array_params<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable_jir: &BTreeSet<JsName>,
    pod_flat: Option<&PodFlatPlan>,
) -> BTreeMap<JsName, u64> {
    let candidates: Vec<(&JsName, &Func, &Interns)> = reachable_jir
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            if item.kind != ItemKind::Fn {
                return None;
            }
            let interns = item.jir.interns()?;
            let func: &Func = funcs.get(name)?.as_ref().ok()?.borrow();
            (!func.params().is_empty()).then_some((name, func, interns))
        })
        .collect();
    if candidates.is_empty() {
        return BTreeMap::new();
    }

    let extracted: Vec<(JsName, Vec<FieldRefParamSummary>)> =
        crate::par::map(&candidates, |&(name, func, interns)| {
            (
                name.clone(),
                extract_func_identity_free_param_summaries(func, interns, pod_flat),
            )
        });

    let mut id_free: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut ret_ok: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut fns: Vec<(JsName, Vec<FieldRefParamSummary>)> = Vec::with_capacity(extracted.len());
    for (name, params) in extracted {
        if params.is_empty() {
            continue;
        }
        let mut init_may = 0u64;
        let mut init_no = 0u64;
        for p in &params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_may |= bit;
            if p.deps_no_ret.is_some() {
                init_no |= bit;
            }
        }
        if init_may != 0 || init_no != 0 {
            ret_ok.insert(name.clone(), init_may);
            id_free.insert(name.clone(), init_no);
            fns.push((name, params));
        }
    }
    if fns.is_empty() {
        return BTreeMap::new();
    }

    let dep_ok =
        |d: &FieldRefCallDep, id_map: &BTreeMap<JsName, u64>, ret_map: &BTreeMap<JsName, u64>| {
            if d.arg_idx >= 64 {
                return false;
            }
            let bit = 1u64 << d.arg_idx;
            let mask = if d.needs_no_ret {
                id_map.get(&d.callee).copied().unwrap_or(0)
            } else {
                ret_map.get(&d.callee).copied().unwrap_or(0)
            };
            (mask & bit) != 0
        };

    loop {
        let mut changed = false;
        for (name, params) in &fns {
            let cur_id = id_free.get(name).copied().unwrap_or(0);
            let cur_ret = ret_ok.get(name).copied().unwrap_or(0);
            if cur_id == 0 && cur_ret == 0 {
                continue;
            }
            let mut next_id = cur_id;
            let mut next_ret = cur_ret;
            for p in params {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                if (cur_ret & bit) != 0
                    && !p.deps_may_ret.iter().all(|d| dep_ok(d, &id_free, &ret_ok))
                {
                    next_ret &= !bit;
                    next_id &= !bit;
                } else if (cur_id & bit) != 0
                    && !p
                        .deps_no_ret
                        .as_ref()
                        .is_some_and(|deps| deps.iter().all(|d| dep_ok(d, &id_free, &ret_ok)))
                {
                    next_id &= !bit;
                }
            }
            if next_id != cur_id || next_ret != cur_ret {
                id_free.insert(name.clone(), next_id);
                ret_ok.insert(name.clone(), next_ret);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    id_free.retain(|_, mask| *mask != 0);
    id_free
}

type WinChunkAggCellKey = (CellId, ChunkFieldPath, ChunkTracked);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WinChunkSigShape {
    len: u64,
    elem_size: Option<u64>,
}

type WinChunkShapesMap = BTreeMap<JsName, Vec<Option<WinChunkSigShape>>>;

#[derive(Clone, Copy)]
struct WinChunkTarget {
    arr_ty: TypeId,
    len: u64,
    elem_size: Option<u64>,
}

struct WinChunkCandidate<'a> {
    name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    init_mask: u64,
    param_shapes: Vec<Option<WinChunkTarget>>,
}

/// Structural chunk-slice parameter shape for a slice pointer `&[[E; N]]` / `&mut [[E; N]]` /
/// `*const [[E; N]]` / `*mut [[E; N]]` over a flat non-empty scalar array `[E; N]` (or `PodFlat`
/// byte struct/tuple) (`N > 0`, `!is_indirect(E)`, `!is_zst(E)`, `E` not an array/`PodFlat`).
fn chunk_slice_param_shape(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    ty: TypeId,
) -> Option<WinChunkTarget> {
    let peeled = table.peeled(ty);
    let pointee = match value::kind(table, peeled)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => *pointee,
        _ => return None,
    };
    let TypeKind::Slice(element) = value::kind(table, table.peeled(pointee))? else {
        return None;
    };
    let arr_ty = table.peeled(*element);
    let (arr_elem, length) = PodFlatPlan::flat_array_shape(table, pod_flat, arr_ty)?;
    if length == 0
        || table.is_indirect(arr_elem)
        || table.is_zst(arr_elem)
        || PodFlatPlan::flat_array_shape(table, pod_flat, arr_elem).is_some()
    {
        return None;
    }
    Some(WinChunkTarget {
        arr_ty,
        len: length,
        elem_size: value::size_of(table, arr_elem),
    })
}

struct WinChunkFnUses<'a> {
    func: &'a Func,
    interns: &'a Interns,
    pod_flat: Option<&'a PodFlatPlan>,
    call_retargets: Cow<'a, crate::lower::CallRetargets>,
    val_uses: Vec<Vec<IdFreeUse<'a>>>,
    cell_loads: Vec<Vec<&'a mires_jir_ssa::repr::Op>>,
    cell_addr_taken: Vec<bool>,
    param_shapes: Vec<Option<WinChunkTarget>>,
}

struct WinChunkWorklist {
    core: ChunkWindowWorklist,
    cell_seen: HashSet<(CellId, ChunkTracked)>,
    agg_cell_seen: HashSet<WinChunkAggCellKey>,
}

impl WinChunkWorklist {
    fn new(seed: ValueId) -> Self {
        Self {
            core: ChunkWindowWorklist::new(vec![seed]),
            cell_seen: HashSet::new(),
            agg_cell_seen: HashSet::new(),
        }
    }

    fn has_work(&self) -> bool {
        self.core.has_work()
    }
}

fn step_win_chunk_agg(
    f: &WinChunkFnUses<'_>,
    site: IdFreeUse<'_>,
    agg_val: ValueId,
    path: &[(u32, u32)],
    kind: ChunkTracked,
    wl: &mut WinChunkWorklist,
) -> bool {
    if path.is_empty() {
        return false;
    }
    match site {
        IdFreeUse::EdgeArg(param) => {
            wl.core.agg_queue.push((param, path.to_vec(), kind));
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => {
            if let Some(ok) = step_chunk_agg_common_op(op, agg_val, path, kind, &mut wl.core) {
                return ok;
            }
            match &op.kind {
                OpKind::CellStore { cell, v } if *v == agg_val => {
                    if f.cell_addr_taken[cell.0 as usize] {
                        return false;
                    }
                    if wl.agg_cell_seen.insert((*cell, path.to_vec(), kind)) {
                        for &load_op in &f.cell_loads[cell.0 as usize] {
                            let Some(r) = load_op.result else {
                                return false;
                            };
                            wl.core.agg_queue.push((r, path.to_vec(), kind));
                        }
                    }
                    true
                }
                _ => false,
            }
        }
    }
}

fn step_win_chunk_slice(
    f: &WinChunkFnUses<'_>,
    site: IdFreeUse<'_>,
    s: ValueId,
    target: WinChunkTarget,
    win_map: &BTreeMap<JsName, u64>,
    shapes_map: &WinChunkShapesMap,
    wl: &mut WinChunkWorklist,
) -> bool {
    let table = &f.interns.types;
    match site {
        IdFreeUse::EdgeArg(param) => {
            wl.core.slice_queue.push(param);
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.core.slice_queue.push(r);
                true
            }
            OpKind::CellStore { cell, v } if *v == s => {
                if f.cell_addr_taken[cell.0 as usize] {
                    return false;
                }
                if wl.cell_seen.insert((*cell, ChunkTracked::Slice)) {
                    for &load_op in &f.cell_loads[cell.0 as usize] {
                        let Some(r) = load_op.result else {
                            return false;
                        };
                        wl.core.slice_queue.push(r);
                    }
                }
                true
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                ..
            } => true,
            OpKind::Intrinsic { name, .. } if f.interns.str(*name) == Some("ptr_metadata") => true,
            OpKind::Cast {
                kind:
                    kind @ (CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute
                    | CastKind::Subtype),
                to,
                ..
            } => {
                let Some(r) = op.result else { return false };
                let peeled_to = table.peeled(*to);
                let Some(tp) = value::pointee_of(table, peeled_to) else {
                    return false;
                };
                if is_same_chunk_slice(table, tp, target.arr_ty) {
                    wl.core.slice_queue.push(r);
                    true
                } else if *kind != CastKind::Transmute
                    && value::is_raw(table, peeled_to)
                    && table.peeled(tp) == target.arr_ty
                {
                    wl.core.elem_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                let Some(r) = op.result else { return false };
                let is_transparent_slice = active_field.is_none()
                    && fields.len() == 1
                    && fields[0] == s
                    && !table.crosses_transparent_union(*ty)
                    && value::pointee_of(table, table.peeled(*ty))
                        .is_some_and(|tp| is_same_chunk_slice(table, tp, target.arr_ty));
                if is_transparent_slice {
                    wl.core.slice_queue.push(r);
                } else {
                    for (idx, &fld) in fields.iter().enumerate() {
                        if fld == s {
                            wl.core.agg_queue.push((
                                r,
                                vec![(*variant, idx as u32)],
                                ChunkTracked::Slice,
                            ));
                        }
                    }
                }
                true
            }
            OpKind::Field { base, .. } if *base == s => {
                let Some(r) = op.result else { return false };
                let r_ty = f.func.values[r].ty;
                let rt = table.peeled(r_ty);
                if table.is_zst(rt) {
                    true
                } else if !table.crosses_transparent_union(r_ty)
                    && value::pointee_of(table, rt)
                        .is_some_and(|tp| is_same_chunk_slice(table, tp, target.arr_ty))
                {
                    wl.core.slice_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            } if *v == s && matches!(path.as_slice(), [Proj::Deref]) => {
                let Some(r) = op.result else { return false };
                if value::pointee_of(table, f.func.values[r].ty)
                    .is_some_and(|p| is_same_chunk_slice(table, p, target.arr_ty))
                {
                    wl.core.slice_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                semantic: CallSemantic::Ordinary,
                args,
                ..
            } => {
                let callee_str = if let Some(retarget) = f.call_retargets.get(item) {
                    retarget.as_str()
                } else if let Some(name) = f.interns.str(*link_name) {
                    name
                } else {
                    return false;
                };
                let Some(&mask) = win_map.get(callee_str) else {
                    return false;
                };
                let Some(callee_shapes) = shapes_map.get(callee_str) else {
                    return false;
                };
                for (arg_idx, arg) in args.iter().enumerate() {
                    if *arg != s {
                        continue;
                    }
                    if arg_idx >= 64 || (mask & (1u64 << arg_idx)) == 0 {
                        return false;
                    }
                    let Some(callee_shape) = callee_shapes.get(arg_idx).copied().flatten() else {
                        return false;
                    };
                    if callee_shape.len != target.len || callee_shape.elem_size != target.elem_size
                    {
                        return false;
                    }
                }
                true
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

fn step_win_chunk_elem(
    f: &WinChunkFnUses<'_>,
    site: IdFreeUse<'_>,
    p: ValueId,
    target_arr: TypeId,
    wl: &mut WinChunkWorklist,
) -> bool {
    let table = &f.interns.types;
    match site {
        IdFreeUse::EdgeArg(param) => {
            wl.core.elem_queue.push(param);
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.core.elem_queue.push(r);
                true
            }
            OpKind::CellStore { cell, v } if *v == p => {
                if f.cell_addr_taken[cell.0 as usize] {
                    return false;
                }
                if wl.cell_seen.insert((*cell, ChunkTracked::Elem)) {
                    for &load_op in &f.cell_loads[cell.0 as usize] {
                        let Some(r) = load_op.result else {
                            return false;
                        };
                        wl.core.elem_queue.push(r);
                    }
                }
                true
            }
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute
                    | CastKind::Subtype,
                to,
                ..
            } => {
                let Some(r) = op.result else { return false };
                let peeled_to = table.peeled(*to);
                let Some(tp) = value::pointee_of(table, peeled_to) else {
                    return false;
                };
                if table.peeled(tp) != target_arr {
                    return false;
                }
                if value::is_raw(table, peeled_to) {
                    wl.core.elem_queue.push(r);
                    true
                } else {
                    matches!(
                        value::kind(table, peeled_to),
                        Some(TypeKind::Reference { .. })
                    )
                }
            }
            // Transparent 1-field wrapper (`NonNull<[E; N]>`) or non-escaping iterator struct.
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => {
                let Some(r) = op.result else { return false };
                let is_transparent_raw = fields.len() == 1
                    && fields[0] == p
                    && value::is_raw(table, table.peeled(*ty))
                    && value::pointee_of(table, table.peeled(*ty))
                        .is_some_and(|tp| table.peeled(tp) == target_arr);
                if is_transparent_raw {
                    wl.core.elem_queue.push(r);
                } else {
                    for (idx, &fld) in fields.iter().enumerate() {
                        if fld == p {
                            wl.core.agg_queue.push((
                                r,
                                vec![(*variant, idx as u32)],
                                ChunkTracked::Elem,
                            ));
                        }
                    }
                }
                true
            }
            OpKind::Field { base, field: 0, .. } if *base == p => {
                let Some(r) = op.result else { return false };
                let rt = table.peeled(f.func.values[r].ty);
                if value::is_raw(table, rt)
                    && value::pointee_of(table, rt).is_some_and(|tp| table.peeled(tp) == target_arr)
                {
                    wl.core.elem_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ty,
            } if *l == p
                && *r != p
                && value::pointee_of(table, table.peeled(*ty))
                    .is_some_and(|tp| table.peeled(tp) == target_arr) =>
            {
                let Some(res) = op.result else { return false };
                wl.core.elem_queue.push(res);
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(f.interns.str(*name), Some("offset" | "arith_offset"))
                    && args.first() == Some(&p)
                    && args.get(1) != Some(&p) =>
            {
                let Some(r) = op.result else { return false };
                wl.core.elem_queue.push(r);
                true
            }
            OpKind::SliceView { ptr, len } if *ptr == p && *len != p => {
                let Some(r) = op.result else { return false };
                if value::pointee_of(table, f.func.values[r].ty)
                    .is_some_and(|rp| is_same_chunk_slice(table, rp, target_arr))
                {
                    wl.core.slice_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if f.interns.str(*name) == Some("aggregate_raw_ptr")
                    && args.first() == Some(&p)
                    && args.get(1) != Some(&p) =>
            {
                let Some(r) = op.result else { return false };
                if value::pointee_of(table, f.func.values[r].ty)
                    .is_some_and(|rp| is_same_chunk_slice(table, rp, target_arr))
                {
                    wl.core.slice_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if *v == p && matches!(path.as_slice(), [Proj::Deref]) => {
                let Some(r) = op.result else { return false };
                if value::pointee_of(table, f.func.values[r].ty)
                    .is_some_and(|tp| table.peeled(tp) == target_arr)
                {
                    wl.core.elem_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            } if *v == p && matches!(path.as_slice(), [Proj::Deref]) => true,
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if *v == p
                && is_chunk_elem_deref_index_path(
                    table,
                    f.pod_flat,
                    f.func.values[p].ty,
                    p,
                    path,
                ) =>
            {
                true
            }
            OpKind::Deref(v) if *v == p => true,
            OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => true,
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    f.interns.str(*name),
                    Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                ) && args.first() == Some(&p) =>
            {
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    f.interns.str(*name),
                    Some(
                        "write_via_move"
                            | "volatile_store"
                            | "unaligned_volatile_store"
                            | "nontemporal_store"
                    )
                ) && args.first() == Some(&p)
                    && args.get(1) != Some(&p) =>
            {
                true
            }
            OpKind::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge,
                ..
            }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

fn check_windowed_chunk_slice_param(
    f: &WinChunkFnUses<'_>,
    param_idx: usize,
    win_map: &BTreeMap<JsName, u64>,
    shapes_map: &WinChunkShapesMap,
) -> bool {
    let Some(target) = f.param_shapes.get(param_idx).copied().flatten() else {
        return false;
    };
    let seed = f.func.params()[param_idx];
    if f.val_uses[seed.0 as usize].is_empty() {
        return true;
    }
    let mut wl = WinChunkWorklist::new(seed);
    while wl.has_work() {
        while let Some((fref, kind)) = wl.core.field_ref_queue.pop() {
            if !wl.core.field_ref_seen.insert((fref, kind)) {
                continue;
            }
            for &site in &f.val_uses[fref.0 as usize] {
                if !step_chunk_field_ref_use(site.as_chunk_site(), fref, kind, &mut wl.core) {
                    return false;
                }
            }
        }
        while let Some((aref, path, kind)) = wl.core.agg_ref_queue.pop() {
            if !wl.core.agg_ref_seen.insert((aref, path.clone(), kind)) {
                continue;
            }
            for &site in &f.val_uses[aref.0 as usize] {
                if !step_chunk_agg_ref_use(site.as_chunk_site(), aref, &path, kind, &mut wl.core) {
                    return false;
                }
            }
        }
        while let Some((agg_val, path, kind)) = wl.core.agg_queue.pop() {
            if !wl.core.agg_seen.insert((agg_val, path.clone(), kind)) {
                continue;
            }
            for &site in &f.val_uses[agg_val.0 as usize] {
                if !step_win_chunk_agg(f, site, agg_val, &path, kind, &mut wl) {
                    return false;
                }
            }
        }
        while let Some(s) = wl.core.slice_queue.pop() {
            if !wl.core.slice_seen.insert(s) {
                continue;
            }
            for &site in &f.val_uses[s.0 as usize] {
                if !step_win_chunk_slice(f, site, s, target, win_map, shapes_map, &mut wl) {
                    return false;
                }
            }
        }
        while let Some(p) = wl.core.elem_queue.pop() {
            if !wl.core.elem_seen.insert(p) {
                continue;
            }
            for &site in &f.val_uses[p.0 as usize] {
                if !step_win_chunk_elem(f, site, p, target.arr_ty, &mut wl) {
                    return false;
                }
            }
        }
    }
    true
}

/// Computes the greatest-fixpoint per-function bitmask (bits `0..64`) of `&[[E; N]]` /
/// `&mut [[E; N]]` chunk-slice parameters proven safe to receive windowed `{ $b, $o, $l, $w: N }`
/// records directly without `__rt.chunk_slice` `Proxy` wrapping (pre-ABI numbering).
pub(super) fn compute_windowed_chunk_slice_params<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable_jir: &BTreeSet<JsName>,
    pod_flat: Option<&PodFlatPlan>,
) -> BTreeMap<JsName, u64> {
    compute_windowed_chunk_slice_params_post_abi_with(
        table,
        funcs,
        reachable_jir,
        pod_flat,
        |_, _| None,
        |_| Cow::Borrowed(crate::lower::EMPTY_CALL_RETARGETS),
    )
}

/// Post-ABI counterpart to [`compute_windowed_chunk_slice_params`] over `AbiRewritten` functions:
/// bit positions reflect post-ABI JIR parameter indices (including scalarized slice fields unpacked
/// from `FlatParamKind::Aggregate` while failing closed on Phase-C-split `FlatParamKind::Slice` /
/// `Recursive` / etc.), and direct calls resolve through `retargets_for` with exact Phase-C
/// precedence (`abi_plan.call_retargets(caller)` + `fat_region`).
pub(crate) fn compute_windowed_chunk_slice_params_post_abi<
    'a,
    F: std::borrow::Borrow<Func>,
    R: Fn(&JsName) -> Cow<'a, crate::lower::CallRetargets> + Sync,
>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    reachable_jir: &'a BTreeSet<JsName>,
    pod_flat: Option<&'a PodFlatPlan>,
    abi_plan: &'a crate::plan::abi_flat::AbiPlan,
    retargets_for: R,
) -> BTreeMap<JsName, u64> {
    compute_windowed_chunk_slice_params_post_abi_with(
        table,
        funcs,
        reachable_jir,
        pod_flat,
        |name, item| abi_plan.target_signature(name, item),
        retargets_for,
    )
}

/// Generalized post-ABI windowed chunk-slice analysis accepting a custom `target_sig_for` lookup
/// (used by ThinLTO bounded whole-program B1 mode to query each function's own partition `AbiPlan`
/// across multiple disjoint partition plans in a single global fixpoint).
pub(crate) fn compute_windowed_chunk_slice_params_post_abi_with<
    'a,
    F: std::borrow::Borrow<Func>,
    T: Fn(&JsName, ItemId) -> Option<&'a crate::plan::abi_flat::FlatSig> + Sync,
    R: Fn(&JsName) -> Cow<'a, crate::lower::CallRetargets> + Sync,
>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    reachable_jir: &'a BTreeSet<JsName>,
    pod_flat: Option<&'a PodFlatPlan>,
    target_sig_for: T,
    retargets_for: R,
) -> BTreeMap<JsName, u64> {
    let candidates: Vec<WinChunkCandidate<'_>> = reachable_jir
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            if item.kind != ItemKind::Fn
                || item.linkage.is_exported()
                || !matches!(item.jir.semantic(), Some(BodySemantic::Ordinary))
            {
                return None;
            }
            let interns = item.jir.interns()?;
            let func: &Func = funcs.get(name)?.as_ref().ok()?.borrow();
            let n_params = func.params().len().min(64);
            if n_params == 0 {
                return None;
            }
            let flat_sig = target_sig_for(name, func.item);
            let mut init_mask = 0u64;
            let mut param_shapes = Vec::with_capacity(n_params);
            for (i, &p) in func.params().iter().take(n_params).enumerate() {
                let unsplit_ok = flat_sig.is_none_or(|sig| sig.is_post_abi_param_unsplit_slice(i));
                let shape = if unsplit_ok {
                    chunk_slice_param_shape(&interns.types, pod_flat, func.values[p].ty)
                } else {
                    None
                };
                if shape.is_some() {
                    init_mask |= 1u64 << i;
                }
                param_shapes.push(shape);
            }
            (init_mask != 0).then_some(WinChunkCandidate {
                name,
                func,
                interns,
                init_mask,
                param_shapes,
            })
        })
        .collect();
    if candidates.is_empty() {
        return BTreeMap::new();
    }

    let built: Vec<(JsName, u64, WinChunkFnUses<'a>)> = crate::par::map(&candidates, |cand| {
        let name = cand.name;
        let func = cand.func;
        let interns = cand.interns;
        let init_mask = cand.init_mask;
        let param_shapes = &cand.param_shapes;
        let call_retargets = retargets_for(name);
        let mut val_uses: Vec<Vec<IdFreeUse<'_>>> = vec![Vec::new(); func.values.len()];
        let mut cell_loads: Vec<Vec<&mires_jir_ssa::repr::Op>> = vec![Vec::new(); func.cells.len()];
        let mut cell_addr_taken = vec![false; func.cells.len()];
        let push_edge =
            |val_uses: &mut [Vec<IdFreeUse<'_>>], target_id: RBlockId, args: &[ValueId]| {
                let target = &func.blocks[target_id];
                for (arg, param) in args.iter().zip(target.params.iter()) {
                    val_uses[arg.0 as usize].push(IdFreeUse::EdgeArg(*param));
                }
            };
        for block in &func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|v| {
                    val_uses[v.0 as usize].push(IdFreeUse::Op(op));
                });
                match &op.kind {
                    OpKind::CellLoad(c) => {
                        cell_loads[c.0 as usize].push(op);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        cell_addr_taken[c.0 as usize] = true;
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if !matches!(glue, DropGlue::None) => {
                        cell_addr_taken[c.0 as usize] = true;
                    }
                    _ => {}
                }
            }
            match &block.term {
                RTerm::Goto(target) => push_edge(&mut val_uses, target.block, &target.args),
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    val_uses[scrut.0 as usize].push(IdFreeUse::Escape);
                    for case in cases {
                        push_edge(&mut val_uses, case.target.block, &case.target.args);
                    }
                    push_edge(&mut val_uses, default.block, &default.args);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    push_edge(&mut val_uses, normal.block, &normal.args);
                    push_edge(&mut val_uses, unwind.block, &unwind.args);
                }
                RTerm::Return(Some(v)) => {
                    val_uses[v.0 as usize].push(IdFreeUse::Return);
                }
                RTerm::Throw(Some(v)) => {
                    val_uses[v.0 as usize].push(IdFreeUse::Escape);
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }
        (
            name.clone(),
            init_mask,
            WinChunkFnUses {
                func,
                interns,
                pod_flat,
                call_retargets,
                val_uses,
                cell_loads,
                cell_addr_taken,
                param_shapes: param_shapes.clone(),
            },
        )
    });

    let mut win_map: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut shapes_map: WinChunkShapesMap = BTreeMap::new();
    let mut fns: Vec<(JsName, WinChunkFnUses<'_>)> = Vec::with_capacity(built.len());
    for (name, init_mask, uses) in built {
        let sig_shapes = uses
            .param_shapes
            .iter()
            .map(|opt| {
                opt.map(|t| WinChunkSigShape {
                    len: t.len,
                    elem_size: t.elem_size,
                })
            })
            .collect();
        win_map.insert(name.clone(), init_mask);
        shapes_map.insert(name.clone(), sig_shapes);
        fns.push((name, uses));
    }

    loop {
        let mut changed = false;
        for (name, f) in &fns {
            let cur = win_map.get(name).copied().unwrap_or(0);
            if cur == 0 {
                continue;
            }
            let mut next = cur;
            let n_params = f.param_shapes.len();
            for i in 0..n_params {
                let bit = 1u64 << i;
                if (cur & bit) != 0
                    && !check_windowed_chunk_slice_param(f, i, &win_map, &shapes_map)
                {
                    next &= !bit;
                }
            }
            if next != cur {
                win_map.insert(name.clone(), next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    win_map.retain(|_, mask| *mask != 0);
    win_map
}

/// Computes partition-local `(identity_free_array_params, windowed_chunk_slice_params)` over
/// `own_and_imported`. Callees absent from `own_and_imported` (cross-partition callees) have no
/// entry in the greatest-fixpoint maps and are therefore treated conservatively (`0` / unsafe).
pub(crate) fn compute_partition_array_params<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    own_and_imported: &BTreeSet<JsName>,
    pod_flat: Option<&PodFlatPlan>,
) -> (BTreeMap<JsName, u64>, BTreeMap<JsName, u64>) {
    (
        compute_identity_free_array_params(table, funcs, own_and_imported, pod_flat),
        compute_windowed_chunk_slice_params(table, funcs, own_and_imported, pod_flat),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RTerm, SwitchCase};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor,
    };
    use mires_object::object::Linkage;

    use crate::item::LinkJir;

    const NO_ORIGIN: OriginId = OriginId(0);

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                shape: int.map_or(JsShape::Plain, JsShape::Int),
                ..JsFacts::plain(tid)
            },
        }
    }

    struct IterTestTypes {
        interns: Interns,
        usize_ty: TypeId,
        bool_ty: TypeId,
        unit_ty: TypeId,
        ref_slice_ty: TypeId,
        raw_slice_ty: TypeId,
        raw_arr_ty: TypeId,
        ref_arr_ty: TypeId,
        iter_ty: TypeId,
        other_ty: TypeId,
    }

    fn mk_iter_test_types() -> IterTestTypes {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let unit_ty = TypeId(4);
        let arr_ty = TypeId(5);
        let slice_ty = TypeId(6);
        let ref_slice_ty = TypeId(7);
        let raw_slice_ty = TypeId(8);
        let raw_arr_ty = TypeId(9);
        let ref_arr_ty = TypeId(10);
        let iter_ty = TypeId(11);
        let other_ty = TypeId(12);

        let f_ptr = interns.intern_str("ptr");
        let f_pos = interns.intern_str("pos");
        let f_len = interns.intern_str("len");
        let iter_name = interns.intern_str("Iter");
        let iter_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_ptr),
                ty: raw_arr_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_pos),
                ty: usize_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_len),
                ty: usize_ty,
                offset: 8,
            },
        ];
        let iter_desc = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: iter_name,
                    fields: IndexVec::from(iter_fields),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );

        let other_name = interns.intern_str("Other");
        let f_slot = interns.intern_str("slot");
        let other_fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_slot),
            ty: iter_ty,
            offset: 0,
        }];
        let other_desc = mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: other_name,
                    fields: IndexVec::from(other_fields),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );

        for desc in [
            mk_desc(
                1,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
                false,
            ),
            mk_desc(
                2,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
            ),
            mk_desc(3, TypeKind::Bool, 1, false),
            mk_desc(4, TypeKind::Tuple(Vec::new()), 0, false),
            mk_desc(
                5,
                TypeKind::Array {
                    element: u8_ty,
                    length: 128,
                },
                128,
                true,
            ),
            mk_desc(6, TypeKind::Slice(arr_ty), 0, true),
            mk_desc(
                7,
                TypeKind::Reference {
                    pointee: slice_ty,
                    mutable: false,
                },
                8,
                false,
            ),
            mk_desc(
                8,
                TypeKind::RawPointer {
                    pointee: slice_ty,
                    mutable: false,
                },
                8,
                false,
            ),
            mk_desc(
                9,
                TypeKind::RawPointer {
                    pointee: arr_ty,
                    mutable: false,
                },
                4,
                false,
            ),
            mk_desc(
                10,
                TypeKind::Reference {
                    pointee: arr_ty,
                    mutable: false,
                },
                4,
                false,
            ),
            iter_desc,
            other_desc,
        ] {
            interns.intern_type(desc);
        }

        IterTestTypes {
            interns,
            usize_ty,
            bool_ty,
            unit_ty,
            ref_slice_ty,
            raw_slice_ty,
            raw_arr_ty,
            ref_arr_ty,
            iter_ty,
            other_ty,
        }
    }

    #[derive(Clone, Copy)]
    enum SetFieldMode {
        SiblingPosUpdate,
        OverwriteTrackedField,
        EscapeIntoOtherSetField,
    }

    fn build_iter_setfield_fn(t: &IterTestTypes, id: u64, mode: SetFieldMode) -> Func {
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: id,
            },
            instantiation: 0,
        };
        let args = match mode {
            SetFieldMode::EscapeIntoOtherSetField => vec![t.ref_slice_ty, t.other_ty],
            _ => vec![t.ref_slice_ty],
        };
        let sig = Signature {
            arguments: args.clone(),
            result: t.unit_ty,
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item, sig);
        let slice_p = b.param(t.ref_slice_ty, NO_ORIGIN);
        let other_p = matches!(mode, SetFieldMode::EscapeIntoOtherSetField)
            .then(|| b.param(t.other_ty, NO_ORIGIN));
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice_p,
                ty: t.ref_slice_ty,
            },
            t.usize_ty,
            NO_ORIGIN,
        );
        let raw_s = b.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(slice_p),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t.raw_slice_ty,
            NO_ORIGIN,
        );
        let raw_p = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_s,
                from: t.raw_slice_ty,
                to: t.raw_arr_ty,
            },
            t.raw_arr_ty,
            NO_ORIGIN,
        );
        let zero = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t.usize_ty,
            NO_ORIGIN,
        );
        let iter_agg = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t.iter_ty,
                variant: 0,
                active_field: None,
                fields: vec![raw_p, zero, len],
            },
            t.iter_ty,
            NO_ORIGIN,
        );
        let bb_head = b.block();
        let bb_body = b.block();
        let bb_exit = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb_head)));

        let pos = b.op(
            bb_head,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 1,
            },
            t.usize_ty,
            NO_ORIGIN,
        );
        let end = b.op(
            bb_head,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 2,
            },
            t.usize_ty,
            NO_ORIGIN,
        );
        let done = b.op(
            bb_head,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: pos,
                r: end,
                ty: t.usize_ty,
            },
            t.bool_ty,
            NO_ORIGIN,
        );
        b.terminate(
            bb_head,
            RTerm::Switch {
                scrut: done,
                scrut_ty: t.bool_ty,
                cases: vec![SwitchCase::bare(0, bb_body)],
                default: BlockTarget::bare(bb_exit),
            },
        );
        b.terminate(bb_exit, RTerm::Return(None));

        let one = b.op(
            bb_body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t.usize_ty,
            NO_ORIGIN,
        );
        let next_pos = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::AddUnchecked,
                l: pos,
                r: one,
                ty: t.usize_ty,
            },
            t.usize_ty,
            NO_ORIGIN,
        );
        match mode {
            SetFieldMode::SiblingPosUpdate => {
                b.effect(
                    bb_body,
                    OpKind::SetField {
                        base: iter_agg,
                        variant: None,
                        field: 1,
                        v: next_pos,
                    },
                    NO_ORIGIN,
                );
            }
            SetFieldMode::OverwriteTrackedField => {
                b.effect(
                    bb_body,
                    OpKind::SetField {
                        base: iter_agg,
                        variant: None,
                        field: 0,
                        v: raw_p,
                    },
                    NO_ORIGIN,
                );
            }
            SetFieldMode::EscapeIntoOtherSetField => {
                b.effect(
                    bb_body,
                    OpKind::SetField {
                        base: other_p.unwrap(),
                        variant: None,
                        field: 0,
                        v: iter_agg,
                    },
                    NO_ORIGIN,
                );
            }
        }
        let ptr = b.op(
            bb_body,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 0,
            },
            t.raw_arr_ty,
            NO_ORIGIN,
        );
        let elem_ptr = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: ptr,
                r: pos,
                ty: t.raw_arr_ty,
            },
            t.raw_arr_ty,
            NO_ORIGIN,
        );
        let _elem_ref = b.op(
            bb_body,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: elem_ptr,
                from: t.raw_arr_ty,
                to: t.ref_arr_ty,
            },
            t.ref_arr_ty,
            NO_ORIGIN,
        );
        b.terminate(bb_body, RTerm::Goto(BlockTarget::bare(bb_head)));
        b.finish()
    }

    #[test]
    fn windowed_chunk_slice_param_allows_sibling_setfield_on_iter_and_fails_closed_on_tracked_field(
    ) {
        let t = mk_iter_test_types();
        let mk_item = |name: &str, id: u64| -> LinkItem {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: id,
                },
                instantiation: 0,
            };
            let linkage = Linkage::rooted(JsName::from(name));
            let body = Body::Function(FnBody {
                item: item_id,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![t.ref_slice_ty],
                    result: t.unit_ty,
                    abi: AbiSignature::default(),
                },
            });
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(item_id),
            )
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                std::sync::Arc::new(t.interns.clone()),
            );
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                crate_name: "test_crate".to_owned(),
                debug_path: name.to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            }
        };

        let mut table = BTreeMap::new();
        table.insert(JsName::from("iter_ok"), mk_item("iter_ok", 1));
        table.insert(
            JsName::from("iter_bad_tracked"),
            mk_item("iter_bad_tracked", 2),
        );
        table.insert(
            JsName::from("iter_bad_escape"),
            mk_item("iter_bad_escape", 3),
        );

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(
            JsName::from("iter_ok"),
            Ok(build_iter_setfield_fn(
                &t,
                1,
                SetFieldMode::SiblingPosUpdate,
            )),
        );
        funcs.insert(
            JsName::from("iter_bad_tracked"),
            Ok(build_iter_setfield_fn(
                &t,
                2,
                SetFieldMode::OverwriteTrackedField,
            )),
        );
        funcs.insert(
            JsName::from("iter_bad_escape"),
            Ok(build_iter_setfield_fn(
                &t,
                3,
                SetFieldMode::EscapeIntoOtherSetField,
            )),
        );

        let reachable: BTreeSet<JsName> = funcs.keys().cloned().collect();
        let win = compute_windowed_chunk_slice_params(&table, &funcs, &reachable, None);

        assert_eq!(
            win.get("iter_ok").copied(),
            Some(1u64),
            "SetField on sibling iter.pos must preserve windowed chunk-slice param eligibility: {win:?}"
        );
        assert!(
            !win.contains_key("iter_bad_tracked"),
            "SetField overwriting tracked ptr field must fail closed: {win:?}"
        );
        assert!(
            !win.contains_key("iter_bad_escape"),
            "SetField storing tracked aggregate into another object must fail closed: {win:?}"
        );
    }

    #[test]
    fn post_abi_with_queries_per_partition_target_sigs() {
        use crate::plan::abi_flat::{AbiPlan, FlatParam, FlatReturnMode, FlatSig};

        let t = mk_iter_test_types();
        let mk_item = |name: &str, hash: u64| -> LinkItem {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let linkage = Linkage::rooted(JsName::from(name));
            let body = Body::Function(FnBody {
                item: item_id,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![t.ref_slice_ty],
                    result: t.unit_ty,
                    abi: AbiSignature::default(),
                },
            });
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(item_id),
            )
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                std::sync::Arc::new(t.interns.clone()),
            );
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                crate_name: "test_crate".to_owned(),
                debug_path: name.to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            }
        };

        let f1 = build_iter_setfield_fn(&t, 10, SetFieldMode::SiblingPosUpdate);
        let f2 = build_iter_setfield_fn(&t, 11, SetFieldMode::SiblingPosUpdate);
        let id1 = f1.item;
        let id2 = f2.item;

        let n1 = JsName::from("part1_unsplit");
        let n2 = JsName::from("part2_split_slice");
        let mut table = BTreeMap::new();
        table.insert(n1.clone(), mk_item("part1_unsplit", 10));
        table.insert(n2.clone(), mk_item("part2_split_slice", 11));

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(n1.clone(), Ok(f1));
        funcs.insert(n2.clone(), Ok(f2));

        // Partition 1 keeps param 0 untouched (`None`), Partition 2 splits param 0 as `FlatParam::slice`.
        let abi1 = AbiPlan::for_target_test(
            id1,
            n1.clone(),
            FlatSig::from_parts(vec![None], FlatReturnMode::Canonical),
        );
        let abi2 = AbiPlan::for_target_test(
            id2,
            n2.clone(),
            FlatSig::from_parts(
                vec![Some(FlatParam::slice(
                    t.ref_slice_ty,
                    vec![t.ref_slice_ty, t.usize_ty, t.usize_ty],
                ))],
                FlatReturnMode::Canonical,
            ),
        );

        let reachable: BTreeSet<JsName> = funcs.keys().cloned().collect();
        let win = compute_windowed_chunk_slice_params_post_abi_with(
            &table,
            &funcs,
            &reachable,
            None,
            |name, item| {
                if name == &n1 {
                    abi1.target_signature(name, item)
                } else {
                    abi2.target_signature(name, item)
                }
            },
            |_| Cow::Borrowed(crate::lower::EMPTY_CALL_RETARGETS),
        );

        assert_eq!(win.get(&n1).copied(), Some(1u64));
        assert!(
            !win.contains_key(&n2),
            "partition 2 split-slice param must fail closed while partition 1 stays eligible: {win:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers discriminant_value, non-pointer scalar Eq/Ne, NativeRcDeref/RcDeref positive cases plus pointer Eq/Ne, expose-provenance, and unknown-call fail-closed negatives"
    )]
    fn identity_free_array_params_allows_non_ptr_eq_discriminant_rc_deref_and_rejects_ptr_eq() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::AllocatorProvider;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, CallSemantic, CastKind, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, LayoutFacts,
            NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeId,
            TypeKind,
        };

        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let o0 = OriginId(0);
        let s_discr = interns.intern_str("discriminant_value");
        let s_rc_deref = interns.intern_str("mires_rc_deref");
        let s_unknown = interns.intern_str("opaque_fn");
        let s_rc = interns.intern_str("Rc");
        let s_dep = interns.intern_str("Dep");
        let s_f0 = interns.intern_str("tag");
        let s_f1 = interns.intern_str("rc");

        let bool_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let rc_str_ty = TypeId(6);
        let ref_rc_str_ty = TypeId(7);
        let dep_ty = TypeId(8);
        let ref_dep_ty = TypeId(9);
        let raw_dep_ty = TypeId(10);

        for (tid, kind, sz) in [
            (bool_ty, TypeKind::Bool, 1),
            (
                u32_ty,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
            ),
            (
                usize_ty,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
            ),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind,
                layout: LayoutFacts::sized(sz, std::num::NonZeroU64::new(sz).unwrap()),
                js: JsFacts::plain(tid),
            });
        }
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(str_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ref_str_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(ref_str_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: rc_str_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                args: vec![str_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(rc_str_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_rc_str_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: rc_str_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ref_rc_str_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: dep_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_dep,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: rc_str_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(dep_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_dep_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: dep_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ref_dep_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: raw_dep_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: dep_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(raw_dep_ty),
        });

        let mk_fn_item = |name: &str, hash: u64, interns: &Interns| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let linkage = Linkage::internal();
            let body = Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![ref_dep_ty, ref_dep_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            });
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(item_id),
            )
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: crate::item::LinkJir::from_decoded(
                    summary,
                    body,
                    mires_object::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                    std::sync::Arc::new(interns.clone()),
                ),
            }
        };

        // 1. Positive: `dep_eq_clean(&Dep, &Dep) -> bool` uses `discriminant_value`, non-ptr
        //    scalar `BinaryOp::Eq`, `NativeRcDeref`, and `RcDeref`.
        let fn_clean = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 101,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_dep_ty, ref_dep_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let p0 = b.param(ref_dep_ty, o0);
            let p1 = b.param(ref_dep_ty, o0);
            let e = FuncBuilder::ENTRY;
            let d0 = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_discr,
                    types: vec![dep_ty],
                    args: vec![p0],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                u32_ty,
                o0,
            );
            let d1 = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_discr,
                    types: vec![dep_ty],
                    args: vec![p1],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                u32_ty,
                o0,
            );
            let eq = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: d0,
                    r: d1,
                    ty: u32_ty,
                },
                bool_ty,
                o0,
            );
            let r0 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: rc_str_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_rc_str_ty,
                o0,
            );
            let r1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p1),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: rc_str_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_rc_str_ty,
                o0,
            );
            let _s0 = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 200,
                            },
                            instantiation: 0,
                        },
                        link_name: s_rc_deref,
                    },
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                    args: vec![r0],
                    track_caller: CallerLocation::None,
                },
                ref_str_ty,
                o0,
            );
            let _s1 = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 201,
                            },
                            instantiation: 0,
                        },
                        link_name: s_rc_deref,
                    },
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                    args: vec![r1],
                    track_caller: CallerLocation::None,
                },
                ref_str_ty,
                o0,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            b.finish()
        };

        // 2. Fail-closed negative: `dep_ptr_eq(&Dep, &Dep)` compares `*const Dep == *const Dep`.
        let fn_ptr_eq = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 102,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![raw_dep_ty, raw_dep_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let p0 = b.param(raw_dep_ty, o0);
            let p1 = b.param(raw_dep_ty, o0);
            let e = FuncBuilder::ENTRY;
            let eq = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: p0,
                    r: p1,
                    ty: raw_dep_ty,
                },
                bool_ty,
                o0,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            b.finish()
        };

        // 3. Fail-closed negative: `dep_expose(&Dep)` calls `PointerExposeProvenance`.
        let fn_expose = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 103,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![raw_dep_ty],
                    result: usize_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p0 = b.param(raw_dep_ty, o0);
            let e = FuncBuilder::ENTRY;
            let addr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: p0,
                    from: raw_dep_ty,
                    to: usize_ty,
                },
                usize_ty,
                o0,
            );
            b.terminate(e, RTerm::Return(Some(addr)));
            b.finish()
        };

        // 4. Fail-closed negative: `dep_unknown_call(&Dep)` calls an unanalyzed external function.
        let fn_unknown = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 104,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_dep_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p0 = b.param(ref_dep_ty, o0);
            let e = FuncBuilder::ENTRY;
            let r = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: s_unknown,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![p0],
                    track_caller: CallerLocation::None,
                },
                bool_ty,
                o0,
            );
            b.terminate(e, RTerm::Return(Some(r)));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for (name, hash, func) in [
            ("dep_eq_clean", 101, fn_clean),
            ("dep_ptr_eq", 102, fn_ptr_eq),
            ("dep_expose", 103, fn_expose),
            ("dep_unknown_call", 104, fn_unknown),
        ] {
            let jn = JsName::from(name);
            table.insert(jn.clone(), mk_fn_item(name, hash, &interns));
            funcs.insert(jn, Ok(func));
        }
        let reachable: BTreeSet<JsName> = funcs.keys().cloned().collect();
        let solved = compute_identity_free_array_params(&table, &funcs, &reachable, None);

        assert_eq!(
            solved.get(&JsName::from("dep_eq_clean")).copied(),
            Some(0b11),
            "discriminant_value + non-ptr scalar Eq + NativeRcDeref/RcDeref must prove both params identity-free"
        );
        assert!(
            !solved.contains_key(&JsName::from("dep_ptr_eq")),
            "SOUNDNESS: BinaryOp::Eq on raw pointers MUST fail closed"
        );
        assert!(
            !solved.contains_key(&JsName::from("dep_expose")),
            "SOUNDNESS: PointerExposeProvenance MUST fail closed"
        );
        assert!(
            !solved.contains_key(&JsName::from("dep_unknown_call")),
            "SOUNDNESS: unknown direct callee MUST fail closed"
        );
    }
}
