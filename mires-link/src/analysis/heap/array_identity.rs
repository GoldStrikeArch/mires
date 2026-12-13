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
    BinaryOp, BodySemantic, CallSemantic, CastKind, DropGlue, ItemId, UnaryOp,
};
use mires_object::jir::types::{FieldKey, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

fn is_pure_value_ty(table: &TypeTable, pod_flat: Option<&PodFlatPlan>, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    if let Some((element, _)) = PodFlatPlan::flat_array_shape(table, pod_flat, peeled) {
        return is_pure_value_ty(table, pod_flat, element);
    }
    matches!(
        value::kind(table, peeled),
        Some(TypeKind::Integer { .. } | TypeKind::Float { .. } | TypeKind::Bool | TypeKind::Char,)
    )
}

fn ptr_elem_family(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    ty: TypeId,
) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let pointee = value::pointee_of(table, peeled)?;
    let p = table.peeled(pointee);
    if let Some((element, _)) = PodFlatPlan::flat_array_shape(table, pod_flat, p) {
        let e = table.peeled(element);
        return is_pure_value_ty(table, pod_flat, e).then_some(e);
    }
    match value::kind(table, p) {
        Some(TypeKind::Slice(element)) => {
            let e = table.peeled(*element);
            is_pure_value_ty(table, pod_flat, e).then_some(e)
        }
        _ => is_pure_value_ty(table, pod_flat, p).then_some(p),
    }
}

fn same_scalar_ptr_family(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    matches!(
        (
            ptr_elem_family(table, pod_flat, from),
            ptr_elem_family(table, pod_flat, to)
        ),
        (Some(a), Some(b)) if a == b
    )
}

#[derive(Clone, Copy)]
enum IdFreeUse<'a> {
    Op(&'a mires_jir_ssa::repr::Op),
    EdgeArg(ValueId),
    Return,
    Escape,
}

struct IdFreeFnUses<'a> {
    func: &'a Func,
    interns: &'a Interns,
    pod_flat: Option<&'a PodFlatPlan>,
    val_uses: Vec<Vec<IdFreeUse<'a>>>,
    cell_uses: Vec<Vec<&'a mires_jir_ssa::repr::Op>>,
}

fn check_identity_free_param(
    f: &IdFreeFnUses<'_>,
    seed: ValueId,
    id_free_map: &BTreeMap<JsName, u64>,
    ret_ok_map: &BTreeMap<JsName, u64>,
    allow_return: bool,
) -> bool {
    if f.val_uses[seed.0 as usize].is_empty() {
        return true;
    }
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
                    OpKind::SliceView { ptr, .. } if *ptr == v => {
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
                        }) =>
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
                    OpKind::Unary {
                        op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                        v: u,
                        ..
                    } if *u == v => {}
                    OpKind::Intrinsic { name, .. }
                        if f.interns.str(*name) == Some("ptr_metadata") => {}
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
                        callee: RCallee::Direct { link_name, .. },
                        semantic,
                        args,
                        ..
                    } if !semantic.is_host() => {
                        let Some(callee_str) = f.interns.str(*link_name) else {
                            return false;
                        };
                        let id_mask = id_free_map.get(callee_str).copied().unwrap_or(0);
                        let ret_mask = ret_ok_map.get(callee_str).copied().unwrap_or(0);
                        let mut flows_to_ret = false;
                        for (arg_idx, arg) in args.iter().enumerate() {
                            if *arg != v {
                                continue;
                            }
                            if arg_idx >= 64 {
                                return false;
                            }
                            let bit = 1u64 << arg_idx;
                            if (id_mask & bit) != 0 {
                                // Callee neither observes identity nor returns the param.
                            } else if (ret_mask & bit) != 0 {
                                flows_to_ret = true;
                            } else {
                                return false;
                            }
                        }
                        if flows_to_ret {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                    }
                    _ => return false,
                },
            }
        }
    }
    true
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

    let built: Vec<(JsName, u64, IdFreeFnUses<'_>)> =
        crate::par::map(&candidates, |&(name, func, interns)| {
            let n_params = func.params().len().min(64);
            let mut val_uses: Vec<Vec<IdFreeUse<'_>>> = vec![Vec::new(); func.values.len()];
            let mut cell_uses: Vec<Vec<&mires_jir_ssa::repr::Op>> =
                vec![Vec::new(); func.cells.len()];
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
            let init_mask = if n_params == 64 {
                u64::MAX
            } else {
                (1u64 << n_params) - 1
            };
            (
                name.clone(),
                init_mask,
                IdFreeFnUses {
                    func,
                    interns,
                    pod_flat,
                    val_uses,
                    cell_uses,
                },
            )
        });

    let mut id_free: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut ret_ok: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut fns: Vec<(JsName, IdFreeFnUses<'_>)> = Vec::with_capacity(built.len());
    for (name, init_mask, uses) in built {
        id_free.insert(name.clone(), init_mask);
        ret_ok.insert(name.clone(), init_mask);
        fns.push((name, uses));
    }

    loop {
        let updates: Vec<(usize, u64, u64)> = {
            let id_ref = &id_free;
            let ret_ref = &ret_ok;
            let n_chunks = (crate::par::num_threads() * 4).clamp(1, fns.len().max(1));
            let chunk_size = fns.len().div_ceil(n_chunks);
            let chunks: Vec<std::ops::Range<usize>> = (0..fns.len())
                .step_by(chunk_size)
                .map(|start| start..(start + chunk_size).min(fns.len()))
                .collect();
            let fns_ref = &fns;
            crate::par::map(&chunks, |range| {
                let mut local = Vec::new();
                for idx in range.clone() {
                    let (name, f) = &fns_ref[idx];
                    let cur_id = id_ref.get(name).copied().unwrap_or(0);
                    let cur_ret = ret_ref.get(name).copied().unwrap_or(0);
                    if cur_id == 0 && cur_ret == 0 {
                        continue;
                    }
                    let mut next_id = cur_id;
                    let mut next_ret = cur_ret;
                    let n_params = f.func.params().len().min(64);
                    for i in 0..n_params {
                        let bit = 1u64 << i;
                        if (cur_ret & bit) != 0
                            && !check_identity_free_param(
                                f,
                                f.func.params()[i],
                                id_ref,
                                ret_ref,
                                true,
                            )
                        {
                            next_ret &= !bit;
                            next_id &= !bit;
                        } else if (cur_id & bit) != 0
                            && !check_identity_free_param(
                                f,
                                f.func.params()[i],
                                id_ref,
                                ret_ref,
                                false,
                            )
                        {
                            next_id &= !bit;
                        }
                    }
                    if next_id != cur_id || next_ret != cur_ret {
                        local.push((idx, next_id, next_ret));
                    }
                }
                local
            })
            .into_iter()
            .flatten()
            .collect()
        };
        if updates.is_empty() {
            break;
        }
        for (idx, next_id, next_ret) in updates {
            let name = &fns[idx].0;
            id_free.insert(name.clone(), next_id);
            ret_ok.insert(name.clone(), next_ret);
        }
    }

    id_free.retain(|_, mask| *mask != 0);
    id_free
}

const WIN_CHUNK_MAX_AGG_DEPTH: usize = 4;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum WinChunkTracked {
    Slice,
    Elem,
}

type WinChunkFieldPath = Vec<(u32, u32)>;
type WinChunkAggEntry = (ValueId, WinChunkFieldPath, WinChunkTracked);
type WinChunkAggCellKey = (CellId, WinChunkFieldPath, WinChunkTracked);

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

fn is_same_chunk_slice(table: &TypeTable, pointee: TypeId, target_arr: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(pointee)),
        Some(TypeKind::Slice(el)) if table.peeled(*el) == target_arr
    )
}

fn is_chunk_elem_deref_index_path(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    ptr_ty: TypeId,
    p: ValueId,
    path: &[Proj],
) -> bool {
    let Some((Proj::Deref, rest)) = path.split_first() else {
        return false;
    };
    let Some(mut cur_ty) = value::pointee_of(table, table.peeled(ptr_ty)) else {
        return false;
    };
    let Some((last, mid)) = rest.split_last() else {
        return false;
    };
    let last_is_index = match last {
        Proj::Index(idx) => *idx != p,
        Proj::ConstantIndex { .. } => true,
        _ => false,
    };
    if !last_is_index {
        return false;
    }
    for proj in mid {
        let Proj::Field { field, ty } = *proj else {
            return false;
        };
        if !table
            .field(cur_ty, None, field)
            .is_some_and(|f| f.key == FieldKey::Transparent)
            || table.is_zst(ty)
        {
            return false;
        }
        cur_ty = ty;
    }
    PodFlatPlan::flat_array_shape(table, pod_flat, cur_ty).is_some()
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
    slice_seen: HashSet<ValueId>,
    elem_seen: HashSet<ValueId>,
    slice_queue: Vec<ValueId>,
    elem_queue: Vec<ValueId>,
    agg_seen: HashSet<WinChunkAggEntry>,
    agg_queue: Vec<WinChunkAggEntry>,
    agg_ref_seen: HashSet<WinChunkAggEntry>,
    agg_ref_queue: Vec<WinChunkAggEntry>,
    field_ref_seen: HashSet<(ValueId, WinChunkTracked)>,
    field_ref_queue: Vec<(ValueId, WinChunkTracked)>,
    cell_seen: HashSet<(CellId, WinChunkTracked)>,
    agg_cell_seen: HashSet<WinChunkAggCellKey>,
}

impl WinChunkWorklist {
    fn new(seed: ValueId) -> Self {
        Self {
            slice_seen: HashSet::new(),
            elem_seen: HashSet::new(),
            slice_queue: vec![seed],
            elem_queue: Vec::new(),
            agg_seen: HashSet::new(),
            agg_queue: Vec::new(),
            agg_ref_seen: HashSet::new(),
            agg_ref_queue: Vec::new(),
            field_ref_seen: HashSet::new(),
            field_ref_queue: Vec::new(),
            cell_seen: HashSet::new(),
            agg_cell_seen: HashSet::new(),
        }
    }

    fn has_work(&self) -> bool {
        !self.slice_queue.is_empty()
            || !self.elem_queue.is_empty()
            || !self.agg_queue.is_empty()
            || !self.agg_ref_queue.is_empty()
            || !self.field_ref_queue.is_empty()
    }

    fn push_tracked(&mut self, value: ValueId, kind: WinChunkTracked) {
        match kind {
            WinChunkTracked::Slice => self.slice_queue.push(value),
            WinChunkTracked::Elem => self.elem_queue.push(value),
        }
    }
}

fn step_win_chunk_agg_projs(
    projs: &[Proj],
    path: &[(u32, u32)],
    result: ValueId,
    kind: WinChunkTracked,
    wl: &mut WinChunkWorklist,
) -> bool {
    let mut rem = path.to_vec();
    let mut cur_variant: Option<u32> = None;
    for proj in projs {
        match proj {
            Proj::Downcast { variant: dv } => {
                cur_variant = Some(*dv);
            }
            Proj::Field { field, .. } => {
                let Some(&(exp_var, exp_field)) = rem.last() else {
                    return false;
                };
                let var_ok = cur_variant.is_none_or(|dv| dv == exp_var);
                cur_variant = None;
                if var_ok && *field == exp_field {
                    rem.pop();
                } else {
                    return true;
                }
            }
            _ => return false,
        }
    }
    if rem.is_empty() {
        wl.field_ref_queue.push((result, kind));
    } else {
        wl.agg_ref_queue.push((result, rem, kind));
    }
    true
}

fn step_win_chunk_field_ref(
    site: IdFreeUse<'_>,
    fref: ValueId,
    kind: WinChunkTracked,
    wl: &mut WinChunkWorklist,
) -> bool {
    match site {
        IdFreeUse::EdgeArg(param) => {
            wl.field_ref_queue.push((param, kind));
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if *v == fref && matches!(path.as_slice(), [Proj::Deref]) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::Deref(v) if *v == fref => {
                let Some(r) = op.result else { return false };
                wl.push_tracked(r, kind);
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

fn step_win_chunk_agg_ref(
    site: IdFreeUse<'_>,
    aref: ValueId,
    path: &[(u32, u32)],
    kind: WinChunkTracked,
    wl: &mut WinChunkWorklist,
) -> bool {
    match site {
        IdFreeUse::EdgeArg(param) => {
            wl.agg_ref_queue.push((param, path.to_vec(), kind));
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.agg_ref_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::Deref(v) if *v == aref => {
                let Some(r) = op.result else { return false };
                wl.agg_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: projs,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: projs,
                ..
            } if *v == aref && matches!(projs.first(), Some(Proj::Deref)) => {
                let Some(r) = op.result else { return false };
                step_win_chunk_agg_projs(&projs[1..], path, r, kind, wl)
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

fn step_win_chunk_agg(
    f: &WinChunkFnUses<'_>,
    site: IdFreeUse<'_>,
    agg_val: ValueId,
    path: &[(u32, u32)],
    kind: WinChunkTracked,
    wl: &mut WinChunkWorklist,
) -> bool {
    let Some(&(exp_variant, exp_field)) = path.last() else {
        return false;
    };
    match site {
        IdFreeUse::EdgeArg(param) => {
            wl.agg_queue.push((param, path.to_vec(), kind));
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.agg_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::CellStore { cell, v } if *v == agg_val => {
                if f.cell_addr_taken[cell.0 as usize] {
                    return false;
                }
                if wl.agg_cell_seen.insert((*cell, path.to_vec(), kind)) {
                    for &load_op in &f.cell_loads[cell.0 as usize] {
                        let Some(r) = load_op.result else {
                            return false;
                        };
                        wl.agg_queue.push((r, path.to_vec(), kind));
                    }
                }
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: projs,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: projs,
                ..
            } if *v == agg_val => {
                let Some(r) = op.result else { return false };
                step_win_chunk_agg_projs(projs, path, r, kind, wl)
            }
            OpKind::Aggregate {
                variant, fields, ..
            } if path.len() < WIN_CHUNK_MAX_AGG_DEPTH => {
                let Some(r) = op.result else { return false };
                for (idx, &fld) in fields.iter().enumerate() {
                    if fld == agg_val {
                        let mut next = path.to_vec();
                        next.push((*variant, idx as u32));
                        wl.agg_queue.push((r, next, kind));
                    }
                }
                true
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == agg_val => {
                if variant.is_none_or(|v| v == exp_variant) && *field == exp_field {
                    let Some(r) = op.result else { return false };
                    if path.len() == 1 {
                        wl.push_tracked(r, kind);
                    } else {
                        let mut rest = path.to_vec();
                        rest.pop();
                        wl.agg_queue.push((r, rest, kind));
                    }
                }
                true
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } if *base == agg_val
                && *v != agg_val
                && variant.is_none_or(|dv| dv == exp_variant)
                && *field != exp_field =>
            {
                true
            }
            OpKind::Discriminant(_)
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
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
            wl.slice_queue.push(param);
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.slice_queue.push(r);
                true
            }
            OpKind::CellStore { cell, v } if *v == s => {
                if f.cell_addr_taken[cell.0 as usize] {
                    return false;
                }
                if wl.cell_seen.insert((*cell, WinChunkTracked::Slice)) {
                    for &load_op in &f.cell_loads[cell.0 as usize] {
                        let Some(r) = load_op.result else {
                            return false;
                        };
                        wl.slice_queue.push(r);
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
                    wl.slice_queue.push(r);
                    true
                } else if *kind != CastKind::Transmute
                    && value::is_raw(table, peeled_to)
                    && table.peeled(tp) == target.arr_ty
                {
                    wl.elem_queue.push(r);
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
                    wl.slice_queue.push(r);
                } else {
                    for (idx, &fld) in fields.iter().enumerate() {
                        if fld == s {
                            wl.agg_queue.push((
                                r,
                                vec![(*variant, idx as u32)],
                                WinChunkTracked::Slice,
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
                    wl.slice_queue.push(r);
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
                    wl.slice_queue.push(r);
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
            wl.elem_queue.push(param);
            true
        }
        IdFreeUse::Return | IdFreeUse::Escape => false,
        IdFreeUse::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.elem_queue.push(r);
                true
            }
            OpKind::CellStore { cell, v } if *v == p => {
                if f.cell_addr_taken[cell.0 as usize] {
                    return false;
                }
                if wl.cell_seen.insert((*cell, WinChunkTracked::Elem)) {
                    for &load_op in &f.cell_loads[cell.0 as usize] {
                        let Some(r) = load_op.result else {
                            return false;
                        };
                        wl.elem_queue.push(r);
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
                    wl.elem_queue.push(r);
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
                    wl.elem_queue.push(r);
                } else {
                    for (idx, &fld) in fields.iter().enumerate() {
                        if fld == p {
                            wl.agg_queue.push((
                                r,
                                vec![(*variant, idx as u32)],
                                WinChunkTracked::Elem,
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
                    wl.elem_queue.push(r);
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
                wl.elem_queue.push(res);
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(f.interns.str(*name), Some("offset" | "arith_offset"))
                    && args.first() == Some(&p)
                    && args.get(1) != Some(&p) =>
            {
                let Some(r) = op.result else { return false };
                wl.elem_queue.push(r);
                true
            }
            OpKind::SliceView { ptr, len } if *ptr == p && *len != p => {
                let Some(r) = op.result else { return false };
                if value::pointee_of(table, f.func.values[r].ty)
                    .is_some_and(|rp| is_same_chunk_slice(table, rp, target_arr))
                {
                    wl.slice_queue.push(r);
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
                    wl.slice_queue.push(r);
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
                    wl.elem_queue.push(r);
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
        while let Some((fref, kind)) = wl.field_ref_queue.pop() {
            if !wl.field_ref_seen.insert((fref, kind)) {
                continue;
            }
            for &site in &f.val_uses[fref.0 as usize] {
                if !step_win_chunk_field_ref(site, fref, kind, &mut wl) {
                    return false;
                }
            }
        }
        while let Some((aref, path, kind)) = wl.agg_ref_queue.pop() {
            if !wl.agg_ref_seen.insert((aref, path.clone(), kind)) {
                continue;
            }
            for &site in &f.val_uses[aref.0 as usize] {
                if !step_win_chunk_agg_ref(site, aref, &path, kind, &mut wl) {
                    return false;
                }
            }
        }
        while let Some((agg_val, path, kind)) = wl.agg_queue.pop() {
            if !wl.agg_seen.insert((agg_val, path.clone(), kind)) {
                continue;
            }
            for &site in &f.val_uses[agg_val.0 as usize] {
                if !step_win_chunk_agg(f, site, agg_val, &path, kind, &mut wl) {
                    return false;
                }
            }
        }
        while let Some(s) = wl.slice_queue.pop() {
            if !wl.slice_seen.insert(s) {
                continue;
            }
            for &site in &f.val_uses[s.0 as usize] {
                if !step_win_chunk_slice(f, site, s, target, win_map, shapes_map, &mut wl) {
                    return false;
                }
            }
        }
        while let Some(p) = wl.elem_queue.pop() {
            if !wl.elem_seen.insert(p) {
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
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, AdtMeta, FieldDescriptor, IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor,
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
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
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
        let mut iter_desc = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: iter_name,
                    fields: iter_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        iter_desc.js.fields = iter_fields;

        let other_name = interns.intern_str("Other");
        let f_slot = interns.intern_str("slot");
        let other_fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_slot),
            ty: iter_ty,
            offset: 0,
        }];
        let mut other_desc = mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: other_name,
                    fields: other_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        other_desc.js.fields = other_fields;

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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
}
