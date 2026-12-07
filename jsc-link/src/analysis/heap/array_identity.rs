//! Inter-procedural identity-free array parameter analysis.
//!
//! Computes the per-function bitmask (bits `0..64`) of parameters proven never to observe pointer
//! identity (`===`, `ptr_eq`, `addr`, `offset_from`, `unwindow`, `dealloc`, `transmute`, or escape
//! via return/global/opaque call), enabling zero-Proxy `TypedArray.prototype.subarray` views for
//! `&[E; N]` chunks passed into pure leaf helpers.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_jir_ssa::repr::{CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, DropGlue, UnaryOp,
};
use rcgjs_object::jir::types::{FieldKey, TypeId, TypeKind, TypeTable};
use rcgjs_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

fn is_pure_value_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    match value::kind(table, peeled) {
        Some(
            TypeKind::Integer { .. } | TypeKind::Float { .. } | TypeKind::Bool | TypeKind::Char,
        ) => true,
        Some(TypeKind::Array { element, .. }) => is_pure_value_ty(table, *element),
        _ => false,
    }
}

fn ptr_elem_family(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let pointee = value::pointee_of(table, peeled)?;
    let p = table.peeled(pointee);
    match value::kind(table, p) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
            let e = table.peeled(*element);
            is_pure_value_ty(table, e).then_some(e)
        }
        _ => is_pure_value_ty(table, p).then_some(p),
    }
}

fn same_scalar_ptr_family(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    matches!(
        (ptr_elem_family(table, from), ptr_elem_family(table, to)),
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
                            if !is_pure_value_ty(ty_table, f.func.values[r].ty) {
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
                            if !is_pure_value_ty(ty_table, f.func.values[r].ty) {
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
                        op: rcgjs_object::jir::semantic::UnaryOp::PtrMetadata,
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
                    } if same_scalar_ptr_family(ty_table, *from, *to) => {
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

pub(super) fn compute_identity_free_array_params<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable_jir: &BTreeSet<JsName>,
) -> BTreeMap<JsName, u64> {
    let candidates: Vec<&JsName> = reachable_jir
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|item| item.kind == ItemKind::Fn && item.jir.interns().is_some())
                && funcs
                    .get(*name)
                    .and_then(|r| r.as_ref().ok())
                    .is_some_and(|f| !f.borrow().params().is_empty())
        })
        .collect();
    if candidates.is_empty() {
        return BTreeMap::new();
    }

    let built: Vec<(JsName, u64, IdFreeFnUses<'_>)> = crate::par::map(&candidates, |&name| {
        let item = &table[name];
        let func: &Func = funcs[name].as_ref().expect("filtered Ok func").borrow();
        let interns = item.jir.interns().expect("filtered interns");
        let n_params = func.params().len().min(64);
        let mut val_uses: Vec<Vec<IdFreeUse<'_>>> = vec![Vec::new(); func.values.len()];
        let mut cell_uses: Vec<Vec<&mires_jir_ssa::repr::Op>> = vec![Vec::new(); func.cells.len()];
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
    init_mask: u64,
    param_shapes: Vec<Option<WinChunkTarget>>,
}

/// Structural chunk-slice parameter shape for a slice pointer `&[[E; N]]` / `&mut [[E; N]]` /
/// `*const [[E; N]]` / `*mut [[E; N]]` over a flat non-empty scalar array `[E; N]` (`N > 0`,
/// `!is_indirect(E)`, `!is_zst(E)`, `E` not an array).
fn chunk_slice_param_shape(table: &TypeTable, ty: TypeId) -> Option<WinChunkTarget> {
    let peeled = table.peeled(ty);
    let pointee = match value::kind(table, peeled)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => *pointee,
        _ => return None,
    };
    let TypeKind::Slice(element) = value::kind(table, table.peeled(pointee))? else {
        return None;
    };
    let arr_ty = table.peeled(*element);
    let TypeKind::Array {
        element: arr_elem,
        length,
    } = value::kind(table, arr_ty)?
    else {
        return None;
    };
    if *length == 0
        || table.is_indirect(*arr_elem)
        || table.is_zst(*arr_elem)
        || matches!(
            value::kind(table, table.peeled(*arr_elem)),
            Some(TypeKind::Array { .. })
        )
    {
        return None;
    }
    Some(WinChunkTarget {
        arr_ty,
        len: *length,
        elem_size: value::size_of(table, *arr_elem),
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
    matches!(
        value::kind(table, table.peeled(cur_ty)),
        Some(TypeKind::Array { .. })
    )
}

struct WinChunkFnUses<'a> {
    func: &'a Func,
    interns: &'a Interns,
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
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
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
                } else if value::is_raw(table, peeled_to) && table.peeled(tp) == target.arr_ty {
                    wl.elem_queue.push(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                let Some(r) = op.result else { return false };
                for (idx, &fld) in fields.iter().enumerate() {
                    if fld == s {
                        wl.agg_queue.push((
                            r,
                            vec![(*variant, idx as u32)],
                            WinChunkTracked::Slice,
                        ));
                    }
                }
                true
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
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                args,
                ..
            } => {
                let Some(callee_str) = f.interns.str(*link_name) else {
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
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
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
            } if *v == p && is_chunk_elem_deref_index_path(table, f.func.values[p].ty, p, path) => {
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
/// records directly without `__rt.chunk_slice` `Proxy` wrapping.
pub(super) fn compute_windowed_chunk_slice_params<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable_jir: &BTreeSet<JsName>,
) -> BTreeMap<JsName, u64> {
    let candidates: Vec<WinChunkCandidate<'_>> = reachable_jir
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            if item.kind != ItemKind::Fn
                || item.linkage.is_exported()
                || !matches!(
                    item.jir.body().and_then(|b| b.semantic()),
                    Some(BodySemantic::Ordinary)
                )
            {
                return None;
            }
            let interns = item.jir.interns()?;
            let func: &Func = funcs.get(name)?.as_ref().ok()?.borrow();
            let n_params = func.params().len().min(64);
            if n_params == 0 {
                return None;
            }
            let mut init_mask = 0u64;
            let mut param_shapes = Vec::with_capacity(n_params);
            for (i, &p) in func.params().iter().take(n_params).enumerate() {
                let shape = chunk_slice_param_shape(&interns.types, func.values[p].ty);
                if shape.is_some() {
                    init_mask |= 1u64 << i;
                }
                param_shapes.push(shape);
            }
            (init_mask != 0).then_some(WinChunkCandidate {
                name,
                init_mask,
                param_shapes,
            })
        })
        .collect();
    if candidates.is_empty() {
        return BTreeMap::new();
    }

    let built: Vec<(JsName, u64, WinChunkFnUses<'_>)> = crate::par::map(&candidates, |cand| {
        let name = cand.name;
        let init_mask = cand.init_mask;
        let param_shapes = &cand.param_shapes;
        let item = &table[name];
        let func: &Func = funcs[name].as_ref().expect("filtered Ok func").borrow();
        let interns = item.jir.interns().expect("filtered interns");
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
