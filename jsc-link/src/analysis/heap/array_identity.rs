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
use rcgjs_object::jir::semantic::{BinaryOp, CastKind, DropGlue};
use rcgjs_object::jir::types::{TypeId, TypeKind, TypeTable};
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
