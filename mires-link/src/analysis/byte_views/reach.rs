//! Whole-program and intra-procedural reachability for byte-view analysis.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RBlockId, RCallee, RTerm, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, Body, CastKind, ConstTree, DropGlue, UnaryOp};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::analysis::reach::{self, ReachPolicy};
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef, StdCrateIndex};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

/// Collects the unforgeable `DefinitionId::crate_id` values belonging to `core` and `alloc`.
pub(crate) fn collect_std_crate_ids(table: &BTreeMap<JsName, LinkItem>) -> BTreeSet<u64> {
    StdCrateIndex::discover(table).core_and_alloc
}

fn collect_const_refs<'a>(c: &ConstTree, interns: &'a Interns, out: &mut BTreeSet<&'a str>) {
    let _ = visit_const_tree_refs(c, &mut |r| {
        let str_id = match r {
            ConstTreeRef::Global(target) => target.link_name(),
            ConstTreeRef::StaticAccess(stat) => Some(stat.link_name),
            ConstTreeRef::Vtable(vtable) => Some(vtable),
        };
        if let Some(s) = str_id.and_then(|id| interns.str(id)) {
            out.insert(s);
        }
        ControlFlow::<()>::Continue(())
    });
}

/// Builds `(concrete, principal) -> &JsName` for every [`Body::Vtable`] item in `table`.
pub(crate) fn build_vtable_ref_map(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &JsName> {
    let mut map = BTreeMap::new();
    for (name, item) in table {
        if let Some(vtable) = item.jir.body().and_then(Body::as_vtable) {
            map.insert((vtable.concrete, vtable.trait_ref), name);
        }
    }
    map
}

/// Resolves vtable items referenced by a `CastKind::PointerCoercion` from `src_ty` to `dst_ty`,
/// mirroring `lower::js::rvalue::coerce_unsized` + `lockstep_tails` (direct `&T -> &dyn`,
/// multi-level DST struct/tuple tails, and `CoerceUnsized` wrappers such as `Box`/`Rc`/`Pin`).
pub(crate) fn collect_unsize_vtables_with<'a, F>(
    ty_table: &TypeTable,
    src_ty: TypeId,
    dst_ty: TypeId,
    lookup: &mut F,
    out: &mut BTreeSet<&'a str>,
    depth: u32,
) where
    F: FnMut(TypeId, Option<mires_object::jir::semantic::TraitRefKey>) -> Option<&'a str>,
{
    if depth >= 8 || src_ty == dst_ty {
        return;
    }
    let check_pointee =
        |concrete: TypeId, target: TypeId, lookup: &mut F, out: &mut BTreeSet<&'a str>| {
            let dst_peeled = ty_table.peeled(target);
            if let Some(TypeKind::Dynamic { principal, .. }) =
                ty_table.get(dst_peeled).map(|d| &d.kind)
            {
                let conc_peeled = ty_table.peeled(concrete);
                for conc in [concrete, conc_peeled] {
                    if let Some(vname) = lookup(conc, *principal) {
                        out.insert(vname);
                    }
                }
            }
        };
    if let (Some(src_pt), Some(dst_pt)) = (
        value::pointee_of(ty_table, src_ty),
        value::pointee_of(ty_table, dst_ty),
    ) {
        let (mut source, mut target) = (src_pt, dst_pt);
        for _ in 0..16 {
            check_pointee(source, target, lookup, out);
            let step_pair = |a_id: TypeId, b_id: TypeId| -> Option<(TypeId, TypeId)> {
                let (a, b) = (ty_table.get(a_id)?, ty_table.get(b_id)?);
                match (&a.kind, &b.kind) {
                    (
                        TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        },
                        TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        },
                    ) if def_a == def_b => Some((fa.last()?.ty, fb.last()?.ty)),
                    (TypeKind::Tuple(ta), TypeKind::Tuple(tb)) if ta.len() == tb.len() => {
                        Some((*ta.last()?, *tb.last()?))
                    }
                    _ => None,
                }
            };
            if let Some((ns, nt)) = step_pair(source, target) {
                source = ns;
                target = nt;
                continue;
            }
            let (ps, pt) = (ty_table.peeled(source), ty_table.peeled(target));
            if let Some((ns, nt)) = step_pair(ps, pt) {
                source = ns;
                target = nt;
                continue;
            }
            break;
        }
        if let (Some(st), Some(dt)) = (ty_table.unsized_tail(src_pt), ty_table.unsized_tail(dst_pt))
        {
            check_pointee(st.ty, dt.ty, lookup, out);
        }
        return;
    }
    // `CoerceUnsized` wrapper structs (e.g. `Rc<T> -> Rc<dyn Trait>`, `Pin<P>`).
    let s_peeled = ty_table.peeled(src_ty);
    let d_peeled = ty_table.peeled(dst_ty);
    if let (Some(s_fields), Some(d_fields)) = (
        ty_table.struct_fields(s_peeled),
        ty_table.struct_fields(d_peeled),
    ) {
        if s_fields.len() == d_fields.len() {
            for (sf, df) in s_fields.iter().zip(d_fields.iter()) {
                if sf.ty != df.ty {
                    collect_unsize_vtables_with(ty_table, sf.ty, df.ty, lookup, out, depth + 1);
                }
            }
        }
    }
}

pub(super) struct ByteViewReachPolicy<'a, F> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) native_bodies: &'a BTreeMap<JsName, NativeBody>,
    pub(super) vtables:
        BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName>,
}

impl<F: std::borrow::Borrow<Func>> ReachPolicy<JsName> for ByteViewReachPolicy<'_, F> {
    fn expand(&mut self, name: &JsName, enqueue: &mut dyn FnMut(JsName)) {
        if let Some(body) = self.native_bodies.get(name) {
            for ident in reach::native_body_idents(body) {
                if let Some((key, _)) = self.table.get_key_value(ident.as_str()) {
                    enqueue(key.clone());
                }
            }
            return;
        }
        let Some(item) = self.table.get(name) else {
            return;
        };
        if reach::is_host_delegated_body(item, true) {
            return;
        }
        if let (Some(Ok(func)), Some(interns)) = (self.funcs.get(name), item.jir.interns()) {
            let func: &Func = func.borrow();
            let reached = reachable_blocks(func, &interns.types);
            let mut reachable_refs: BTreeSet<&str> = BTreeSet::new();
            let mut has_closure_coercion = false;
            let mut has_host = false;

            for (block_id, block) in func.blocks.iter_enumerated() {
                if !reached.contains(&block_id) {
                    continue;
                }
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Call {
                            callee, semantic, ..
                        } => {
                            if semantic.is_host() {
                                has_host = true;
                            }
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(s) = interns.str(*link_name) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                RCallee::Foreign { symbol, .. } => {
                                    if let Some(s) = interns.str(*symbol) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                RCallee::Indirect { .. }
                                | RCallee::Virtual { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Nop => {}
                            }
                        }
                        OpKind::Intrinsic {
                            name,
                            fallback,
                            args,
                            ..
                        } => {
                            let intr_name = interns.str(*name);
                            if intr_name == Some("const_eval_select") {
                                if let Some(rt_arg) = args.get(2) {
                                    let ty = func.values[*rt_arg].ty;
                                    if let Some(TypeKind::FnDef {
                                        instance: Some(d), ..
                                    }) = value::kind(&interns.types, interns.types.peeled(ty))
                                    {
                                        if let Some(s) = interns.str(d.link_name) {
                                            reachable_refs.insert(s);
                                        }
                                    }
                                }
                            }
                            if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                                if let Some(d) = fallback {
                                    if let Some(s) = interns.str(d.link_name) {
                                        if item.refs.contains(s) {
                                            reachable_refs.insert(s);
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => {
                            if let Some(s) = interns.str(target.link_name) {
                                reachable_refs.insert(s);
                            }
                        }
                        OpKind::Const(c) => {
                            collect_const_refs(c, interns, &mut reachable_refs);
                        }
                        OpKind::VtableEq { vtable, .. } => {
                            if let Some(s) = interns.str(*vtable) {
                                reachable_refs.insert(s);
                            }
                        }
                        OpKind::Cast { kind, from, to, .. } => {
                            if let Some(from_kind) =
                                value::kind(&interns.types, interns.types.peeled(*from))
                            {
                                if let TypeKind::FnDef {
                                    instance: Some(d), ..
                                } = from_kind
                                {
                                    if let Some(s) = interns.str(d.link_name) {
                                        reachable_refs.insert(s);
                                    }
                                } else if matches!(from_kind, TypeKind::Closure { .. }) {
                                    has_closure_coercion = true;
                                }
                            }
                            if *kind == CastKind::PointerCoercion {
                                collect_unsize_vtables_with(
                                    &interns.types,
                                    *from,
                                    *to,
                                    &mut |concrete, principal| {
                                        self.vtables.get(&(concrete, principal)).map(|n| n.as_str())
                                    },
                                    &mut reachable_refs,
                                    0,
                                );
                            }
                        }
                        OpKind::Host { .. } => {
                            has_host = true;
                        }
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Drop {
                            glue: DropGlue::None | DropGlue::Dynamic,
                            ..
                        }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_) => {}
                    }
                }
            }

            // Always follow vtables, statics (non-func items), closure shims when a closure is
            // coerced in a reachable block, and all refs when a host op is reachable — without
            // resurrecting dead direct calls already eliminated by JIR-opt or constant folding.
            for r in &item.refs {
                let s = r.as_str();
                if has_host
                    || s.starts_with("vtable$")
                    || !self.funcs.contains_key(r)
                    || (has_closure_coercion && s.contains("closure"))
                {
                    reachable_refs.insert(s);
                }
            }

            for r in reachable_refs {
                if let Some((key, _)) = self.table.get_key_value(r) {
                    enqueue(key.clone());
                }
            }
        } else {
            for r in &item.refs {
                if self.table.contains_key(r) {
                    enqueue(r.clone());
                }
            }
        }
    }
}

pub(crate) use mires_object::jir::semantic::intrinsic_never_uses_fallback;

pub(crate) fn collect_reachable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> BTreeSet<JsName> {
    let seeds = reach::root_seeds(table, extra_roots, false);
    let mut policy = ByteViewReachPolicy {
        table,
        funcs,
        native_bodies,
        vtables: build_vtable_ref_map(table),
    };
    reach::walk_reachable(seeds, &mut policy)
}

/// Computes the set of reachable blocks in `func`, folding constant `Switch` branches such as
/// `if T::IS_ZST` and `if size_of::<T>() > 32` so dead stdlib branches do not pollute analysis.
///
/// Only folds `UnaryOp::Not` on `bool` and comparison ops on `bool` / unsigned integers so
/// integer bitwise `!`, signed integer comparisons, and floating-point comparisons are never
/// mis-folded.
pub(crate) fn reachable_blocks(func: &Func, ty_table: &TypeTable) -> BTreeSet<RBlockId> {
    let mut consts: IndexVec<ValueId, Option<u128>> = IndexVec::from_elem(None, func.values.len());
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    consts[res] = Some(*bits);
                }
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if let Some(c) = consts[*v] {
                        consts[res] = Some(c);
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ty,
                } => {
                    if matches!(
                        value::kind(ty_table, ty_table.peeled(*ty)),
                        Some(TypeKind::Bool)
                    ) {
                        if let Some(c) = consts[*v] {
                            if c <= 1 {
                                consts[res] = Some(1 - c);
                            }
                        }
                    }
                }
                OpKind::Binary { op: bop, l, r, ty } => {
                    if matches!(
                        value::kind(ty_table, ty_table.peeled(*ty)),
                        Some(TypeKind::Bool | TypeKind::Integer { signed: false, .. })
                    ) {
                        if let (Some(lv), Some(rv)) = (consts[*l], consts[*r]) {
                            let folded = match bop {
                                BinaryOp::Eq => Some(u128::from(lv == rv)),
                                BinaryOp::Ne => Some(u128::from(lv != rv)),
                                BinaryOp::Lt => Some(u128::from(lv < rv)),
                                BinaryOp::Le => Some(u128::from(lv <= rv)),
                                BinaryOp::Gt => Some(u128::from(lv > rv)),
                                BinaryOp::Ge => Some(u128::from(lv >= rv)),
                                BinaryOp::Add
                                | BinaryOp::AddUnchecked
                                | BinaryOp::AddWithOverflow
                                | BinaryOp::Sub
                                | BinaryOp::SubUnchecked
                                | BinaryOp::SubWithOverflow
                                | BinaryOp::Mul
                                | BinaryOp::MulUnchecked
                                | BinaryOp::MulWithOverflow
                                | BinaryOp::Div
                                | BinaryOp::Rem
                                | BinaryOp::BitXor
                                | BinaryOp::BitAnd
                                | BinaryOp::BitOr
                                | BinaryOp::Shl
                                | BinaryOp::ShlUnchecked
                                | BinaryOp::Shr
                                | BinaryOp::ShrUnchecked
                                | BinaryOp::Cmp
                                | BinaryOp::Offset => None,
                            };
                            if let Some(c) = folded {
                                consts[res] = Some(c);
                            }
                        }
                    }
                }
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Unary {
                    op: UnaryOp::Neg | UnaryOp::PtrMetadata,
                    ..
                }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }

    let mut reached = BTreeSet::new();
    if func.blocks.is_empty() {
        return reached;
    }
    let entry = RBlockId(0);
    let mut queue = VecDeque::new();
    reached.insert(entry);
    queue.push_back(entry);

    while let Some(bid) = queue.pop_front() {
        let Some(block) = func.blocks.get(bid) else {
            continue;
        };
        match &block.term {
            RTerm::Goto(target) => {
                if reached.insert(target.block) {
                    queue.push_back(target.block);
                }
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                let scrut_ty = func.values[*scrut].ty;
                let can_fold_switch = matches!(
                    value::kind(ty_table, ty_table.peeled(scrut_ty)),
                    Some(TypeKind::Bool | TypeKind::Integer { .. } | TypeKind::Char)
                );
                if can_fold_switch {
                    if let Some(c) = consts[*scrut] {
                        let target = cases
                            .iter()
                            .find(|case| case.value == c)
                            .map_or(default.block, |case| case.target.block);
                        if reached.insert(target) {
                            queue.push_back(target);
                        }
                        continue;
                    }
                }
                for case in cases {
                    if reached.insert(case.target.block) {
                        queue.push_back(case.target.block);
                    }
                }
                if reached.insert(default.block) {
                    queue.push_back(default.block);
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if reached.insert(normal.block) {
                    queue.push_back(normal.block);
                }
                if reached.insert(unwind.block) {
                    queue.push_back(unwind.block);
                }
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }
    reached
}
