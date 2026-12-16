//! Rewriting `TypeTable` / shared `Interns` and `ConstTree` constants according to an
//! [`EnumReprPlan`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, ConstTree, Constant, Operand, OperandKind, Rvalue, StatementKind, Terminator, TypeId,
};
use mires_object::jir::types::{
    AdtKind, FieldKey, NominalAbi, PinnedBoundary, PointerForm, SpecializedEnumRepr,
    TransparentField, TypeDescriptor, TypeKind, TypeTable,
};

use crate::analysis::type_escape::{peel_global, transparent_step, InternsKey, TypeCycleGuard};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::EnumReprPlan;

/// Computes topological erasure depth for a candidate newtype so inner newtypes are applied
/// before outer newtypes wrapping them.
fn newtype_chain_depth(
    start: TypeId,
    erasures: &BTreeMap<TypeId, TransparentField>,
    mut lookup_inner: impl FnMut(TypeId) -> Option<TypeId>,
) -> u32 {
    let mut cur = start;
    let mut depth = 0u32;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let next = erasures
            .get(&cur)
            .map(|tf| tf.ty)
            .or_else(|| lookup_inner(cur));
        match next {
            Some(n) if n != cur => {
                depth += 1;
                cur = n;
            }
            _ => break,
        }
    }
    depth
}

/// Applies `erasures` to `global_types` before enum niche selection so `Option<Newtype>` observes
/// the exact peeled inner type.
pub(super) fn apply_newtype_erasures_to_global(
    global_types: &mut BTreeMap<TypeId, TypeDescriptor>,
    erasures: &BTreeMap<TypeId, TransparentField>,
) {
    let mut ordered: Vec<(u32, TypeId, TransparentField)> = erasures
        .iter()
        .map(|(&id, &tf)| {
            let depth = newtype_chain_depth(id, erasures, |t| {
                global_types.get(&t).and_then(transparent_step)
            });
            (depth, id, tf)
        })
        .collect();
    ordered.sort_by_key(|&(d, id, _)| (d, id));

    for (_, id, tf) in ordered {
        let target_peeled = peel_global(tf.ty, global_types);
        let Some(target) = global_types.get(&target_peeled).cloned() else {
            continue;
        };
        if let Some(desc) = global_types.get_mut(&id) {
            apply_transparent_facts(desc, tf, &target);
        }
    }

    // Cascade `peeled` + facts on any pre-existing outer transparent / `Pattern` wrappers.
    let wrapper_ids: Vec<TypeId> = global_types
        .values()
        .filter_map(|d| (d.js.peeled != d.id).then_some(d.id))
        .collect();
    for id in wrapper_ids {
        let new_peeled = peel_global(id, global_types);
        if global_types[&id].js.peeled != new_peeled {
            if let Some(target) = global_types.get(&new_peeled).cloned() {
                if let Some(desc) = global_types.get_mut(&id) {
                    copy_peeled_facts(desc, &target);
                }
            }
        }
    }
}

fn apply_transparent_facts(
    desc: &mut TypeDescriptor,
    tf: TransparentField,
    target: &TypeDescriptor,
) {
    desc.js.transparent = Some(tf);
    copy_peeled_facts(desc, target);
    if let Some(field) = desc.js.fields.get_mut(tf.field as usize) {
        field.key = FieldKey::Transparent;
    }
    if let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
        ..
    } = &mut desc.kind
    {
        if let Some(field) = fields.get_mut(tf.field as usize) {
            field.key = FieldKey::Transparent;
        }
    }
}

fn copy_peeled_facts(desc: &mut TypeDescriptor, target: &TypeDescriptor) {
    let crosses_union = desc.js.crosses_transparent_union || target.js.crosses_transparent_union;
    desc.js.peeled = target.js.peeled;
    desc.js.int = target.js.int;
    desc.js.is_indirect = if crosses_union {
        false
    } else {
        target.js.is_indirect
    };
    desc.js.needs_clone = target.js.needs_clone;
    desc.js.enum_repr = target.js.enum_repr;
    desc.js.pointer_form = target.js.pointer_form;
    desc.js.byte_element = target.js.byte_element;
    desc.js.unsized_tail = target.js.unsized_tail;
    desc.js.crosses_transparent_union = crosses_union;
}

/// Applies `plan` (`newtype_erasures`, `decisions`, and `immutable_int_tag_enums`) to every live
/// item's `TypeTable`, deduplicating mutated `Arc<Interns>` by original pointer identity so items
/// from the same crate share one table.
pub(super) fn rewrite_shared_interns(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    plan: &EnumReprPlan,
) {
    rewrite_shared_interns_inner(table, reachable, plan, true);
}

/// Applies `plan` strictly to items in `subset` without scanning or mutating any other item in
/// `table` (used by ThinLTO Stage 2 cache-miss partitions and their cross-partition imports).
pub(super) fn rewrite_subset_interns(
    table: &mut BTreeMap<JsName, LinkItem>,
    subset: &[JsName],
    plan: &EnumReprPlan,
) {
    if plan.decisions.is_empty()
        && plan.newtype_erasures.is_empty()
        && plan.immutable_int_tag_enums.is_empty()
        && !plan.has_synthesized_items()
    {
        return;
    }
    rewrite_shared_interns_inner(table, subset, plan, false);
}

fn rewrite_shared_interns_inner(
    table: &mut BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    plan: &EnumReprPlan,
    cascade_all_table: bool,
) {
    let sentinel_str = plan.sentinel_none.as_ref().map(JsName::as_str);
    let err_box_str = plan.err_box_ctor.as_ref().map(JsName::as_str);

    // Phase 1: immutably borrow `table` to collect unique `Interns` referenced by `names`, then
    // clone and specialize them in parallel before mutating `table`.
    let (mutated_interns, rewritten_arcs) = {
        let mut seen_keys: BTreeSet<InternsKey> = BTreeSet::new();
        let mut unique_interns: Vec<(InternsKey, &Interns)> = Vec::new();
        for name in names {
            let Some(item) = table.get(name) else {
                continue;
            };
            let Some(orig_interns) = item.jir.interns() else {
                continue;
            };
            let key = InternsKey::of(orig_interns);
            if seen_keys.insert(key) {
                unique_interns.push((key, orig_interns));
            }
        }
        if unique_interns.is_empty() {
            return;
        }

        let rewrite_one = |&(key, orig): &(InternsKey, &Interns)| -> (InternsKey, Arc<Interns>) {
            let mut cloned = orig.clone();
            apply_decisions_to_table(
                &mut cloned.types,
                &plan.newtype_erasures,
                &plan.decisions,
                &plan.immutable_int_tag_enums,
                sentinel_str,
                err_box_str,
            );
            split_float_keys_on_int_tag_enums(&mut cloned, &plan.decisions);
            cloned.types.compact_base();
            (key, Arc::new(cloned))
        };

        let built: Vec<(InternsKey, Arc<Interns>)> =
            if unique_interns.len() > 2 && crate::par::num_threads() > 1 {
                crate::par::map(&unique_interns, rewrite_one)
            } else {
                unique_interns.iter().map(rewrite_one).collect()
            };

        let mut mutated_interns: BTreeMap<InternsKey, Arc<Interns>> = BTreeMap::new();
        let mut rewritten_arcs: BTreeSet<InternsKey> = BTreeSet::new();
        for (key, arc) in built {
            rewritten_arcs.insert(InternsKey::of(&arc));
            mutated_interns.insert(key, arc);
        }
        (mutated_interns, rewritten_arcs)
    };

    // Phase 2: swap specialized `Arc<Interns>` handles into `table` and unwrap newly erased
    // `ConstTree::Aggregate` constants. Pin replaced `Arc<Interns>` allocations until both loops
    // finish so glibc tcache cannot reuse an original address while lookups are still live.
    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut pinned_orig: Vec<Arc<Interns>> = Vec::new();
    for name in names {
        if !seen_names.insert(name.as_str()) {
            continue;
        }
        let Some(item) = table.get_mut(name) else {
            continue;
        };
        let Some(orig_interns) = item.jir.interns() else {
            continue;
        };
        let key = InternsKey::of(orig_interns);
        if rewritten_arcs.contains(&key) {
            continue;
        }
        let Some(shared) = mutated_interns.get(&key) else {
            continue;
        };
        if let Some(prev) = item.jir.swap_shared_interns(shared.clone()) {
            pinned_orig.push(prev);
        }
        if !plan.newtype_erasures.is_empty() {
            if let Some(body) = item.jir.body_mut() {
                let _ = rewrite_body_const_trees(body, &shared.types, &plan.newtype_erasures);
            }
        }
    }
    if cascade_all_table {
        // Keep non-reachable items sharing any rewritten `Interns` allocation on the same `Arc` so
        // no downstream table scan can ever observe a pre-specialization `TypeTable`.
        for item in table.values_mut() {
            let Some(orig_interns) = item.jir.interns() else {
                continue;
            };
            let key = InternsKey::of(orig_interns);
            if rewritten_arcs.contains(&key) {
                continue;
            }
            if let Some(shared) = mutated_interns.get(&key) {
                if let Some(prev) = item.jir.swap_shared_interns(shared.clone()) {
                    pinned_orig.push(prev);
                }
                if !plan.newtype_erasures.is_empty() {
                    if let Some(body) = item.jir.body_mut() {
                        let _ =
                            rewrite_body_const_trees(body, &shared.types, &plan.newtype_erasures);
                    }
                }
            }
        }
    }
    drop(pinned_orig);
}

/// Re-applies `plan.newtype_erasures` `ConstTree` rewrites onto `names` after evicted function
/// bodies are re-decoded from their backing objects on a retry.
pub(crate) fn reapply_newtype_const_trees(
    table: &mut BTreeMap<JsName, LinkItem>,
    plan: &EnumReprPlan,
    names: &[JsName],
) {
    if plan.newtype_erasures.is_empty() {
        return;
    }
    for name in names {
        let Some(item) = table.get_mut(name) else {
            continue;
        };
        let Some(snap) = item.jir.snapshot_interns() else {
            continue;
        };
        let Some(interns) = snap.interns() else {
            continue;
        };
        if let Some(body) = item.jir.body_mut() {
            let _ = rewrite_body_const_trees(body, &interns.types, &plan.newtype_erasures);
        }
    }
}

/// Unwraps `ConstTree::Aggregate` wrappers for structs newly erased in `erasures` (without
/// stripping wrappers that were already transparent in the backend) so every downstream pass
/// (`const_fold`, `const_i64_pair`, `partial_escape`, `range`, `witness`, `constant.rs`) sees
/// canonical peeled constants. Returns `true` if at least one `ConstTree::Aggregate` was stripped.
fn rewrite_body_const_trees(
    body: &mut Body,
    types: &TypeTable,
    erasures: &BTreeMap<TypeId, TransparentField>,
) -> bool {
    let mut changed = false;
    match body {
        Body::Static(static_body) => {
            changed |=
                rewrite_const_tree(&mut static_body.init, static_body.ty, types, erasures, 0);
        }
        Body::Vtable(_) => {}
        Body::Function(fn_body) => {
            let mut rewrite_op = |op: &mut Operand| {
                if let OperandKind::Constant(Constant::Memory(tree)) = &mut op.kind {
                    changed |= rewrite_const_tree(tree, op.ty, types, erasures, 0);
                }
            };
            for block in &mut fn_body.blocks {
                for stmt in &mut block.statements {
                    match &mut stmt.kind {
                        StatementKind::Assign { value, .. } => match value {
                            Rvalue::Use(op)
                            | Rvalue::Repeat { value: op, .. }
                            | Rvalue::Cast { value: op, .. }
                            | Rvalue::Unary { value: op, .. }
                            | Rvalue::WrapUnsafeBinder(op) => rewrite_op(op),
                            Rvalue::Binary { left, right, .. } => {
                                rewrite_op(left);
                                rewrite_op(right);
                            }
                            Rvalue::Aggregate { operands, .. } => {
                                for op in operands {
                                    rewrite_op(op);
                                }
                            }
                            Rvalue::Reference { .. }
                            | Rvalue::RawPointer { .. }
                            | Rvalue::Discriminant(_)
                            | Rvalue::CopyForDeref(_)
                            | Rvalue::Reborrow { .. } => {}
                        },
                        StatementKind::Assume(op) => rewrite_op(op),
                        StatementKind::CopyNonOverlapping {
                            source,
                            destination,
                            count,
                        } => {
                            rewrite_op(source);
                            rewrite_op(destination);
                            rewrite_op(count);
                        }
                        StatementKind::SetDiscriminant { .. }
                        | StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                        | StatementKind::Nop => {}
                    }
                }
                match &mut block.terminator {
                    Terminator::Switch { discriminant, .. } => rewrite_op(discriminant),
                    Terminator::Assert { condition, .. } => rewrite_op(condition),
                    Terminator::Call(call) => {
                        if let Some(function) = call.callee.indirect_function_mut() {
                            rewrite_op(function);
                        }
                        for arg in &mut call.arguments {
                            rewrite_op(arg);
                        }
                    }
                    Terminator::Goto(_)
                    | Terminator::Drop { .. }
                    | Terminator::Return
                    | Terminator::Unreachable
                    | Terminator::UnwindResume
                    | Terminator::UnwindTerminate(_)
                    | Terminator::FalseEdge { .. }
                    | Terminator::FalseUnwind { .. } => {}
                }
            }
        }
    }
    changed
}

fn rewrite_const_tree(
    tree: &mut ConstTree,
    ty: TypeId,
    types: &TypeTable,
    erasures: &BTreeMap<TypeId, TransparentField>,
    depth: u32,
) -> bool {
    if depth > 256 {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if let Some(&tf) = erasures.get(&ty) {
        let mut changed = false;
        if let ConstTree::Aggregate(fields) = tree {
            if let TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } = &desc.kind
            {
                let idx = tf.field as usize;
                if fields.len() == sfields.len() && idx < fields.len() {
                    let inner = std::mem::replace(&mut fields[idx], ConstTree::Unit);
                    *tree = inner;
                    changed = true;
                }
            }
        }
        changed |= rewrite_const_tree(tree, tf.ty, types, erasures, depth + 1);
        return changed;
    }
    // Pre-existing backend-transparent wrappers and pattern types were already peeled by
    // `backend/src/jir/encode/constant.rs::const_tree`, so do NOT strip `ConstTree::Aggregate`.
    if let Some(tf) = desc.js.transparent {
        if tf.ty != ty {
            return rewrite_const_tree(tree, tf.ty, types, erasures, depth + 1);
        }
        return false;
    }
    if let TypeKind::Pattern(base) = desc.kind {
        if base != ty {
            return rewrite_const_tree(tree, base, types, erasures, depth + 1);
        }
        return false;
    }

    let mut changed = false;
    match tree {
        ConstTree::Aggregate(fields) => match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields: af, .. } | AdtKind::Union { fields: af, .. },
                ..
            } => {
                for (sub, fd) in fields.iter_mut().zip(af) {
                    changed |= rewrite_const_tree(sub, fd.ty, types, erasures, depth + 1);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if let Some(v) = variants.first() {
                    for (sub, fd) in fields.iter_mut().zip(&v.fields) {
                        changed |= rewrite_const_tree(sub, fd.ty, types, erasures, depth + 1);
                    }
                }
            }
            TypeKind::Tuple(elems) => {
                for (sub, &e_ty) in fields.iter_mut().zip(elems) {
                    changed |= rewrite_const_tree(sub, e_ty, types, erasures, depth + 1);
                }
            }
            TypeKind::Array { element, .. } => {
                let elem = *element;
                for sub in fields.iter_mut() {
                    changed |= rewrite_const_tree(sub, elem, types, erasures, depth + 1);
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for (sub, &u_ty) in fields.iter_mut().zip(upvars) {
                    changed |= rewrite_const_tree(sub, u_ty, types, erasures, depth + 1);
                }
            }
            _ => {}
        },
        ConstTree::ConstSlot { elements, .. } => {
            if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
                desc.kind
            {
                for sub in elements.iter_mut() {
                    changed |= rewrite_const_tree(sub, pointee, types, erasures, depth + 1);
                }
            }
        }
        ConstTree::Variant { variant, fields } => {
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if let Some(v) = variants.get(*variant as usize) {
                    for (sub, fd) in fields.iter_mut().zip(&v.fields) {
                        changed |= rewrite_const_tree(sub, fd.ty, types, erasures, depth + 1);
                    }
                }
            }
        }
        ConstTree::Reference(inner) => {
            if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
                desc.kind
            {
                changed |= rewrite_const_tree(inner, pointee, types, erasures, depth + 1);
            }
        }
        ConstTree::Slice(elems) => {
            let elem_ty = match desc.kind {
                TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => Some(e),
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    match types.get(types.peeled(pointee)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(*e),
                        _ => Some(pointee),
                    }
                }
                _ => None,
            };
            if let Some(e) = elem_ty {
                for sub in elems.iter_mut() {
                    changed |= rewrite_const_tree(sub, e, types, erasures, depth + 1);
                }
            }
        }
        ConstTree::Dyn { data, concrete, .. } => {
            let concrete_ty = *concrete;
            if let ConstTree::Reference(inner) = data.as_mut() {
                changed |= rewrite_const_tree(inner, concrete_ty, types, erasures, depth + 1);
            } else {
                changed |= rewrite_const_tree(data, concrete_ty, types, erasures, depth + 1);
            }
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {}
    }
    changed
}

#[derive(Default)]
struct TableDecisionBuckets {
    fieldless_int_tags: Vec<(TypeId, SpecializedEnumRepr)>,
    null_niches: Vec<(TypeId, SpecializedEnumRepr, TypeId)>,
    sentinel_niches: Vec<(TypeId, SpecializedEnumRepr, TypeId)>,
    err_boxes: Vec<(TypeId, SpecializedEnumRepr, TypeId, TypeId)>,
    payload_int_tags: Vec<(TypeId, SpecializedEnumRepr)>,
}

impl TableDecisionBuckets {
    fn collect(table: &TypeTable, decisions: &BTreeMap<TypeId, SpecializedEnumRepr>) -> Self {
        let mut out = Self::default();
        if decisions.is_empty() {
            return out;
        }
        let mut classify = |id: TypeId, repr: SpecializedEnumRepr, desc: &TypeDescriptor| match repr
        {
            SpecializedEnumRepr::IntTag { fieldless: true } => {
                out.fieldless_int_tags.push((id, repr));
            }
            SpecializedEnumRepr::NullNiche { some_variant, .. } => {
                if let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                {
                    if let Some(payload_ty) = variants
                        .get(some_variant as usize)
                        .and_then(|v| v.fields.first())
                        .map(|f| f.ty)
                    {
                        out.null_niches.push((id, repr, payload_ty));
                    }
                }
            }
            SpecializedEnumRepr::SentinelNiche {
                some_variant,
                some_field,
                ..
            } => {
                if let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                {
                    if let Some(payload_ty) = variants
                        .get(some_variant as usize)
                        .and_then(|v| v.fields.get(some_field as usize))
                        .map(|f| f.ty)
                    {
                        out.sentinel_niches.push((id, repr, payload_ty));
                    }
                }
            }
            SpecializedEnumRepr::ErrBox {
                ok_variant,
                ok_field,
                err_variant,
                err_field,
            } => {
                if let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                {
                    if let (Some(ok_ty), Some(err_ty)) = (
                        variants
                            .get(ok_variant as usize)
                            .and_then(|v| v.fields.get(ok_field as usize))
                            .map(|f| f.ty),
                        variants
                            .get(err_variant as usize)
                            .and_then(|v| v.fields.get(err_field as usize))
                            .map(|f| f.ty),
                    ) {
                        out.err_boxes.push((id, repr, ok_ty, err_ty));
                    }
                }
            }
            SpecializedEnumRepr::IntTag { fieldless: false } => {
                out.payload_int_tags.push((id, repr));
            }
        };
        if table.len() < decisions.len() {
            for desc in table.iter() {
                if let Some(&repr) = decisions.get(&desc.id) {
                    classify(desc.id, repr, desc);
                }
            }
        } else {
            for (&id, &repr) in decisions {
                if let Some(desc) = table.get(id) {
                    classify(id, repr, desc);
                }
            }
        }
        out
    }
}

/// Applies `newtype_erasures`, `decisions`, and `immutable_int_tag_enums` to one `TypeTable`,
/// cascading to transparent/pattern wrappers and references whose pointee transitioned from
/// `is_indirect = true` to `false`.
fn apply_decisions_to_table(
    table: &mut TypeTable,
    newtype_erasures: &BTreeMap<TypeId, TransparentField>,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
    immutable_int_tag_enums: &BTreeSet<TypeId>,
    sentinel_none: Option<&str>,
    err_box_ctor: Option<&str>,
) {
    // Pass 0: Erase single-non-ZST-field newtypes in ascending wrapper depth order, then cascade
    // `peeled` and JS facts onto any pre-existing outer transparent / `Pattern` wrappers.
    if !newtype_erasures.is_empty() {
        let mut ordered: Vec<(u32, TypeId, TransparentField)> =
            if table.len() < newtype_erasures.len() {
                table
                    .iter()
                    .filter_map(|desc| {
                        let &tf = newtype_erasures.get(&desc.id)?;
                        let depth = newtype_chain_depth(desc.id, newtype_erasures, |t| {
                            table.get(t).and_then(transparent_step)
                        });
                        Some((depth, desc.id, tf))
                    })
                    .collect()
            } else {
                newtype_erasures
                    .iter()
                    .filter(|(&id, _)| table.get(id).is_some())
                    .map(|(&id, &tf)| {
                        let depth = newtype_chain_depth(id, newtype_erasures, |t| {
                            table.get(t).and_then(transparent_step)
                        });
                        (depth, id, tf)
                    })
                    .collect()
            };
        ordered.sort_by_key(|&(d, id, _)| (d, id));

        for (_, id, tf) in ordered {
            let target_peeled = table.peeled(tf.ty);
            let Some(target) = table.get(target_peeled).cloned() else {
                continue;
            };
            if let Some(desc) = table.get_mut(id) {
                apply_transparent_facts(desc, tf, &target);
            }
        }

        let outer_wrappers: Vec<(TypeId, TypeId)> = table
            .iter()
            .filter_map(|desc| {
                if desc.js.peeled == desc.id {
                    return None;
                }
                let next_peeled = table.peeled(desc.js.peeled);
                (next_peeled != desc.js.peeled).then_some((desc.id, next_peeled))
            })
            .collect();
        for (id, new_peeled) in outer_wrappers {
            let Some(target) = table.get(new_peeled).cloned() else {
                continue;
            };
            if let Some(desc) = table.get_mut(id) {
                copy_peeled_facts(desc, &target);
            }
        }
    }

    let buckets = TableDecisionBuckets::collect(table, decisions);

    // Pass 1a: `IntTag { fieldless: true }` first so `needs_clone` is false when `NullNiche` /
    // `SentinelNiche` queries its payload.
    for (id, repr) in buckets.fieldless_int_tags {
        table.set_specialized_enum_repr(id, repr);
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = false;
            desc.js.needs_clone = false;
        }
    }

    // Pass 1b: Install `NullNiche`, `SentinelNiche`, and `ErrBox` (`is_indirect = false`) and
    // propagate `needs_clone` to a least fixed point across mutually nested `Option`/`Result`
    // combinations (`Option<Result<T, E>>`, `Result<Option<T>, E>`, `Option<Option<T>>`).
    for &(id, repr, _) in &buckets.null_niches {
        table.set_specialized_enum_repr(id, repr);
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = false;
            desc.js.needs_clone = false;
        }
    }
    for &(id, repr, _) in &buckets.sentinel_niches {
        table.set_specialized_enum_repr(id, repr);
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = false;
            desc.js.needs_clone = false;
        }
    }
    for &(id, repr, _, _) in &buckets.err_boxes {
        table.set_specialized_enum_repr(id, repr);
        let init_clone = !immutable_int_tag_enums.contains(&id);
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = false;
            desc.js.needs_clone = init_clone;
        }
    }
    for (id, repr) in buckets.payload_int_tags {
        table.set_specialized_enum_repr(id, repr);
        if immutable_int_tag_enums.contains(&id) {
            if let Some(desc) = table.get_mut(id) {
                desc.js.needs_clone = false;
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &(id, _, payload_ty) in buckets.null_niches.iter().chain(&buckets.sentinel_niches) {
            if !table.needs_clone(id) && table.needs_clone(table.peeled(payload_ty)) {
                if let Some(desc) = table.get_mut(id) {
                    desc.js.needs_clone = true;
                    changed = true;
                }
            }
        }
        for &(id, _, ok_ty, err_ty) in &buckets.err_boxes {
            if !table.needs_clone(id)
                && (table.needs_clone(table.peeled(ok_ty))
                    || table.needs_clone(table.peeled(err_ty)))
            {
                if let Some(desc) = table.get_mut(id) {
                    desc.js.needs_clone = true;
                    changed = true;
                }
            }
        }
    }
    table.set_sentinel_none(sentinel_none.map(str::to_owned));
    table.set_err_box_ctor(err_box_ctor.map(str::to_owned));

    // Pass 2: Cascade enum facts to transparent and `Pattern` wrappers whose `peeled` changed.
    let wrapper_updates: Vec<(TypeId, Option<SpecializedEnumRepr>, bool, bool)> = table
        .iter()
        .filter_map(|desc| {
            let peeled = desc.js.peeled;
            if peeled == desc.id
                || (!decisions.contains_key(&peeled) && !immutable_int_tag_enums.contains(&peeled))
            {
                return None;
            }
            let target = table.get(peeled)?;
            let is_indirect = if desc.js.crosses_transparent_union {
                false
            } else {
                target.js.is_indirect
            };
            Some((
                desc.id,
                table.specialized_enum_repr(peeled),
                is_indirect,
                target.js.needs_clone,
            ))
        })
        .collect();
    for (id, spec_repr, is_indirect, needs_clone) in wrapper_updates {
        if let Some(spec) = spec_repr {
            table.set_specialized_enum_repr(id, spec);
        }
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = is_indirect;
            desc.js.needs_clone = needs_clone;
        }
    }

    // Pass 3: Cascade `PointerForm::Thin -> PointerForm::Slot` on references whose pointee became
    // direct (`!is_indirect`), then propagate updated `pointer_form` to transparent wrappers.
    let ref_updates: Vec<TypeId> = table
        .iter()
        .filter_map(|desc| {
            if desc.js.pointer_form != Some(PointerForm::Thin) {
                return None;
            }
            let TypeKind::Reference { pointee, .. } = desc.kind else {
                return None;
            };
            if table.is_indirect(pointee) || !value::is_slot_pointee(table, pointee) {
                return None;
            }
            if value::is_str(table, pointee)
                || table.unsized_tail(pointee).is_some()
                || matches!(
                    value::kind(table, pointee),
                    Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. })
                )
            {
                return None;
            }
            Some(desc.id)
        })
        .collect();
    for id in ref_updates {
        if let Some(desc) = table.get_mut(id) {
            desc.js.pointer_form = Some(PointerForm::Slot);
        }
    }

    let ptr_wrapper_updates: Vec<(TypeId, Option<PointerForm>)> = table
        .iter()
        .filter_map(|desc| {
            let peeled = desc.js.peeled;
            if peeled == desc.id {
                return None;
            }
            let target = table.get(peeled)?;
            if target.js.pointer_form != desc.js.pointer_form {
                Some((desc.id, target.js.pointer_form))
            } else {
                None
            }
        })
        .collect();
    for (id, pointer_form) in ptr_wrapper_updates {
        if let Some(desc) = table.get_mut(id) {
            desc.js.pointer_form = pointer_form;
        }
    }
}

/// Splits/isolates `Float`-typed fields on internal uniform `IntTag { fieldless: false }` enums
/// onto dedicated `$f`-suffixed property keys (e.g. `_0` -> `_0$f`) when they either share a key
/// with a non-`Float` variant (such as `F64(f64)` vs `U64(u64)`/`I64(i64)`) or use the global
/// tuple key `_0`.
///
/// Isolating float-only keys (paired with `-0` padding in `value::uniform_int_tag_pad_expr`) keeps
/// V8's hidden-class field representation stably `Double` (`d`) across both `HeapNumber` floats and
/// Smi-valued integral doubles (e.g. `91.0` after Maglev tier-up), preventing cross-enum
/// `HeapObject -> Tagged` Map generalizations and `dependent field representation changed` deopts
/// across unrelated `{ TAG, _0 }` enums.
fn split_float_keys_on_int_tag_enums(
    interns: &mut Interns,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) {
    if decisions.is_empty() {
        return;
    }

    let candidate_ids: Vec<TypeId> = if interns.types.len() < decisions.len() {
        interns
            .types
            .iter()
            .filter_map(|desc| {
                matches!(
                    decisions.get(&desc.id),
                    Some(SpecializedEnumRepr::IntTag { fieldless: false })
                )
                .then_some(desc.id)
            })
            .collect()
    } else {
        decisions
            .iter()
            .filter_map(|(&id, &repr)| {
                (repr == SpecializedEnumRepr::IntTag { fieldless: false }
                    && interns.types.get(id).is_some())
                .then_some(id)
            })
            .collect()
    };

    for id in candidate_ids {
        let Some(desc) = interns.types.get(id) else {
            continue;
        };
        if desc.tag_key().is_some()
            || desc.boundary() != PinnedBoundary::None
            || desc.abi() == NominalAbi::C
        {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if variants.len() < 2 {
            continue;
        }

        let mut union_keys: Vec<String> = Vec::new();
        let mut key_stats: BTreeMap<String, (bool, bool)> = BTreeMap::new();
        let mut eligible = true;
        'scan: for variant in variants {
            for field in &variant.fields {
                if matches!(field.key, FieldKey::Transparent) {
                    continue;
                }
                if interns.types.is_zst(field.ty) {
                    if let FieldKey::Name(sym) = field.key {
                        if matches!(interns.str(sym), Some("__proto__" | value::TAG)) {
                            eligible = false;
                            break 'scan;
                        }
                    }
                    continue;
                }
                let FieldKey::Name(sym) = field.key else {
                    eligible = false;
                    break 'scan;
                };
                let Some(key) = interns.str(sym) else {
                    eligible = false;
                    break 'scan;
                };
                if key == "__proto__" || key == value::TAG {
                    eligible = false;
                    break 'scan;
                }
                let peeled_field_ty = interns.types.peeled(field.ty);
                let Some(field_desc) = interns.types.get(peeled_field_ty) else {
                    eligible = false;
                    break 'scan;
                };
                let is_float = matches!(field_desc.kind, TypeKind::Float(_));
                if !key_stats.contains_key(key) {
                    union_keys.push(key.to_owned());
                    if union_keys.len() > value::UNIFORM_INT_TAG_MAX_KEYS {
                        eligible = false;
                        break 'scan;
                    }
                }
                let entry = key_stats.entry(key.to_owned()).or_insert((false, false));
                if is_float {
                    entry.0 = true;
                } else {
                    entry.1 = true;
                }
            }
        }
        if !eligible || union_keys.is_empty() {
            continue;
        }

        let mut total_keys = union_keys.len();
        let mut occupied: BTreeSet<String> = union_keys.iter().cloned().collect();
        let mut renames: BTreeMap<String, String> = BTreeMap::new();
        for key in &union_keys {
            let &(has_float, has_non_float) = &key_stats[key];
            if !has_float || (!has_non_float && key != "_0") {
                continue;
            }
            let extra = usize::from(has_non_float);
            if total_keys + extra > value::UNIFORM_INT_TAG_MAX_KEYS {
                continue;
            }
            let float_key = format!("{key}$f");
            if occupied.contains(&float_key) {
                continue;
            }
            occupied.insert(float_key.clone());
            total_keys += extra;
            renames.insert(key.clone(), float_key);
        }
        if renames.is_empty() {
            continue;
        }

        // Resolve original -> new `StrId`s before taking a mutable borrow of `interns.types`.
        let mut sym_renames: Vec<(
            mires_object::jir::interns::StrId,
            mires_object::jir::interns::StrId,
        )> = Vec::with_capacity(renames.len());
        let mut float_positions: Vec<(usize, usize, mires_object::jir::interns::StrId)> =
            Vec::new();
        for (orig_k, new_k) in &renames {
            let new_sym = interns.intern_str(new_k);
            let orig_sym = interns.intern_str(orig_k);
            sym_renames.push((orig_sym, new_sym));
        }
        if let Some(desc) = interns.types.get(id) {
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                for (vi, variant) in variants.iter().enumerate() {
                    for (fi, field) in variant.fields.iter().enumerate() {
                        if interns.types.is_zst(field.ty) {
                            continue;
                        }
                        let FieldKey::Name(sym) = field.key else {
                            continue;
                        };
                        let peeled_field_ty = interns.types.peeled(field.ty);
                        if !matches!(
                            interns.types.get(peeled_field_ty).map(|d| &d.kind),
                            Some(TypeKind::Float(_))
                        ) {
                            continue;
                        }
                        if let Some(&(_, new_sym)) =
                            sym_renames.iter().find(|&&(orig, _)| orig == sym)
                        {
                            float_positions.push((vi, fi, new_sym));
                        }
                    }
                }
            }
        }
        if let Some(desc) = interns.types.get_mut(id) {
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &mut desc.kind
            {
                for (vi, fi, new_sym) in float_positions {
                    if let Some(field) = variants.get_mut(vi).and_then(|v| v.fields.get_mut(fi)) {
                        field.key = FieldKey::Name(new_sym);
                    }
                }
            }
        }
    }
}
