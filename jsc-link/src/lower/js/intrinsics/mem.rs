//! Type layout, memory read/write, swap, transmute, fill, compare, and `raw_eq` intrinsics.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{Carrier, CellId, OpKind, Proj, RBlockId, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::semantic::CastKind;
use rcgjs_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, IntRepr, PointerForm, RepresentationCandidate, TypeId, TypeKind,
};

use super::super::{decline, match_shim_member, pod_codec, shim_call, value, JsCx, Res};
use super::{Intrinsic, Outcome};

/// The vtable slots the layout intrinsics read: `[drop, size, align, methods...]`.
const VTABLE_SIZE_SLOT: f64 = 1.0;
const VTABLE_ALIGN_SLOT: f64 = 2.0;

/// The parameters `raw_eq` binds an array's element and index to.
const RAW_EQ_ELEMENT: &str = "$e";
const RAW_EQ_INDEX: &str = "$i";

/// Direct field access pattern for `typed_swap_nonoverlapping` on a plain indirect struct/enum/tuple.
enum BareSwapAccess {
    /// Named property keys on a plain JS object (`a.k`, `b.k`).
    Props(Vec<String>),
    /// Positional indices on a non-empty JS tuple array (`a[0]`, `b[0]`, ...).
    Indices(usize),
    /// Shallow own-property swap via `Object.assign({}, a)` + `__rt.overwrite` for large enums (>12 keys).
    Overwrite,
}

fn bare_swap_access_for(cx: &JsCx<'_>, pointee: TypeId) -> Option<BareSwapAccess> {
    let table = cx.table;
    if table.is_zst(pointee)
        || table.crosses_transparent_union(pointee)
        || cx.soa_layout(pointee).is_some()
    {
        return None;
    }
    let peeled = table.peeled(pointee);
    if !table.is_indirect(peeled)
        || !value::is_slot_pointee(table, peeled)
        || table.unsized_tail(peeled).is_some()
        || value::is_str(table, peeled)
    {
        return None;
    }
    let desc = table.get(peeled)?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if cx.heap().native_string_enabled
                && desc.candidate() == RepresentationCandidate::String
            {
                return Some(BareSwapAccess::Props(vec![
                    "s".to_owned(),
                    "cap".to_owned(),
                ]));
            }
            if cx.heap().native_vec_enabled
                && crate::analysis::heap::is_direct_global_vec_ty(table, peeled)
            {
                return Some(BareSwapAccess::Props(vec![
                    "buf".to_owned(),
                    "len".to_owned(),
                ]));
            }
            let candidate_safe = !matches!(
                desc.boundary_kind(),
                rcgjs_object::jir::types::BoundaryKind::StdHashMap
                    | rcgjs_object::jir::types::BoundaryKind::StdHashSet
                    if cx.nested_clone.map || !cx.all_baseline_carriers()
            ) && match desc.candidate() {
                RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum => true,
                RepresentationCandidate::Vec
                | RepresentationCandidate::String
                | RepresentationCandidate::Box => cx.all_baseline_carriers(),
                RepresentationCandidate::BTreeMap => {
                    !cx.nested_clone.map && cx.all_baseline_carriers()
                }
            };
            if !candidate_safe || fields.is_empty() || fields.len() > 12 {
                return None;
            }
            let mut keys = Vec::with_capacity(fields.len());
            for field in fields {
                let k = value::key_name(cx.interns, field.key)?;
                if k == "__proto__" || keys.contains(&k) {
                    return None;
                }
                keys.push(k);
            }
            Some(BareSwapAccess::Props(keys))
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if desc.tag_key().is_none()
            && matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
            ) =>
        {
            if let Some(payload_keys) = value::uniform_int_tag_keys(table, cx.interns, peeled) {
                let mut keys = Vec::with_capacity(1 + payload_keys.len());
                keys.push(value::TAG.to_owned());
                keys.extend(payload_keys);
                return Some(BareSwapAccess::Props(keys));
            }
            let mut keys: Vec<String> = vec![value::TAG.to_owned()];
            let mut valid_keys = true;
            for variant in variants {
                for field in &variant.fields {
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    let Some(k) = value::key_name(cx.interns, field.key) else {
                        valid_keys = false;
                        break;
                    };
                    if k == "__proto__" || k == value::TAG {
                        valid_keys = false;
                        break;
                    }
                    if !keys.contains(&k) {
                        keys.push(k);
                    }
                }
                if !valid_keys {
                    break;
                }
            }
            if !valid_keys {
                return None;
            }
            let is_int_tag_multi = matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::IntTag { fieldless: false })
            ) && variants.len() >= 2;
            if !is_int_tag_multi
                && keys.len() > 1
                && keys.len() <= 1 + value::UNIFORM_INT_TAG_MAX_KEYS
            {
                Some(BareSwapAccess::Props(keys))
            } else if keys.len() > 1 {
                Some(BareSwapAccess::Overwrite)
            } else {
                None
            }
        }
        TypeKind::Tuple(elems) if !elems.is_empty() && elems.len() <= 12 => {
            Some(BareSwapAccess::Indices(elems.len()))
        }
        _ => None,
    }
}

fn is_thin_ref_to_peeled_for(
    table: &rcgjs_object::jir::TypeTable,
    from: TypeId,
    to: TypeId,
    peeled: TypeId,
) -> bool {
    if value::is_raw(table, from)
        || !value::is_raw(table, to)
        || table.pointer_form(from) != Some(PointerForm::Thin)
    {
        return false;
    }
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    !table.crosses_transparent_union(from_pt)
        && !table.crosses_transparent_union(to_pt)
        && table.peeled(from_pt) == peeled
        && table.peeled(to_pt) == peeled
}

fn both_baseline_for(cx: &JsCx<'_>, a: ValueId, b: ValueId) -> bool {
    cx.func
        .values
        .get(a)
        .is_some_and(|d| d.carrier == Carrier::Baseline)
        && cx
            .func
            .values
            .get(b)
            .is_some_and(|d| d.carrier == Carrier::Baseline)
}

fn cell_unmodified_before_swap_for(
    cx: &JsCx<'_>,
    def_val: ValueId,
    cell: CellId,
    swap_args: &[ValueId],
) -> bool {
    let Some((blk_idx, def_op_idx)) = cx.def_loc(def_val) else {
        return false;
    };
    let Some(block) = cx.func.blocks.get(RBlockId(blk_idx)) else {
        return false;
    };
    let mut found_swap = false;
    let mut saw_store_before_swap = false;
    for op in block.all_ops().skip(def_op_idx as usize + 1) {
        match &op.kind {
            OpKind::CellStore { cell: c, .. } if *c == cell => {
                if !found_swap {
                    saw_store_before_swap = true;
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if cx.interns.str(*name) == Some("typed_swap_nonoverlapping")
                    && args.as_slice() == swap_args =>
            {
                if found_swap || saw_store_before_swap {
                    return false;
                }
                found_swap = true;
            }
            _ => {}
        }
    }
    found_swap
}

/// Checks whether `val` is a single-use `Cast`/`RawView` chain feeding `typed_swap_nonoverlapping`
/// that can bypass `__rt.box` completely and return the bare JS object/cell directly.
fn collect_direct_swap_chain(
    cx: &JsCx<'_>,
    val: ValueId,
    peeled: TypeId,
    swap_args: &[ValueId],
    use_counts: &[u32],
    out_chain: &mut Vec<ValueId>,
) -> bool {
    let table = cx.table;
    let mut cur = val;
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(cur) {
        if use_counts.get(cur.0 as usize).copied().unwrap_or(0) != 1 {
            return false;
        }
        out_chain.push(cur);
        let Some(op) = cx.def_of(cur) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => cur = *inner,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                v,
                from,
                to,
            } => {
                return is_thin_ref_to_peeled_for(table, *from, *to, peeled)
                    && both_baseline_for(cx, cur, *v);
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if matches!(path.as_slice(), [Proj::Deref]) => {
                let (Ok(from), Ok(to)) = (cx.ty_of(*v), cx.ty_of(cur)) else {
                    return false;
                };
                return is_thin_ref_to_peeled_for(table, from, to, peeled)
                    && both_baseline_for(cx, cur, *v);
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if path.is_empty() => {
                let (Ok(val_ty), Ok(to_ty)) = (cx.ty_of(*v), cx.ty_of(cur)) else {
                    return false;
                };
                let Some(to_pt) = value::pointee_of(table, to_ty) else {
                    return false;
                };
                return value::is_raw(table, to_ty)
                    && !table.crosses_transparent_union(val_ty)
                    && !table.crosses_transparent_union(to_pt)
                    && table.peeled(val_ty) == peeled
                    && table.peeled(to_pt) == peeled
                    && both_baseline_for(cx, cur, *v);
            }
            OpKind::RawView {
                root: Root::Cell(cell),
                path,
                ..
            } if path.is_empty() => {
                if cx.cell_boxed(*cell)
                    || cx.is_unboxed_map_key_cell(*cell)
                    || cx
                        .func
                        .values
                        .get(cur)
                        .is_none_or(|d| d.carrier != Carrier::Baseline)
                {
                    return false;
                }
                let (Ok(cell_ty), Ok(to_ty)) = (cx.cell_ty(*cell), cx.ty_of(cur)) else {
                    return false;
                };
                let Some(to_pt) = value::pointee_of(table, to_ty) else {
                    return false;
                };
                return value::is_raw(table, to_ty)
                    && !table.crosses_transparent_union(cell_ty)
                    && !table.crosses_transparent_union(to_pt)
                    && table.peeled(cell_ty) == peeled
                    && table.peeled(to_pt) == peeled
                    && cell_unmodified_before_swap_for(cx, cur, *cell, swap_args);
            }
            _ => return false,
        }
    }
    false
}

/// Computes single-use `Cast`/`RawView` values whose sole consumer is a direct bare-aggregate
/// `typed_swap_nonoverlapping` intrinsic so `emit.rs` can bypass `__rt.box` for them.
pub(in super::super) fn direct_swap_bare_args(
    cx: &mut JsCx<'_>,
) -> std::collections::BTreeSet<ValueId> {
    let mut use_counts = vec![0u32; cx.func.values.len()];
    for block in &cx.func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if let Some(slot) = use_counts.get_mut(v.0 as usize) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = use_counts.get_mut(v.0 as usize) {
                *slot = slot.saturating_add(1);
            }
        });
    }

    let mut swaps: Vec<(TypeId, Vec<ValueId>)> = Vec::new();
    for block in &cx.func.blocks {
        for op in block.all_ops() {
            if let OpKind::Intrinsic {
                name, types, args, ..
            } = &op.kind
            {
                if cx.interns.str(*name) == Some("typed_swap_nonoverlapping")
                    && args.len() >= 2
                    && !types.is_empty()
                {
                    swaps.push((types[0], args.clone()));
                }
            }
        }
    }

    let mut out = std::collections::BTreeSet::new();
    for (pointee, args) in swaps {
        if bare_swap_access_for(cx, pointee).is_none() {
            continue;
        }
        let peeled = cx.table.peeled(pointee);
        let mut chain_x = Vec::new();
        let mut chain_y = Vec::new();
        let x_ok = cx.is_direct_ref_copy_cast(args[0])
            || collect_direct_swap_chain(cx, args[0], peeled, &args, &use_counts, &mut chain_x);
        if !x_ok {
            continue;
        }
        let y_ok = cx.is_direct_ref_copy_cast(args[1])
            || collect_direct_swap_chain(cx, args[1], peeled, &args, &use_counts, &mut chain_y);
        if !y_ok {
            continue;
        }
        out.extend(chain_x);
        out.extend(chain_y);
    }
    out
}

/// How an argument of `typed_swap_nonoverlapping` maps to its underlying bare JS object.
enum BareSwapArg {
    /// Already lowered as a bare JS object via `is_direct_ref_copy_cast` or `direct_swap_bare_args`.
    DirectArg,
    /// Inline pointer expression whose lowering may be `__rt.box(inner)`.
    InlineBox,
    /// Non-inline SSA thin-reference value whose JS expression is the bare object itself.
    DirectSsaValue(ValueId),
    /// Non-boxed indirect local cell unmodified between its `RawView` and this swap.
    DirectCell(CellId),
    /// Inlined field-projected `RawView` walked directly via `walk_place` + `read_place` (zero slot).
    DirectPlace(Root, Vec<Proj>),
    /// Materialized `__rt.box(...)` / field slot local, safe to dereference via `slot.$b[slot.$o]`.
    BoxedSlotArg,
}

/// Validates a field-projected `RawView { root, path }` for bare-aggregate swap lowering.
/// Returns `Some(has_pod_elem_risk)` when `path` is a safe `Deref`/`Downcast`/`Field` chain
/// landing on `peeled` without crossing unions, SoA layouts, or unsafe raw byte derefs.
fn validate_field_projected_raw_view(
    cx: &JsCx<'_>,
    cur: ValueId,
    root: Root,
    path: &[Proj],
    peeled: TypeId,
) -> Option<bool> {
    if path.is_empty() || matches!(path, [Proj::Deref]) {
        return None;
    }
    let has_field = path.iter().any(|p| matches!(p, Proj::Field { .. }));
    if !has_field
        || !path
            .iter()
            .all(|p| matches!(p, Proj::Deref | Proj::Downcast { .. } | Proj::Field { .. }))
    {
        return None;
    }
    let table = cx.table;
    let to_ty = cx.ty_of(cur).ok()?;
    let to_pt = value::pointee_of(table, to_ty)?;
    if !value::is_raw(table, to_ty)
        || table.crosses_transparent_union(to_pt)
        || table.peeled(to_pt) != peeled
    {
        return None;
    }
    match root {
        Root::Value(v) => {
            if !both_baseline_for(cx, cur, v) {
                return None;
            }
        }
        Root::Cell(c) => {
            if cx.cell_boxed(c)
                || cx.is_unboxed_map_key_cell(c)
                || cx
                    .func
                    .values
                    .get(cur)
                    .is_none_or(|d| d.carrier != Carrier::Baseline)
            {
                return None;
            }
        }
    }
    let mut ty = cx.func.root_ty(root)?;
    let mut has_pod_elem_risk = false;
    for proj in path {
        if cx.soa_layout(ty).is_some() {
            return None;
        }
        let step_peeled = table.peeled(ty);
        if matches!(
            value::kind(table, step_peeled),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        ) {
            return None;
        }
        match proj {
            Proj::Deref => {
                let pt = value::pointee_of(table, ty)?;
                if cx.soa_layout(pt).is_some() || table.crosses_transparent_union(pt) {
                    return None;
                }
                if value::is_raw(table, ty) {
                    if cx.byte_views.raw_byte_derefs() || !table.is_indirect(table.peeled(pt)) {
                        return None;
                    }
                } else if table.pointer_form(ty) != Some(PointerForm::Thin) {
                    return None;
                }
                ty = pt;
            }
            Proj::Downcast { .. } => {}
            Proj::Field { ty: field_ty, .. } => {
                if table.is_indirect(ty)
                    && pod_codec::classify_pod_elem_dag(table, cx.interns, ty, to_pt, true)
                        .is_some_and(|(count, _)| count >= 2)
                {
                    has_pod_elem_risk = true;
                }
                if cx.soa_layout(*field_ty).is_some() {
                    return None;
                }
                ty = *field_ty;
            }
            _ => return None,
        }
    }
    if table.crosses_transparent_union(ty) || table.peeled(ty) != peeled {
        return None;
    }
    Some(has_pod_elem_risk)
}

fn classify_bare_swap_arg_for(
    cx: &mut JsCx<'_>,
    val: ValueId,
    peeled: TypeId,
    swap_args: &[ValueId],
) -> Option<BareSwapArg> {
    if cx.is_direct_ref_copy_cast(val) || cx.is_direct_swap_bare_arg(val) {
        return Some(BareSwapArg::DirectArg);
    }
    let table = cx.table;
    let mut cur = val;
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(cur) {
        let op = cx.def_of(cur)?;
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => cur = *inner,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                v,
                from,
                to,
            } => {
                if !is_thin_ref_to_peeled_for(table, *from, *to, peeled)
                    || !both_baseline_for(cx, cur, *v)
                {
                    return None;
                }
                return Some(if cx.is_inline(val) {
                    BareSwapArg::InlineBox
                } else if !cx.is_inline(*v) {
                    BareSwapArg::DirectSsaValue(*v)
                } else {
                    BareSwapArg::BoxedSlotArg
                });
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if matches!(path.as_slice(), [Proj::Deref]) => {
                let (from, to) = (cx.ty_of(*v).ok()?, cx.ty_of(cur).ok()?);
                if !is_thin_ref_to_peeled_for(table, from, to, peeled)
                    || !both_baseline_for(cx, cur, *v)
                {
                    return None;
                }
                return Some(if cx.is_inline(val) {
                    BareSwapArg::InlineBox
                } else if !cx.is_inline(*v) {
                    BareSwapArg::DirectSsaValue(*v)
                } else {
                    BareSwapArg::BoxedSlotArg
                });
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if path.is_empty() => {
                let (val_ty, to_ty) = (cx.ty_of(*v).ok()?, cx.ty_of(cur).ok()?);
                let to_pt = value::pointee_of(table, to_ty)?;
                if !value::is_raw(table, to_ty)
                    || table.crosses_transparent_union(val_ty)
                    || table.crosses_transparent_union(to_pt)
                    || table.peeled(val_ty) != peeled
                    || table.peeled(to_pt) != peeled
                    || !both_baseline_for(cx, cur, *v)
                {
                    return None;
                }
                return Some(if cx.is_inline(val) {
                    BareSwapArg::InlineBox
                } else if !cx.is_inline(*v) {
                    BareSwapArg::DirectSsaValue(*v)
                } else {
                    BareSwapArg::BoxedSlotArg
                });
            }
            OpKind::RawView {
                root: Root::Cell(cell),
                path,
                ..
            } if path.is_empty() => {
                if cx.cell_boxed(*cell)
                    || cx.is_unboxed_map_key_cell(*cell)
                    || cx
                        .func
                        .values
                        .get(cur)
                        .is_none_or(|d| d.carrier != Carrier::Baseline)
                {
                    return None;
                }
                let cell_ty = cx.cell_ty(*cell).ok()?;
                let to_ty = cx.ty_of(cur).ok()?;
                let to_pt = value::pointee_of(table, to_ty)?;
                if !value::is_raw(table, to_ty)
                    || table.crosses_transparent_union(cell_ty)
                    || table.crosses_transparent_union(to_pt)
                    || table.peeled(cell_ty) != peeled
                    || table.peeled(to_pt) != peeled
                {
                    return None;
                }
                return Some(if cx.is_inline(val) {
                    BareSwapArg::InlineBox
                } else if cell_unmodified_before_swap_for(cx, cur, *cell, swap_args) {
                    BareSwapArg::DirectCell(*cell)
                } else {
                    BareSwapArg::BoxedSlotArg
                });
            }
            OpKind::RawView { root, path, .. } => {
                let has_pod_elem_risk =
                    validate_field_projected_raw_view(cx, cur, *root, path, peeled)?;
                if cx.is_inline(val) {
                    return Some(BareSwapArg::DirectPlace(*root, path.clone()));
                }
                return (!has_pod_elem_risk).then_some(BareSwapArg::BoxedSlotArg);
            }
            _ => return None,
        }
    }
    None
}

fn materialize_bare_swap_arg_for(
    cx: &mut JsCx<'_>,
    arg_val: ValueId,
    kind: BareSwapArg,
    stmts: &mut Vec<Stmt>,
) -> Res<Expr> {
    match kind {
        BareSwapArg::DirectArg => cx.expr_of(arg_val),
        BareSwapArg::DirectSsaValue(v) => cx.expr_of(v),
        BareSwapArg::DirectCell(cell) => cx.cell_expr(cell),
        BareSwapArg::DirectPlace(root, path) => {
            let walk = cx.walk_place(&root, &path)?;
            Ok(cx.read_place(&walk.place))
        }
        BareSwapArg::InlineBox => {
            let expr = cx.expr_of(arg_val)?;
            match unwrap_inline_rt_box(expr) {
                Ok((prefix, inner)) => {
                    stmts.extend(prefix.into_iter().map(jsast::expr_stmt));
                    Ok(inner)
                }
                Err(slot) => {
                    let slot = cx.bind_temp_if_needed(slot, stmts);
                    Ok(ptr::slot_element(slot))
                }
            }
        }
        BareSwapArg::BoxedSlotArg => {
            let slot = cx.expr_of(arg_val)?;
            let slot = cx.bind_temp_if_needed(slot, stmts);
            Ok(ptr::slot_element(slot))
        }
    }
}

/// Lowers `typed_swap_nonoverlapping::<T>(x, y)` on plain indirect structs/enums/tuples directly
/// BEFORE operand materialization so inlined field-projected `RawView`s and `__rt.box(...)`
/// expressions are bypassed cleanly without emitting throwaway slot temporaries in `prelude`.
pub(super) fn try_lower_bare_swap(
    cx: &mut JsCx<'_>,
    pointee: TypeId,
    args: &[ValueId],
) -> Res<Option<Vec<Stmt>>> {
    if !cx.opts.is_optimized() || args.len() < 2 {
        return Ok(None);
    }
    let Some(access) = bare_swap_access_for(cx, pointee) else {
        return Ok(None);
    };
    let peeled = cx.table.peeled(pointee);
    let Some(x_kind) = classify_bare_swap_arg_for(cx, args[0], peeled, args) else {
        return Ok(None);
    };
    let Some(y_kind) = classify_bare_swap_arg_for(cx, args[1], peeled, args) else {
        return Ok(None);
    };
    let mut stmts = Vec::new();
    let a_expr = materialize_bare_swap_arg_for(cx, args[0], x_kind, &mut stmts)?;
    let a = cx.bind_temp_if_needed(a_expr, &mut stmts);
    let b_expr = materialize_bare_swap_arg_for(cx, args[1], y_kind, &mut stmts)?;
    let b = cx.bind_temp_if_needed(b_expr, &mut stmts);
    match access {
        BareSwapAccess::Props(keys) => {
            let tmp = cx.alloc_temp();
            for key in keys {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(tmp.clone()),
                    jsast::member(a.clone(), key.clone()),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(a.clone(), key.clone()),
                    jsast::member(b.clone(), key.clone()),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(b.clone(), key),
                    jsast::id(tmp.clone()),
                ));
            }
        }
        BareSwapAccess::Indices(len) => {
            let tmp = cx.alloc_temp();
            for idx in 0..len {
                let k = jsast::num(idx as f64);
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(tmp.clone()),
                    jsast::index(a.clone(), k.clone()),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(a.clone(), k.clone()),
                    jsast::index(b.clone(), k.clone()),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(b.clone(), k),
                    jsast::id(tmp.clone()),
                ));
            }
        }
        BareSwapAccess::Overwrite => {
            let (saved_bind, saved) = cx.temp(jsast::method_call(
                jsast::id("Object"),
                "assign",
                vec![jsast::object(Vec::new()), a.clone()],
            ));
            stmts.push(saved_bind);
            stmts.push(jsast::expr_stmt(shim_call(
                ShimHelper::Overwrite,
                vec![a, b.clone()],
            )));
            stmts.push(jsast::expr_stmt(shim_call(
                ShimHelper::Overwrite,
                vec![b, saved],
            )));
        }
    }
    Ok(Some(stmts))
}

/// Peels any leading `Expr::Seq` and unwraps a tail `__rt.box(inner)` call into `(prefix, inner)`.
fn unwrap_inline_rt_box(expr: Expr) -> Result<(Vec<Expr>, Expr), Expr> {
    let (prefix, tail) = match expr {
        Expr::Seq(mut items) if !items.is_empty() => {
            let tail = items.pop().expect("non-empty seq");
            (items, tail)
        }
        other => (Vec::new(), other),
    };
    match tail {
        Expr::Call(callee, mut args)
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
                && match_shim_member(&callee) == Some(ShimHelper::Box) =>
        {
            Ok((
                prefix,
                args.pop()
                    .and_then(jsast::ArgOrElem::into_value)
                    .expect("1 value arg"),
            ))
        }
        other => {
            if prefix.is_empty() {
                Err(other)
            } else {
                let mut items = prefix;
                items.push(other);
                Err(Expr::Seq(items))
            }
        }
    }
}

impl Intrinsic<'_, '_> {
    // -----------------------------------------------------------------------------------------
    // Types and layout
    // -----------------------------------------------------------------------------------------

    pub(super) fn layout(&mut self, name: &str) -> Res<Option<Outcome>> {
        let table = self.cx.table;
        Ok(Some(match name {
            "size_of" | "align_of" => {
                let ty = self.type_at(0)?;
                let bytes = if name == "size_of" {
                    value::size_of(table, ty)
                } else {
                    value::align_of(table, ty)
                };
                match bytes {
                    Some(bytes) => Outcome::Value(self.usize_literal(bytes)?),
                    // v1 read the answer off `tcx.layout_of`; a type the encoder recorded no
                    // layout for is the lowerer's gap, not the program's, so the item falls back.
                    None => {
                        return Err(decline(
                            OpClass::Intrinsic,
                            format!("`{name}` of a type the table records no layout for"),
                        ));
                    }
                }
            }
            "size_of_val" | "align_of_val" => self.size_of_val(name == "size_of_val")?,
            "vtable_size" | "vtable_align" => {
                let slot = if name == "vtable_size" {
                    VTABLE_SIZE_SLOT
                } else {
                    VTABLE_ALIGN_SLOT
                };
                Outcome::Value(jsast::index(self.arg(0)?, jsast::num(slot)))
            }
            "variant_count" => {
                let ty = self.type_at(0)?;
                let count = match value::kind(table, table.peeled(ty)) {
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) => variants.len(),
                    _ => 1,
                };
                Outcome::Value(self.usize_literal(count as u64)?)
            }
            "needs_drop" => {
                let ty = self.type_at(0)?;
                let needs = table.get(ty).is_some_and(|d| d.layout.needs_drop());
                Outcome::Value(jsast::boolean(needs))
            }
            // Returns a `&'static str`, which is a JavaScript string. The producer records the
            // printed path on the descriptor (`TypeDescriptor::name`).
            "type_name" => {
                let ty = self.type_at(0)?;
                let name = table.get(ty).and_then(|descriptor| descriptor.name);
                match name.and_then(|name| self.cx.interns.str(name)) {
                    Some(name) => Outcome::Value(self.cx.string_literal(name)),
                    None => {
                        return Err(decline(
                            OpClass::Intrinsic,
                            "`type_name` of a type the table records no printed path for",
                        ));
                    }
                }
            }
            // A `TypeId` is the stable 128 bit type hash, as a hexadecimal string — which is
            // exactly what a `TypeId` in this schema is.
            "type_id" => {
                let ty = self.type_at(0)?;
                Outcome::Value(jsast::string(format!("{:032x}", ty.0)))
            }
            "offset_of" | "field_offset" => self.unsupported(format!(
                "`{name}` is not supported by rustc_codegen_js: a struct is a JavaScript object, \
                 which has no byte offsets"
            )),
            // The discriminant **number**, never the tag: the result wraps the raw integer and a
            // caller may hash it as well as compare it.
            "discriminant_value" => {
                let ty = self.type_at(0)?;
                let peeled = table.peeled(ty);
                let is_enum = matches!(
                    value::kind(table, peeled),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                );
                if !is_enum {
                    Outcome::Value(jsast::num(0))
                } else {
                    // The value is read through the pointer the intrinsic takes.
                    let arg0 = self.arg(0)?;
                    let read = self.cx.deref_read(ty, arg0);
                    let repr = self
                        .result_ty
                        .map_or(IntRepr::Number, |result| table.int_repr(result));
                    match value::discriminant_number(table, self.cx.interns, ty, read, repr) {
                        Some(number) => Outcome::Value(number),
                        None => Outcome::Value(jsast::num(0)),
                    }
                }
            }
            _ => return Ok(None),
        }))
    }

    /// `size_of_val` / `align_of_val`, whose answer depends on a fat pointer's metadata.
    fn size_of_val(&mut self, size: bool) -> Res<Outcome> {
        let table = self.cx.table;
        let ty = self.type_at(0)?;
        let sized = table.get(ty).is_some_and(|d| d.layout.is_sized());
        if sized {
            let bytes = if size {
                value::size_of(table, ty)
            } else {
                value::align_of(table, ty)
            };
            let Some(bytes) = bytes else {
                return Err(decline(
                    OpClass::Intrinsic,
                    "`size_of_val` of a sized type the table records no layout for",
                ));
            };
            return Ok(Outcome::Value(self.usize_literal(bytes)?));
        }
        match value::kind(table, table.peeled(ty)) {
            Some(TypeKind::Slice(element)) => {
                let element = *element;
                let Some(align) = value::align_of(table, element) else {
                    return Ok(self.unsupported("a slice element with no layout".to_owned()));
                };
                if !size {
                    return Ok(Outcome::Value(self.usize_literal(align)?));
                }
                let Some(stride) = value::size_of(table, element) else {
                    return Ok(self.unsupported("a slice element with no layout".to_owned()));
                };
                let len = ptr::slot_len(self.arg(0)?);
                Ok(Outcome::Value(match stride {
                    1 => len,
                    stride => jsast::binary(BinOp::Mul, len, jsast::num(stride as f64)),
                }))
            }
            // A `&str` / `*const str` is a JavaScript string whose size is its UTF-8 byte length;
            // a mutable `&mut str` / `*mut str` is a `{ buf, off, len }` byte slice whose size is
            // `.len`.
            Some(TypeKind::Str) => Ok(Outcome::Value(if size {
                let is_fat = self.cx.is_fat_str_ptr(self.arg_ty(0)?);
                let arg = self.arg(0)?;
                if is_fat {
                    self.cx.slice_len(arg)
                } else {
                    self.cx.str_len(arg)
                }
            } else {
                self.usize_literal(1)?
            })),
            Some(TypeKind::Dynamic { .. }) => {
                let slot = if size {
                    VTABLE_SIZE_SLOT
                } else {
                    VTABLE_ALIGN_SLOT
                };
                Ok(Outcome::Value(jsast::index(
                    super::super::ptr::meta(self.arg(0)?),
                    jsast::num(slot),
                )))
            }
            _ => match table.unsized_tail(ty) {
                Some(_) => self.size_of_tail(ty, size),
                None => Ok(self.unsupported(
                    "the size of this type is not known to rustc_codegen_js".to_owned(),
                )),
            },
        }
    }

    /// `size_of_val` / `align_of_val` of a struct with an unsized tail (`[T]`, `str`, `dyn`, or
    /// arbitrarily nested unsized-tail structs such as `Outer<Inner<dyn Trait>>`).
    fn size_of_tail(&mut self, ty: TypeId, size: bool) -> Res<Outcome> {
        let table = self.cx.table;
        let mut layers: Vec<(u64, u64)> = Vec::new();
        let mut cur = table.peeled(ty);
        for _ in 0..16 {
            let Some(tail) = table.unsized_tail(cur) else {
                break;
            };
            let Some(align) = value::align_of(table, cur) else {
                return Err(decline(
                    OpClass::Intrinsic,
                    "`align_of_val` of a struct with an unsized tail the table records no layout for",
                ));
            };
            let prefix = if size {
                table
                    .get(cur)
                    .and_then(|descriptor| descriptor.layout.unsized_prefix())
                    .ok_or_else(|| {
                        decline(
                            OpClass::Intrinsic,
                            "`size_of_val` of a struct with an unsized tail, whose sized prefix the \
                             type table records no size for",
                        )
                    })?
            } else {
                0
            };
            layers.push((prefix, align));
            cur = table.peeled(tail.ty);
        }
        let Some(&(_, outer_align)) = layers.first() else {
            return Ok(self
                .unsupported("the size of this type is not known to rustc_codegen_js".to_owned()));
        };
        let round_up = |value: Expr, align_expr: Expr| -> Expr {
            jsast::binary(
                BinOp::Mul,
                jsast::method_call(
                    jsast::id("Math"),
                    "ceil",
                    vec![jsast::binary(BinOp::Div, value, align_expr.clone())],
                ),
                align_expr,
            )
        };
        match value::kind(table, cur) {
            Some(TypeKind::Slice(element)) => {
                if !size {
                    return Ok(Outcome::Value(self.usize_literal(outer_align)?));
                }
                let Some(stride) = value::size_of(table, *element) else {
                    return Err(decline(
                        OpClass::Intrinsic,
                        "`size_of_val` of a struct with a slice tail whose element has no size",
                    ));
                };
                let elem_align = value::align_of(table, *element).unwrap_or(1);
                let meta = super::super::ptr::meta(self.arg(0)?);
                let mut cur_size = match stride {
                    0 => jsast::num(0.0),
                    1 => meta,
                    stride => jsast::binary(BinOp::Mul, meta, jsast::num(stride as f64)),
                };
                let mut inner_guaranteed_align = elem_align;
                for &(prefix, layer_align) in layers.iter().rev() {
                    let raw_total = if prefix == 0 {
                        cur_size
                    } else if matches!(cur_size, Expr::Num(n) if n == 0.0) {
                        self.usize_literal(prefix)?
                    } else {
                        jsast::binary(BinOp::Add, self.usize_literal(prefix)?, cur_size)
                    };
                    cur_size = if layer_align > inner_guaranteed_align
                        || (layer_align > 1 && prefix % layer_align != 0)
                    {
                        round_up(raw_total, self.usize_literal(layer_align)?)
                    } else {
                        raw_total
                    };
                    inner_guaranteed_align = layer_align;
                }
                Ok(Outcome::Value(cur_size))
            }
            Some(TypeKind::Str) => {
                if !size {
                    return Ok(Outcome::Value(self.usize_literal(outer_align)?));
                }
                let mut cur_size = super::super::ptr::meta(self.arg(0)?);
                let mut inner_guaranteed_align = 1u64;
                for &(prefix, layer_align) in layers.iter().rev() {
                    let raw_total = if prefix == 0 {
                        cur_size
                    } else {
                        jsast::binary(BinOp::Add, self.usize_literal(prefix)?, cur_size)
                    };
                    cur_size = if layer_align > inner_guaranteed_align
                        || (layer_align > 1 && prefix % layer_align != 0)
                    {
                        round_up(raw_total, self.usize_literal(layer_align)?)
                    } else {
                        raw_total
                    };
                    inner_guaranteed_align = layer_align;
                }
                Ok(Outcome::Value(cur_size))
            }
            Some(TypeKind::Dynamic { .. }) => {
                let arg0 = self.arg(0)?;
                let meta = self.temp(super::super::ptr::meta(arg0));
                let tail_align = jsast::index(meta.clone(), jsast::num(VTABLE_ALIGN_SLOT));
                if !size {
                    let out = if outer_align <= 1 {
                        tail_align
                    } else {
                        jsast::method_call(
                            jsast::id("Math"),
                            "max",
                            vec![self.usize_literal(outer_align)?, tail_align],
                        )
                    };
                    return Ok(Outcome::Value(out));
                }
                let mut cur_size = jsast::index(meta, jsast::num(VTABLE_SIZE_SLOT));
                let mut cur_align = self.temp(tail_align);
                for &(prefix, layer_align) in layers.iter().rev() {
                    let next_align = if layer_align <= 1 {
                        cur_align.clone()
                    } else {
                        let align_lit = self.usize_literal(layer_align)?;
                        self.temp(jsast::method_call(
                            jsast::id("Math"),
                            "max",
                            vec![align_lit, cur_align.clone()],
                        ))
                    };
                    if prefix == 0 && layer_align <= 1 {
                        cur_align = next_align;
                        continue;
                    }
                    let raw_total = if prefix == 0 {
                        cur_size
                    } else {
                        let aligned_prefix = round_up(self.usize_literal(prefix)?, cur_align);
                        jsast::binary(BinOp::Add, aligned_prefix, cur_size)
                    };
                    cur_size = round_up(raw_total, next_align.clone());
                    cur_align = next_align;
                }
                Ok(Outcome::Value(cur_size))
            }
            _ => Ok(self.unsupported(
                "the size of a struct whose tail is not a slice, `str`, or `dyn` is not known to \
                 rustc_codegen_js"
                    .to_owned(),
            )),
        }
    }

    // -----------------------------------------------------------------------------------------
    // Memory reads, writes, swaps, transmute, and byte operations
    // -----------------------------------------------------------------------------------------

    pub(super) fn memory(&mut self, name: &str) -> Res<Option<Outcome>> {
        Ok(Some(match name {
            "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                Outcome::Value(self.read_via_copy()?)
            }
            "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store" => {
                let pointee = self.type_at(0)?;
                let pointer = self.arg(0)?;
                let value = self.arg(1)?;
                // `MaybeUninit<Indirect>` has `is_indirect == false` (`crosses_transparent_union`),
                // so a raw store into a heap slot (such as `rcgjs_box_new::<MaybeUninit<T>>`)
                // would otherwise bypass `__rt._put` and omit `_boxes` registration for an
                // initialized indirect payload. Route slot stores through the peeled indirect
                // type while avoiding `unwrap_rt_box` in-place overwrites on uninit values.
                let is_rt_box = matches!(
                    &pointer,
                    Expr::Call(callee, _) if match_shim_member(callee) == Some(ShimHelper::Box)
                );
                let store_ty = if !is_rt_box
                    && self.cx.table.crosses_transparent_union(pointee)
                    && self.cx.table.is_indirect(self.cx.table.peeled(pointee))
                {
                    self.cx.table.peeled(pointee)
                } else {
                    pointee
                };
                Outcome::Done(self.cx.deref_write(store_ty, pointer, value)?)
            }
            "typed_swap_nonoverlapping" => self.typed_swap()?,
            "transmute" | "transmute_unchecked" => {
                let (from_ty, ret_ty, arg) = (self.arg_ty(0)?, self.ret_ty()?, self.arg(0)?);
                if self.cx.table.peeled(from_ty) == self.cx.table.peeled(ret_ty)
                    && value::pointee_of(self.cx.table, from_ty).is_none()
                    && value::pointee_of(self.cx.table, ret_ty).is_none()
                {
                    Outcome::Value(arg)
                } else if let Some(converted) =
                    self.cx.try_transmute_byte_struct_ptr(from_ty, ret_ty, &arg)
                {
                    Outcome::Value(converted)
                } else {
                    Outcome::Value(self.cx.transmute(from_ty, ret_ty, arg)?)
                }
            }
            "write_bytes" | "volatile_set_memory" => match self.pointee_of(0)? {
                None => self.not_a_pointer(name),
                Some(pointee) => {
                    let (dst, byte, count) = (self.arg(0)?, self.arg(1)?, self.arg(2)?);
                    Outcome::Done(self.write_bytes(pointee, dst, byte, count))
                }
            },
            "compare_bytes" => self.compare_bytes()?,
            "raw_eq" => self.raw_eq()?,
            _ => return Ok(None),
        }))
    }

    /// `read_via_copy(p)`: a **copy** of the pointee that shares nothing with it.
    fn read_via_copy(&mut self) -> Res<Expr> {
        let pointee = self.type_at(0)?;
        let is_direct = self
            .args
            .first()
            .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v));
        let ptr = self.arg(0)?;
        let read = if is_direct {
            ptr
        } else {
            self.cx.deref_read(pointee, ptr)
        };
        Ok(if self.cx.table.needs_clone(pointee) {
            value::clone_expr_with(
                self.cx.table,
                self.cx.interns,
                pointee,
                read,
                self.cx.nested_clone,
            )
        } else {
            read
        })
    }

    /// `typed_swap_nonoverlapping(x, y)`: exchange the two pointees.
    fn typed_swap(&mut self) -> Res<Outcome> {
        let pointee = self.type_at(0)?;
        let x_direct = self
            .args
            .first()
            .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v));
        let y_direct = self
            .args
            .get(1)
            .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v));
        let (mut x, mut y) = (self.arg(0)?, self.arg(1)?);
        if x_direct && !matches!(x, Expr::Ident(_)) {
            x = self.temp(x);
        }
        if y_direct && !matches!(y, Expr::Ident(_)) {
            y = self.temp(y);
        }
        let read = if x_direct {
            x.clone()
        } else {
            self.cx.deref_read(pointee, x.clone())
        };
        let copy = if self.cx.table.needs_clone(pointee) {
            value::clone_expr_with(
                self.cx.table,
                self.cx.interns,
                pointee,
                read,
                self.cx.nested_clone,
            )
        } else {
            read
        };
        let saved = self.temp(copy);
        let y_val = if y_direct {
            y.clone()
        } else {
            self.cx.deref_read(pointee, y.clone())
        };
        let mut statements = if x_direct {
            self.cx.write_indirect(pointee, x, y_val)?
        } else {
            self.cx.deref_write(pointee, x, y_val)?
        };
        statements.extend(if y_direct {
            self.cx.write_indirect(pointee, y, saved)?
        } else {
            self.cx.deref_write(pointee, y, saved)?
        });
        Ok(Outcome::Done(statements))
    }

    /// `compare_bytes(a, b, count)`: lexicographic byte comparison with a Tier-A `Uint8Array`
    /// inline fast path when raw byte views and non-Rc raw allocations are absent.
    fn compare_bytes(&mut self) -> Res<Outcome> {
        let a = self.arg(0)?;
        let b = self.arg(1)?;
        let n = self.arg(2)?;
        if self.constant_u32(2) == Some(0) {
            return Ok(Outcome::Value(jsast::num(0)));
        }
        let heap = self.cx.heap();
        if !(self.cx.opts.is_optimized()
            && self.cx.opts.link.profile != Some(rcgjs_object::opts::Profile::ReleaseSize)
            && heap.is_unregistered_typed_heap()
            && !heap.non_rc_raw_alloc_reachable
            && !self.cx.byte_views.raw_byte_derefs())
        {
            return Ok(Outcome::Value(shim_call(
                ShimHelper::CompareBytes,
                vec![a, b, n],
            )));
        }
        let a = if matches!(a, Expr::Ident(_)) {
            a
        } else {
            self.temp(a)
        };
        let b = if matches!(b, Expr::Ident(_)) {
            b
        } else {
            self.temp(b)
        };
        let n = if matches!(n, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
            n
        } else {
            self.temp(n)
        };
        let res = self.temp_var(jsast::num(0));
        let fallback = vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(res.clone()),
            shim_call(
                ShimHelper::CompareBytes,
                vec![a.clone(), b.clone(), n.clone()],
            ),
        )];
        let (bind_ab, ab) = self.cx.temp(jsast::member(a.clone(), ptr::BUF));
        let (bind_bb, bb) = self.cx.temp(jsast::member(b.clone(), ptr::BUF));
        let (bind_ao, ao) = self.cx.temp(jsast::member(a.clone(), ptr::OFF));
        let (bind_bo, bo) = self.cx.temp(jsast::member(b.clone(), ptr::OFF));
        let (bind_i, idx_name) = self.cx.temp_var(jsast::num(0));
        let idx = jsast::id(idx_name.clone());
        let (bind_d, d) = self.cx.temp(jsast::binary(
            BinOp::Sub,
            jsast::index(
                ab.clone(),
                jsast::binary(BinOp::Add, ao.clone(), idx.clone()),
            ),
            jsast::index(
                bb.clone(),
                jsast::binary(BinOp::Add, bo.clone(), idx.clone()),
            ),
        ));
        let loop_body = vec![
            bind_d,
            jsast::if_(
                jsast::binary(BinOp::StrictNe, d.clone(), jsast::num(0)),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident(res.clone()), d),
                    Stmt::Break(None),
                ],
            ),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident(idx_name),
                jsast::num(1),
            )),
        ];
        let cmp_loop = jsast::if_(
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictNe, ab.clone(), bb.clone()),
                jsast::binary(BinOp::StrictNe, ao.clone(), bo.clone()),
            ),
            vec![
                bind_i,
                jsast::while_(jsast::binary(BinOp::Lt, idx, n.clone()), loop_body),
            ],
        );
        let is_u8 = |buf: Expr| {
            jsast::binary(
                BinOp::And,
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf.clone()]),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf, "constructor"),
                    jsast::id("Uint8Array"),
                ),
            )
        };
        let bounds_ok = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, ao.clone(), jsast::num(0)),
                jsast::binary(BinOp::Ge, bo.clone(), jsast::num(0)),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, ao, n.clone()),
                    jsast::member(ab.clone(), "length"),
                ),
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, bo, n.clone()),
                    jsast::member(bb.clone(), "length"),
                ),
            ),
        );
        let fast_u8 = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, is_u8(ab), is_u8(bb)),
            bounds_ok,
        );
        let inner = vec![
            bind_ab,
            bind_bb,
            bind_ao,
            bind_bo,
            jsast::if_else(fast_u8, vec![cmp_loop], fallback.clone()),
        ];
        let ptrs_ok = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, a.clone(), b.clone()),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(a, ptr::SCALE),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(b, ptr::SCALE),
                    jsast::undefined(),
                ),
            ),
        );
        let check = jsast::if_else(ptrs_ok, inner, fallback);
        self.prelude.push(jsast::if_(
            jsast::binary(BinOp::StrictNe, n, jsast::num(0)),
            vec![check],
        ));
        Ok(Outcome::Value(jsast::id(res)))
    }

    /// `write_bytes` (`ptr.rs::write_bytes`).
    fn write_bytes(&mut self, pointee: TypeId, dst: Expr, byte: Expr, count: Expr) -> Vec<Stmt> {
        let table = self.cx.table;
        if table.is_zst(pointee) {
            return Vec::new();
        }
        let peeled = table.peeled(pointee);
        let one_byte = value::size_of(table, peeled) == Some(1)
            && (table.int_info(peeled).is_some() || value::is_bool(table, peeled));
        let args = if one_byte {
            let value = if value::is_bool(table, peeled) {
                jsast::not(jsast::not(byte))
            } else {
                match table.int_info(peeled) {
                    Some((true, bits)) => value::mask(table.int_repr(peeled), true, bits, byte),
                    _ => byte,
                }
            };
            vec![dst, value, count]
        } else {
            let Some(zero) =
                value::zero_value_for_heap_plan(table, self.cx.interns, peeled, self.cx.heap())
            else {
                return vec![jsast::expr_stmt(self.cx.zombie(
                    "`write_bytes` is not supported by rustc_codegen_js for this pointee: a byte \
                     pattern names a value only for a one byte pointee, and zero for a scalar one"
                        .to_owned(),
                ))];
            };
            vec![dst, byte, count, zero]
        };
        vec![jsast::expr_stmt(shim_call(ShimHelper::WriteBytes, args))]
    }

    /// `raw_eq(a, b)`: whether the two pointees have the same bytes.
    fn raw_eq(&mut self) -> Res<Outcome> {
        let table = self.cx.table;
        let pointee = self.type_at(0)?;
        if table.is_zst(pointee) {
            return Ok(Outcome::Value(jsast::boolean(true)));
        }
        // A reference to an array is the array itself, and `every` names each element once.
        if let Some(TypeKind::Array { element, .. }) = value::kind(table, table.peeled(pointee)) {
            if value::compares_by_value(table, *element) {
                let arg1 = self.arg(1)?;
                let rhs = self.temp(arg1);
                let same = jsast::binary(
                    BinOp::StrictEq,
                    jsast::id(RAW_EQ_ELEMENT),
                    jsast::index(rhs, jsast::id(RAW_EQ_INDEX)),
                );
                return Ok(Outcome::Value(jsast::method_call(
                    self.arg(0)?,
                    "every",
                    vec![jsast::arrow(
                        vec![RAW_EQ_ELEMENT.to_owned(), RAW_EQ_INDEX.to_owned()],
                        same,
                    )],
                )));
            }
        }
        if value::compares_by_value(table, pointee) {
            let (a0, a1) = (self.arg(0)?, self.arg(1)?);
            let lhs = self.temp(a0);
            let rhs = self.temp(a1);
            return Ok(Outcome::Value(jsast::binary(
                BinOp::StrictEq,
                ptr::slot_element(lhs),
                ptr::slot_element(rhs),
            )));
        }
        if let Some(node) = pod_codec::classify_pod(
            table,
            self.cx.interns,
            pointee,
            pod_codec::ThinPtrPolicy::AllowRefsForPack,
        ) {
            let (lhs_val, rhs_val) = if value::is_slot(table, self.arg_ty(0)?) {
                let (a0, a1) = (self.arg(0)?, self.arg(1)?);
                let lhs = self.temp(a0);
                let rhs = self.temp(a1);
                (ptr::slot_element(lhs), ptr::slot_element(rhs))
            } else {
                let (a0, a1) = (self.arg(0)?, self.arg(1)?);
                let lhs = self.temp(a0);
                let rhs = self.temp(a1);
                (lhs, rhs)
            };
            return Ok(Outcome::Value(pod_codec::emit_pod_raw_eq(
                self.cx, &node, lhs_val, rhs_val,
            )));
        }
        Ok(self.unsupported(
            "`raw_eq` is not supported by rustc_codegen_js for this pointee: the bytes of a \
             value are not observable in a model where a value is a JavaScript object"
                .to_owned(),
        ))
    }
}
