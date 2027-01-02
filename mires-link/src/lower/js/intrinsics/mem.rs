//! Type layout, memory read/write, swap, transmute, fill, compare, and `raw_eq` intrinsics.

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{Carrier, CellId, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DefinitionId, GlobalReference, StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, IntRepr, IntWidth, PointerForm, RepresentationCandidate, TypeId,
    TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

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
    /// Named non-`"__proto__"` property keys on a plain JS object (`a.k`, `b.k`).
    Props(Vec<jsast::PropName>),
    /// Positional indices on a non-empty JS tuple array (`a[0]`, `b[0]`, ...).
    Indices(usize),
    /// Flat byte buffer (`PodFlat` struct/tuple lowered to `Uint8Array`/`Int8Array`).
    FlatBytes(u64),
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
    if let Some(layout) = cx.pod_flat_layout(peeled) {
        return Some(BareSwapAccess::FlatBytes(layout.len));
    }
    if let Some(entry) = cx.flat_fields_plan().and_then(|p| p.get(table, pointee)) {
        if flat_fields_entry_needs_box_tracking(table, cx.heap(), entry) {
            return None;
        }
        let raw_keys: Vec<String> = match entry {
            crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => arr.keys.clone(),
            crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                st.all_leaf_keys().into_iter().map(|(k, _)| k).collect()
            }
        };
        if raw_keys.is_empty() || raw_keys.len() > crate::plan::flat_fields::MAX_FLAT_STRUCT_KEYS {
            return None;
        }
        let mut keys = Vec::with_capacity(raw_keys.len());
        for k in raw_keys {
            let prop = jsast::PropName::try_new(k)?;
            if keys.contains(&prop) {
                return None;
            }
            keys.push(prop);
        }
        return Some(BareSwapAccess::Props(keys));
    }
    let desc = table.get(peeled)?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if cx.heap().native_string_enabled()
                && desc.candidate() == RepresentationCandidate::String
            {
                return Some(BareSwapAccess::Props(vec![
                    jsast::PropName::from_static("s"),
                    jsast::PropName::from_static("cap"),
                ]));
            }
            if cx.heap().is_native_vec_ty(table, peeled)
                && crate::analysis::heap::is_direct_global_vec_ty(table, peeled)
            {
                return Some(BareSwapAccess::Props(vec![
                    jsast::PropName::from_static("buf"),
                    jsast::PropName::from_static("len"),
                ]));
            }
            let candidate_safe = !matches!(
                desc.boundary_kind(),
                mires_object::jir::types::BoundaryKind::StdHashMap
                    | mires_object::jir::types::BoundaryKind::StdHashSet
                    | mires_object::jir::types::BoundaryKind::HostHashMap
                    if cx.nested_clone.map || !cx.all_baseline_carriers()
            ) && match desc.candidate() {
                RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum => true,
                RepresentationCandidate::Vec
                | RepresentationCandidate::String
                | RepresentationCandidate::Box => cx.all_baseline_carriers(),
                RepresentationCandidate::BTreeMap => {
                    !cx.nested_clone.map && cx.all_baseline_carriers()
                }
                RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::RefCell
                | RepresentationCandidate::RefCellRef
                | RepresentationCandidate::RefCellRefMut
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::MutexGuard
                | RepresentationCandidate::RwLock
                | RepresentationCandidate::RwLockReadGuard
                | RepresentationCandidate::RwLockWriteGuard => {
                    !cx.nested_clone.rc_cell && cx.all_baseline_carriers()
                }
            };
            if !candidate_safe || fields.is_empty() || fields.len() > 12 {
                return None;
            }
            if fields
                .iter()
                .any(|f| bare_swap_field_needs_box_tracking(table, cx.heap(), f.ty))
            {
                return None;
            }
            let mut keys: Vec<jsast::PropName> = Vec::with_capacity(fields.len());
            for (fi, field) in fields.iter().enumerate() {
                let k = value::key_name(cx.interns, field.key)?;
                if cx.is_split_i64_field(peeled, fi as u32) {
                    let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&k);
                    let k_lo = jsast::PropName::try_new(k_lo)?;
                    let k_hi = jsast::PropName::try_new(k_hi)?;
                    if keys.contains(&k_lo) || keys.contains(&k_hi) {
                        return None;
                    }
                    keys.push(k_lo);
                    keys.push(k_hi);
                } else {
                    let prop = jsast::PropName::try_new(k)?;
                    if keys.contains(&prop) {
                        return None;
                    }
                    keys.push(prop);
                }
            }
            if keys.len() > 12 {
                return None;
            }
            Some(BareSwapAccess::Props(keys))
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if desc.tag_key().is_none()
            && matches!(
                table.enum_repr(peeled),
                Some(
                    EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag {
                        fieldless: false,
                    }) | EnumRepr::Specialized(
                        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false }
                    )
                )
            ) =>
        {
            if variants.iter().any(|v| {
                v.fields
                    .iter()
                    .any(|f| bare_swap_field_needs_box_tracking(table, cx.heap(), f.ty))
            }) {
                return None;
            }
            if let Some(shape) = value::int_tag_shape(table, cx.interns, peeled) {
                match shape {
                    value::IntTagShape::Uniform(payload_keys) => {
                        let mut keys = Vec::with_capacity(1 + payload_keys.len());
                        keys.push(jsast::PropName::from_static(value::TAG));
                        for pk in payload_keys {
                            keys.push(jsast::PropName::try_new(pk)?);
                        }
                        return Some(BareSwapAccess::Props(keys));
                    }
                    value::IntTagShape::CompactPerVariant { .. } => {
                        // Decline `BareSwapAccess::Overwrite` (`Object.assign` + `__rt.overwrite`)
                        // so `typed_swap` falls through to `clone_value` + `write_indirect`
                        // (`try_inline_overwrite_compact_enum`), keeping per-variant shapes compact
                        // and preserving any intrusive `$rc` field on the swapped enum objects.
                        return None;
                    }
                }
            }
            let mut keys: Vec<jsast::PropName> = vec![jsast::PropName::from_static(value::TAG)];
            let mut valid_keys = true;
            for variant in variants {
                for field in &variant.fields {
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    let Some(prop) =
                        value::key_name(cx.interns, field.key).and_then(jsast::PropName::try_new)
                    else {
                        valid_keys = false;
                        break;
                    };
                    if prop == value::TAG {
                        valid_keys = false;
                        break;
                    }
                    if !keys.contains(&prop) {
                        keys.push(prop);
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
                Some(EnumRepr::Specialized(
                    mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false }
                ))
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
            if elems
                .iter()
                .any(|&et| bare_swap_field_needs_box_tracking(table, cx.heap(), et))
            {
                return None;
            }
            Some(BareSwapAccess::Indices(elems.len()))
        }
        _ => None,
    }
}

fn bare_swap_field_needs_box_tracking(
    table: &mires_object::jir::TypeTable,
    heap: &crate::analysis::heap::HeapPlan,
    ty: TypeId,
) -> bool {
    heap.ty_needs_field_box_tracking(table, ty)
}

fn flat_fields_entry_needs_box_tracking(
    table: &mires_object::jir::TypeTable,
    heap: &crate::analysis::heap::HeapPlan,
    entry: &crate::plan::flat_fields::FlatFieldsEntry,
) -> bool {
    match entry {
        crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => {
            heap.ty_needs_field_box_tracking(table, arr.elem_ty)
        }
        crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
            st.fields.iter().any(|f| match f {
                crate::plan::flat_fields::FlatStructField::Zst
                | crate::plan::flat_fields::FlatStructField::UnboxedString { .. } => false,
                crate::plan::flat_fields::FlatStructField::Direct { ty, .. } => {
                    heap.ty_needs_field_box_tracking(table, *ty)
                }
                crate::plan::flat_fields::FlatStructField::FlatArray { elem_ty, .. } => {
                    heap.ty_needs_field_box_tracking(table, *elem_ty)
                }
                crate::plan::flat_fields::FlatStructField::FlatStruct { leaves, .. } => leaves
                    .iter()
                    .any(|leaf| heap.ty_needs_field_box_tracking(table, leaf.ty)),
            })
        }
    }
}

fn byte_array_zero_template_inner(
    table: &mires_object::jir::TypeTable,
    ty: TypeId,
    depth: u8,
) -> Option<Expr> {
    if depth > 8 {
        return None;
    }
    let peeled = table.peeled(ty);
    let TypeKind::Array { element, length } = value::kind(table, peeled)? else {
        return None;
    };
    if *length == 0 || *length > 65_536 {
        return None;
    }
    let elem = table.peeled(*element);
    if value::is_bool(table, elem) {
        return Some(if *length <= 32 {
            jsast::array((0..*length).map(|_| jsast::boolean(false)).collect())
        } else {
            jsast::method_call(
                jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)]),
                "fill",
                vec![jsast::boolean(false)],
            )
        });
    }
    if table.int_info(elem) == Some((false, 8)) {
        return Some(jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::num(*length as f64)],
        ));
    }
    if table.int_info(elem) == Some((true, 8)) {
        return Some(jsast::new(
            jsast::id("Int8Array"),
            vec![jsast::num(*length as f64)],
        ));
    }
    if *length <= 64 {
        let sub = byte_array_zero_template_inner(table, elem, depth + 1)?;
        return Some(jsast::array((0..*length).map(|_| sub.clone()).collect()));
    }
    None
}

fn is_thin_ref_to_peeled_for(
    table: &mires_object::jir::TypeTable,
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
        if cx.soa_layout(ty).is_some() || cx.pod_flat_layout(ty).is_some() {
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
                    if cx.plans.byte_views.raw_byte_derefs() || !table.is_indirect(table.peeled(pt))
                    {
                        return None;
                    }
                } else if table.pointer_form(ty) != Some(PointerForm::Thin) {
                    return None;
                }
                ty = pt;
            }
            Proj::Downcast { .. } => {}
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                if cx
                    .flat_fields_plan()
                    .and_then(|p| p.struct_layout(table, ty))
                    .and_then(|l| l.field(*field))
                    .is_some_and(|f| {
                        matches!(
                            f,
                            crate::plan::flat_fields::FlatStructField::FlatArray { .. }
                                | crate::plan::flat_fields::FlatStructField::FlatStruct { .. }
                                | crate::plan::flat_fields::FlatStructField::UnboxedString { .. }
                        )
                    })
                {
                    return None;
                }
                if table.is_indirect(ty)
                    && cx
                        .classify_pod_elem_dag(ty, to_pt, true)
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
                    jsast::member(a.clone(), key.as_str()),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member_prop(a.clone(), key.clone()),
                    jsast::member(b.clone(), key.as_str()),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member_prop(b.clone(), key),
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
        BareSwapAccess::FlatBytes(len) => {
            if len == 0 {
                // No bytes to swap.
            } else if len <= 8 {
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
            } else {
                let is_views = jsast::binary(
                    BinOp::And,
                    jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![a.clone()]),
                    jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![b.clone()]),
                );
                let (saved_bind, saved) = cx.temp(jsast::method_call(a.clone(), "slice", vec![]));
                let fast = vec![
                    saved_bind,
                    jsast::expr_stmt(jsast::method_call(a.clone(), "set", vec![b.clone()])),
                    jsast::expr_stmt(jsast::method_call(b.clone(), "set", vec![saved])),
                ];
                let (idx_bind, idx_name) = cx.temp_var(jsast::num(0));
                let idx = jsast::id(idx_name.clone());
                let tmp = cx.alloc_temp();
                let slow_body = vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(tmp.clone()),
                        jsast::index(a.clone(), idx.clone()),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(a, idx.clone()),
                        jsast::index(b.clone(), idx.clone()),
                    ),
                    jsast::assign_stmt(jsast::AssignTarget::index(b, idx.clone()), jsast::id(tmp)),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(idx_name),
                        jsast::num(1),
                    )),
                ];
                let slow = vec![
                    idx_bind,
                    jsast::while_(
                        jsast::binary(BinOp::Lt, idx, jsast::num(len as f64)),
                        slow_body,
                    ),
                ];
                stmts.push(jsast::if_else(is_views, fast, slow));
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

/// Lowers a proven zero-equality-only `compare_bytes` on same-type bijective scalar
/// (`i8`/`u8`/`i16`/`u16`/`i32`/`u32`/`bool`/`char`) pointers/slices directly to an inline element
/// equality loop without `__rt.scale` or `__rt.compare_bytes`.
pub(super) fn lower_scalar_compare_eq(
    cx: &mut JsCx<'_>,
    plan: super::super::ptr::ScalarCompareEqPlan,
) -> Res<super::super::call::Lowered> {
    use super::super::call::Lowered;
    use super::super::ptr::ScalarCompareLen;

    if plan.len == ScalarCompareLen::Const(0) {
        return Ok(Lowered::Value(Vec::new(), jsast::num(0)));
    }

    let mut prelude = Vec::new();
    let len_expr = match plan.len {
        ScalarCompareLen::Const(k) => jsast::num(f64::from(k)),
        ScalarCompareLen::Value(lv) => cx.expr_of(lv)?,
        ScalarCompareLen::SliceLen(sv) => {
            let s = cx.expr_of(sv)?;
            match &s {
                Expr::Object(entries) if entries.iter().all(|(_, v)| jsast::is_droppable(v)) => {
                    entries
                        .iter()
                        .find(|(k, _)| k == ptr::LEN)
                        .map_or_else(|| ptr::slot_len(s.clone()), |(_, v)| v.clone())
                }
                _ => ptr::slot_len(s),
            }
        }
        ScalarCompareLen::ShiftedValue { bytes_v, shift } => {
            let raw_bytes = cx.expr_of(bytes_v)?;
            if dynamic_witness::enabled() && shift > 0 {
                let b_expr = cx.bind_temp_if_needed(raw_bytes, &mut prelude);
                let align_mask = (1u32 << shift) - 1;
                prelude.push(dynamic_witness::js_shadow_abort_stmt(
                    WitnessPass::ScalarCmp,
                    "scalar compare_bytes byte count not aligned to element size",
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::binary(
                            BinOp::BitAnd,
                            b_expr.clone(),
                            jsast::num(f64::from(align_mask)),
                        ),
                        jsast::num(0.0),
                    ),
                ));
                jsast::binary(BinOp::UShr, b_expr, jsast::num(f64::from(shift)))
            } else {
                jsast::binary(BinOp::UShr, raw_bytes, jsast::num(f64::from(shift)))
            }
        }
    };
    let len = if matches!(len_expr, Expr::Ident(_) | Expr::Num(_)) {
        len_expr
    } else {
        let (bind, id) = cx.temp(len_expr);
        prelude.push(bind);
        id
    };

    let src_a_expr = cx.expr_of(plan.src_a)?;
    let src_b_expr = cx.expr_of(plan.src_b)?;

    let (bind_res, res_name) = cx.temp_var(jsast::num(0));
    prelude.push(bind_res);

    let mut inner_stmts = Vec::new();
    let mut extract_buf_off = |expr: Expr,
                               outer_prelude: &mut Vec<Stmt>,
                               inner: &mut Vec<Stmt>|
     -> super::super::ptr::SlotParts {
        if let Expr::Object(ref entries) = expr {
            if entries.iter().all(|(_, v)| jsast::is_droppable(v)) {
                let buf_opt = entries
                    .iter()
                    .find(|(k, _)| k == ptr::BUF)
                    .map(|(_, v)| v.clone());
                let off_opt = entries
                    .iter()
                    .find(|(k, _)| k == ptr::OFF)
                    .map(|(_, v)| v.clone());
                if let (Some(buf_e), Some(off_e)) = (buf_opt, off_opt) {
                    let buf = if matches!(buf_e, Expr::Ident(_)) {
                        buf_e
                    } else {
                        let (b, id) = cx.temp(buf_e);
                        inner.push(b);
                        id
                    };
                    let off = if matches!(off_e, Expr::Ident(_) | Expr::Num(_)) {
                        off_e
                    } else {
                        let (b, id) = cx.temp(off_e);
                        inner.push(b);
                        id
                    };
                    return super::super::ptr::SlotParts::new(buf, off);
                }
            }
        }
        let p = cx.bind_temp_if_needed(expr, outer_prelude);
        let (bind_b, buf) = cx.temp(ptr::slot_buf(p.clone()));
        let (bind_o, off) = cx.temp(ptr::slot_off(p));
        inner.push(bind_b);
        inner.push(bind_o);
        super::super::ptr::SlotParts::new(buf, off)
    };

    let super::super::ptr::SlotParts { buf: ab, off: ao } =
        extract_buf_off(src_a_expr, &mut prelude, &mut inner_stmts);
    let super::super::ptr::SlotParts { buf: bb, off: bo } =
        extract_buf_off(src_b_expr, &mut prelude, &mut inner_stmts);
    if dynamic_witness::enabled() {
        let a_ok = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Ne, ab.clone(), Expr::Null),
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, ao.clone(), jsast::num(0.0)),
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, ao.clone(), len.clone()),
                    jsast::member(ab.clone(), "length"),
                ),
            ),
        );
        let b_ok = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Ne, bb.clone(), Expr::Null),
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, bo.clone(), jsast::num(0.0)),
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, bo.clone(), len.clone()),
                    jsast::member(bb.clone(), "length"),
                ),
            ),
        );
        inner_stmts.push(dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::ScalarCmp,
            "scalar compare_bytes buffer bounds violated",
            jsast::binary(BinOp::And, a_ok, b_ok),
        ));
    }

    let elem1_check = jsast::if_(
        jsast::binary(
            BinOp::StrictNe,
            jsast::index(ab.clone(), ao.clone()),
            jsast::index(bb.clone(), bo.clone()),
        ),
        vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(res_name.clone()),
            jsast::num(1),
        )],
    );

    let build_loop = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
        let (bind_i, idx_name) = cx.temp_var(jsast::num(0));
        let idx = jsast::id(idx_name.clone());
        let a_idx = if matches!(ao, Expr::Num(n) if n == 0.0) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, ao.clone(), idx.clone())
        };
        let b_idx = if matches!(bo, Expr::Num(n) if n == 0.0) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, bo.clone(), idx.clone())
        };
        let loop_body = vec![
            jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::index(ab.clone(), a_idx),
                    jsast::index(bb.clone(), b_idx),
                ),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident(res_name.clone()), jsast::num(1)),
                    Stmt::Break(None),
                ],
            ),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident(idx_name),
                jsast::num(1),
            )),
        ];
        vec![
            bind_i,
            jsast::while_(jsast::binary(BinOp::Lt, idx, len.clone()), loop_body),
        ]
    };

    let cmp_body = match plan.len {
        ScalarCompareLen::Const(1) => vec![elem1_check],
        ScalarCompareLen::Const(_) => build_loop(cx),
        _ => {
            let loop_stmts = build_loop(cx);
            vec![jsast::if_else(
                jsast::binary(BinOp::StrictEq, len.clone(), jsast::num(1)),
                vec![elem1_check],
                loop_stmts,
            )]
        }
    };

    inner_stmts.push(jsast::if_(
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictNe, ab, bb),
            jsast::binary(BinOp::StrictNe, ao, bo),
        ),
        cmp_body,
    ));

    if matches!(plan.len, ScalarCompareLen::Const(_)) {
        prelude.extend(inner_stmts);
    } else {
        prelude.push(jsast::if_(
            jsast::binary(BinOp::StrictNe, len, jsast::num(0)),
            inner_stmts,
        ));
    }

    Ok(Lowered::Value(prelude, jsast::id(res_name)))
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
                    // Decline if the type table carries no layout for this type.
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
            "type_id_eq" => match self.type_id_eq()? {
                Some(outcome) => outcome,
                None => return Ok(None),
            },
            "offset_of" | "field_offset" => self.unsupported(format!(
                "`{name}` is not supported by mires: a struct is a JavaScript object, \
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
                    // The value is read through the pointer the intrinsic takes. Capture into a
                    // temp so multi-check discriminant chains (such as `TypeofUnion` or tagged
                    // enums) evaluate `read` exactly once.
                    let arg0 = self.arg(0)?;
                    let read = self.cx.deref_read(ty, arg0);
                    let repr = self
                        .result_ty
                        .map_or(IntRepr::Number, |result| table.int_repr(result));
                    let (setup, mut ops) = mires_jsast::evaluation::OperandEvaluation::Materialize
                        .capture(vec![read], |v| self.cx.temp(v));
                    let captured = ops.pop().expect("one discriminant operand");
                    match value::discriminant_number_for(
                        table,
                        self.cx.interns,
                        ty,
                        captured,
                        self.result_ty,
                        repr,
                    ) {
                        Some(number) => Outcome::Value(
                            super::Lowered::Value(setup, number)
                                .into_expr()
                                .expect("operand captures are assignments"),
                        ),
                        None => Outcome::Value(jsast::num(0)),
                    }
                }
            }
            _ => return Ok(None),
        }))
    }

    /// Direct lowering for `core::intrinsics::type_id_eq(a: TypeId, b: TypeId) -> bool`.
    ///
    /// Avoids the fallback MIR body (`transmute::<TypeId, u128>(a) == transmute::<TypeId, u128>(b)`),
    /// comparing the 4 hash words directly with a cold `typeof !== "number"` fallback to `__rt.addr`
    /// so pointer-backed transmuted `TypeId`s stay sound without paying BigInt or address-minting
    /// costs on ordinary `TypeId::of` values.
    fn type_id_eq(&mut self) -> Res<Option<Outcome>> {
        if self.args.len() != 2 {
            return Ok(None);
        }
        let table = self.cx.table;
        let (a_inner, a_keys) = unwrap_sole_fields(self.cx, self.arg_ty(0)?);
        let (b_inner, b_keys) = unwrap_sole_fields(self.cx, self.arg_ty(1)?);
        let inner = table.peeled(a_inner);
        if inner != table.peeled(b_inner) {
            return Ok(None);
        }
        match value::kind(table, inner) {
            Some(TypeKind::Integer { .. }) => {
                let target_a = const_type_id_target_ty(self.cx, self.args[0]);
                let target_b = const_type_id_target_ty(self.cx, self.args[1]);
                if let Some(outcome) = self.try_lower_dyn_any_type_id_eq(target_a, target_b)? {
                    return Ok(Some(outcome));
                }
                let a = apply_field_keys(self.cx.interns, self.arg(0)?, &a_keys);
                let b = apply_field_keys(self.cx.interns, self.arg(1)?, &b_keys);
                Ok(Some(Outcome::Value(jsast::binary(BinOp::StrictEq, a, b))))
            }
            Some(TypeKind::Array { element, length }) if (1..=4).contains(length) => {
                let len = *length as usize;
                let elem = table.peeled(*element);
                let lane_pointee = match value::kind(table, elem) {
                    Some(TypeKind::RawPointer { pointee, .. })
                        if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
                    {
                        Some(*pointee)
                    }
                    _ if table.int_info(elem).is_some() => None,
                    _ => return Ok(None),
                };
                let allow_unsigned_const = match lane_pointee {
                    Some(_) => true,
                    None => table
                        .int_info(elem)
                        .is_some_and(|(signed, bits)| !signed && bits <= 32),
                };
                let allow_scalar_int = lane_pointee.is_none() && allow_unsigned_const;
                let const_a = allow_unsigned_const
                    .then(|| const_type_id_info(self.cx, self.args[0], len, allow_scalar_int))
                    .flatten();
                let const_b = allow_unsigned_const
                    .then(|| const_type_id_info(self.cx, self.args[1], len, allow_scalar_int))
                    .flatten();
                if let (Some(ca), Some(cb)) = (&const_a, &const_b) {
                    return Ok(Some(Outcome::Value(jsast::boolean(ca.words == cb.words))));
                }
                if let Some(outcome) = self.try_lower_dyn_any_type_id_eq(
                    const_a.as_ref().and_then(|c| c.target_ty),
                    const_b.as_ref().and_then(|c| c.target_ty),
                )? {
                    return Ok(Some(outcome));
                }

                let const_a = const_a.map(|c| c.words);
                let const_b = const_b.map(|c| c.words);

                let arr_a = if const_a.is_none() {
                    let arg0 = self.arg(0)?;
                    let arr = apply_field_keys(self.cx.interns, arg0, &a_keys);
                    Some(if matches!(arr, Expr::Ident(_)) {
                        arr
                    } else {
                        self.temp(arr)
                    })
                } else {
                    None
                };
                let arr_b = if const_b.is_none() {
                    let arg1 = self.arg(1)?;
                    let arr = apply_field_keys(self.cx.interns, arg1, &b_keys);
                    Some(if matches!(arr, Expr::Ident(_)) {
                        arr
                    } else {
                        self.temp(arr)
                    })
                } else {
                    None
                };

                let a_numeric_only = const_a.is_some()
                    || lane_pointee.is_some_and(|pt| {
                        type_id_operand_is_pure_numeric(self.cx, self.args[0], pt)
                    });
                let b_numeric_only = const_b.is_some()
                    || lane_pointee.is_some_and(|pt| {
                        type_id_operand_is_pure_numeric(self.cx, self.args[1], pt)
                    });
                let numeric_only_eq = lane_pointee.is_none() || (a_numeric_only && b_numeric_only);

                let not_number = |e: Expr| {
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::unary(UnOp::TypeOf, e),
                        jsast::string("number"),
                    )
                };
                let mut combined: Option<Expr> = None;
                for i in 0..len {
                    let lane_cmp = match (&arr_a, &const_a, &arr_b, &const_b) {
                        (Some(aa), None, None, Some(wb)) => {
                            let x = jsast::index(aa.clone(), jsast::num(i as f64));
                            let c = jsast::num(f64::from(wb[i]));
                            let direct = jsast::binary(BinOp::StrictEq, x.clone(), c.clone());
                            if let Some(pointee) = lane_pointee.filter(|_| !numeric_only_eq) {
                                let addr_eq = jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::u32_wrap(self.cx.ptr_addr(pointee, x.clone())),
                                    c,
                                );
                                jsast::binary(
                                    BinOp::Or,
                                    direct,
                                    jsast::binary(BinOp::And, not_number(x), addr_eq),
                                )
                            } else {
                                direct
                            }
                        }
                        (None, Some(wa), Some(bb), None) => {
                            let y = jsast::index(bb.clone(), jsast::num(i as f64));
                            let c = jsast::num(f64::from(wa[i]));
                            let direct = jsast::binary(BinOp::StrictEq, y.clone(), c.clone());
                            if let Some(pointee) = lane_pointee.filter(|_| !numeric_only_eq) {
                                let addr_eq = jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::u32_wrap(self.cx.ptr_addr(pointee, y.clone())),
                                    c,
                                );
                                jsast::binary(
                                    BinOp::Or,
                                    direct,
                                    jsast::binary(BinOp::And, not_number(y), addr_eq),
                                )
                            } else {
                                direct
                            }
                        }
                        (Some(aa), None, Some(bb), None) => {
                            let x = jsast::index(aa.clone(), jsast::num(i as f64));
                            let y = jsast::index(bb.clone(), jsast::num(i as f64));
                            let direct = jsast::binary(BinOp::StrictEq, x.clone(), y.clone());
                            if let Some(pointee) = lane_pointee.filter(|_| !numeric_only_eq) {
                                let addr_eq = jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::u32_wrap(self.cx.ptr_addr(pointee, x.clone())),
                                    jsast::u32_wrap(self.cx.ptr_addr(pointee, y.clone())),
                                );
                                let either_non_num =
                                    jsast::binary(BinOp::Or, not_number(x), not_number(y));
                                jsast::binary(
                                    BinOp::Or,
                                    direct,
                                    jsast::binary(BinOp::And, either_non_num, addr_eq),
                                )
                            } else {
                                direct
                            }
                        }
                        _ => unreachable!("handled above"),
                    };
                    combined = Some(match combined {
                        Some(prev) => jsast::binary(BinOp::And, prev, lane_cmp),
                        None => lane_cmp,
                    });
                }
                Ok(combined.map(Outcome::Value))
            }
            _ => Ok(None),
        }
    }

    /// Lowers `type_id_eq(<dyn core::any::Any>::type_id(fat), TypeId::of::<T>())` directly to
    /// vtable pointer identity `fat.$m === vt_T` when `T`'s exact `(T, Some(Any))` vtable is
    /// uniquely resolved and unsplit by `fat_region`.
    ///
    /// Fails closed (returns `Ok(None)`) whenever unoptimized, when `core::any::Any` cannot be
    /// authenticated against rustc-tagged `core` items, when `(T, Some(Any))` is absent from
    /// `plans.vtables` (never folds absence to `false` under partial ThinLTO/test indexes), when
    /// `fat_region` may have cloned the vtable into `$fstr`, or when `fat` cannot be resolved to a
    /// non-inline baseline `&dyn Any` fat-pointer local.
    fn try_lower_dyn_any_type_id_eq(
        &mut self,
        const_target_a: Option<TypeId>,
        const_target_b: Option<TypeId>,
    ) -> Res<Option<Outcome>> {
        if !self.cx.opts.is_optimized() {
            return Ok(None);
        }
        let (dyn_val, target_ty) = match (const_target_a, const_target_b) {
            (Some(target_ty), None) => (self.args[1], target_ty),
            (None, Some(target_ty)) => (self.args[0], target_ty),
            _ => return Ok(None),
        };
        let Some((fat_arg, principal)) = match_authenticated_dyn_any_type_id_call(self.cx, dyn_val)
        else {
            return Ok(None);
        };
        // Exact concrete `TypeId` lookup only (never `table.peeled(target_ty)` so
        // `#[repr(transparent)]` wrappers cannot alias their inner type's vtable).
        let Some(vt_name) = self.cx.plans.vtables.get(&(
            target_ty,
            Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                principal,
            )),
        )) else {
            return Ok(None);
        };
        if vt_name.ends_with("$fstr")
            || ((self.cx.plans.heap.fat_str() || self.cx.is_fat_str())
                && ty_may_carry_str(self.cx.table, target_ty))
        {
            return Ok(None);
        }
        let Some(meta_expr) = resolve_dyn_any_meta_expr(self.cx, fat_arg, principal)? else {
            return Ok(None);
        };
        Ok(Some(Outcome::Value(jsast::binary(
            BinOp::StrictEq,
            meta_expr,
            jsast::id(vt_name.clone()),
        ))))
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
                None => {
                    Ok(self.unsupported("the size of this type is not known to mires".to_owned()))
                }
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
            return Ok(self.unsupported("the size of this type is not known to mires".to_owned()));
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
                 mires"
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
                let ptr_val = self.args.first().copied();
                if let Some(stmts) = self.try_tier2_union_raw_write(ptr_val)? {
                    return Ok(Some(Outcome::Done(stmts)));
                }
                let pointer = self.arg(0)?;
                let value = self.arg(1)?;
                // `MaybeUninit<Indirect>` has `is_indirect == false` (`crosses_transparent_union`),
                // so a raw store into a heap slot (such as `mires_box_new::<MaybeUninit<T>>`)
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
                if self
                    .cx
                    .ptr_summary_of_val_or_expr(ptr_val, &pointer)
                    .world
                    .is_world2_linear()
                    && crate::analysis::ptr_world::w2_byte_array_shape(self.cx.table, pointee)
                        .is_some()
                {
                    return Ok(Some(Outcome::Done(
                        self.cx
                            .emit_world2_byte_array_write(pointer, pointee, value),
                    )));
                }
                Outcome::Done(self.cx.deref_write_val(store_ty, pointer, ptr_val, value)?)
            }
            "typed_swap_nonoverlapping" => self.typed_swap()?,
            "transmute" | "transmute_unchecked" => {
                let (from_ty, ret_ty, arg) = (self.arg_ty(0)?, self.ret_ty()?, self.arg(0)?);
                if let Some(converted) = self
                    .cx
                    .try_transmute_flat_i64_array(from_ty, ret_ty, &arg)?
                {
                    Outcome::Value(converted)
                } else if self.cx.table.peeled(from_ty) == self.cx.table.peeled(ret_ty)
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
                    let dst_val = self.args.first().copied();
                    let (dst, byte, count) = (self.arg(0)?, self.arg(1)?, self.arg(2)?);
                    Outcome::Done(self.write_bytes(pointee, dst, dst_val, byte, count))
                }
            },
            "compare_bytes" => self.compare_bytes()?,
            "raw_eq" => self.raw_eq()?,
            _ => return Ok(None),
        }))
    }

    /// When `write_via_move`/`volatile_store` receives an inlined `RawView` (or `BorrowView`)
    /// landing on a Tier-2 object-backed multi-field union field (`walk.meta.union_field()`),
    /// clears all non-ZST sibling fields before storing (matching `emit_store_through_stmts`).
    fn try_tier2_union_raw_write(&mut self, ptr_val: Option<ValueId>) -> Res<Option<Vec<Stmt>>> {
        let Some(pv) = ptr_val else {
            return Ok(None);
        };
        let Some((_, root, path)) = self.cx.unfold_inline_view(pv) else {
            return Ok(None);
        };
        if !self.path_ends_on_tier2_union_field(root, &path) {
            return Ok(None);
        }
        let walk = self.cx.walk_place(&root, &path)?;
        let Some(union_access) = walk.meta.union_field() else {
            return Ok(None);
        };
        if self
            .cx
            .byte_layout_union_size(union_access.union_ty)
            .is_some()
            || !matches!(
                walk.place,
                super::super::place::JsPlace::Field { .. }
                    | super::super::place::JsPlace::Elem { .. }
            )
        {
            return Ok(None);
        }
        let value = self.arg(1)?;
        let mut stmts = Vec::new();
        // Evaluate RHS before clearing sibling union fields.
        let val_atom = self.cx.bind_atom(&mut stmts, value);
        let (base_atom, rebuilt_place, elem_idx_atom) = match walk.place {
            super::super::place::JsPlace::Field { base, name } => {
                let base_atom = self.cx.bind_atom(&mut stmts, base);
                let rebuilt = super::super::place::JsPlace::Field {
                    base: base_atom.to_expr(),
                    name,
                };
                (base_atom, rebuilt, None)
            }
            super::super::place::JsPlace::Elem { base, index } => {
                let base_atom = self.cx.bind_atom(&mut stmts, base);
                let idx_atom = self.cx.bind_atom(&mut stmts, index);
                let rebuilt = super::super::place::JsPlace::Elem {
                    base: base_atom.to_expr(),
                    index: idx_atom.to_expr(),
                };
                (base_atom, rebuilt, Some(idx_atom))
            }
            _ => unreachable!("checked Field | Elem above"),
        };
        self.cx.emit_clear_union_sibling_fields(
            &mut stmts,
            &base_atom,
            union_access.union_ty,
            union_access.field_idx,
        )?;
        if self.cx.table.is_indirect(walk.ty) {
            if let Some(idx_atom) = elem_idx_atom {
                stmts.extend(self.cx.write_indirect(
                    walk.ty,
                    super::super::ptr::IndirectDest::Slot {
                        base: base_atom.into_expr(),
                        key: super::super::ptr::SlotKey::Index(idx_atom.into_expr()),
                    },
                    val_atom.into_expr(),
                )?);
                return Ok(Some(stmts));
            }
        }
        stmts.extend(
            self.cx
                .write_place(rebuilt_place, walk.ty, val_atom.into_expr())?,
        );
        Ok(Some(stmts))
    }

    fn path_ends_on_tier2_union_field(
        &self,
        root: mires_jir_ssa::repr::Root,
        path: &[mires_jir_ssa::repr::Proj],
    ) -> bool {
        let table = self.cx.table;
        let Some(mut cur_ty) = self.cx.func.root_ty(root) else {
            return false;
        };
        let mut landed_tier2_union = false;
        let mut variant: Option<u32> = None;
        for proj in path {
            match *proj {
                mires_jir_ssa::repr::Proj::Deref => {
                    let Some(pt) = value::pointee_of(table, cur_ty) else {
                        return false;
                    };
                    cur_ty = pt;
                    variant = None;
                    landed_tier2_union = false;
                }
                mires_jir_ssa::repr::Proj::Downcast { variant: v } => {
                    variant = Some(v);
                }
                mires_jir_ssa::repr::Proj::Field { field, ty } => {
                    let is_trans = table
                        .field(
                            cur_ty,
                            variant.map(mires_object::jir::types::VariantIdx),
                            mires_object::jir::types::FieldIdx(field),
                        )
                        .is_some_and(|d| {
                            matches!(d.key, mires_object::jir::types::FieldKey::Transparent)
                                && !table.is_zst(ty)
                        });
                    if !is_trans {
                        let parent_peeled = table.peeled(cur_ty);
                        landed_tier2_union = variant.is_none()
                            && !table.is_zst(ty)
                            && self.cx.byte_layout_union_size(parent_peeled).is_none()
                            && matches!(
                                value::kind(table, parent_peeled),
                                Some(TypeKind::Adt {
                                    kind: mires_object::jir::types::AdtKind::Union { fields, .. },
                                    ..
                                }) if fields.len() > 1
                            );
                    }
                    cur_ty = ty;
                    variant = None;
                }
                mires_jir_ssa::repr::Proj::Index(_)
                | mires_jir_ssa::repr::Proj::ConstantIndex { .. } => {
                    let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                        table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                    else {
                        return false;
                    };
                    cur_ty = *element;
                    variant = None;
                    landed_tier2_union = false;
                }
                mires_jir_ssa::repr::Proj::Subslice { .. } => {
                    variant = None;
                    landed_tier2_union = false;
                }
            }
        }
        landed_tier2_union
    }

    /// `read_via_copy(p)`: a **copy** of the pointee that shares nothing with it.
    fn read_via_copy(&mut self) -> Res<Expr> {
        let pointee = self.type_at(0)?;
        let ptr_val = self.args.first().copied();
        let is_direct = ptr_val.is_some_and(|v| self.cx.is_direct_ref_copy_cast(v));
        let ptr = self.arg(0)?;
        let ptr_summary = self.cx.ptr_summary_of_val_or_expr(ptr_val, &ptr);
        if !is_direct
            && ptr_summary.world.is_world2_linear()
            && crate::analysis::ptr_world::w2_byte_array_shape(self.cx.table, pointee).is_some()
        {
            return Ok(self.cx.emit_world2_byte_array_read(ptr, pointee));
        }
        if !is_direct {
            if let Some(inlined) = self.cx.deref_read_copy_pod_flat(pointee, ptr.clone()) {
                return Ok(inlined);
            }
        }
        let elide_clone = !is_direct
            && self.cx.opts.is_optimized()
            && self.cx.table.needs_clone(pointee)
            && !ptr_summary.world.is_world2_linear()
            && !ptr_summary.world.needs_w2_guard()
            && !ptr_summary.byte_view.raw_byte_derefs()
            && self.can_elide_overwritten_read_via_copy(pointee, ptr_val);
        let read = if is_direct {
            ptr
        } else {
            self.cx.deref_read_val(pointee, ptr, ptr_val)
        };
        Ok(if self.cx.table.needs_clone(pointee) && !elide_clone {
            self.cx
                .clone_value_for_heap(pointee, read, value::ClonePolicy::Speed)
        } else {
            read
        })
    }

    /// Returns `true` when `read_via_copy(p)` (e.g. inlined `mem::replace` / `Option::take`) is
    /// immediately followed in the same basic block by a reference-replacing overwrite of the exact
    /// same slot (`write_via_move`, `StoreThrough`, `SetField`, or `CellStore`) with zero
    /// intervening reads, calls, or aliasing uses of the result, so transferring the JS object
    /// reference directly without `clone_value` is 100% sound.
    fn can_elide_overwritten_read_via_copy(
        &self,
        pointee: TypeId,
        ptr_val: Option<ValueId>,
    ) -> bool {
        use mires_object::jir::semantic::{BinaryOp, CallSemantic, DropGlue, StandardOperation};

        let (Some(res), Some(p1)) = (self.result, ptr_val) else {
            return false;
        };
        // Never elide if expression fusion inlined `res` past the read site.
        if self.cx.is_inline(res) {
            return false;
        }
        let table = self.cx.table;
        if !value::is_slot_pointee(table, pointee)
            || table.crosses_transparent_union(pointee)
            || self.cx.soa_layout(pointee).is_some()
            || self.cx.flat_array_shape(pointee).is_some()
            || self.cx.pod_flat_layout(pointee).is_some()
        {
            return false;
        }
        // When `pointee` is indirect, overwriting through a bare thin pointer mutates the object
        // in place (`overwrite_indirect`); elision is ONLY sound when `can_direct_plain_store`
        // holds AND the pointer targets a genuine replaceable slot (`base[idx] = v` /
        // `base.field = v` / cell variable rebind).
        let needs_replaceable_slot = table.is_indirect(pointee);
        if needs_replaceable_slot && !self.cx.can_direct_plain_store(pointee) {
            return false;
        }

        // Trace `v` through pure pointer identity wrappers (`Copy`/`Move`/`PtrToPtr`/`Subtype`).
        let peel_ptr = |mut v: ValueId| -> ValueId {
            for _ in 0..8 {
                let Some(def) = self.cx.def_of(v) else {
                    break;
                };
                match def.kind {
                    OpKind::Copy(inner)
                    | OpKind::Move(inner)
                    | OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v: inner,
                        ..
                    } => v = inner,
                    _ => break,
                }
            }
            v
        };

        // Resolve the canonical `(Root, &[Proj])` of a `BorrowView`/`RawView`, if any.
        let view_place = |v: ValueId| -> Option<(Root, &[Proj])> {
            let def = self.cx.def_of(peel_ptr(v))?;
            match &def.kind {
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    Some((*root, path.as_slice()))
                }
                _ => None,
            }
        };

        let same_ptr = |a: ValueId, b: ValueId| -> bool {
            let pa = peel_ptr(a);
            let pb = peel_ptr(b);
            if pa == pb {
                return true;
            }
            matches!((view_place(pa), view_place(pb)), (Some((ra, path_a)), Some((rb, path_b))) if ra == rb && path_a == path_b)
        };

        // Proves that `write_via_move(p)` / `StoreThrough(p)` emits a reference-replacing slot
        // assignment (`base[idx] = v` or `base.field = v`) rather than in-place `overwrite_indirect`.
        let is_replaceable_indirect_slot = |p: ValueId| -> bool {
            let root_p = peel_ptr(p);
            let Some(def) = self.cx.def_of(root_p) else {
                return false;
            };
            match &def.kind {
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    let Some(last) = path.last() else {
                        return false;
                    };
                    let mut cur_ty = match *root {
                        Root::Value(v) => self.cx.func.values[v].ty,
                        Root::Cell(c) => self.cx.func.cells[c].ty,
                    };
                    for step in &path[..path.len() - 1] {
                        cur_ty = match step {
                            Proj::Deref => {
                                let Some(pt) = value::pointee_of(table, table.peeled(cur_ty))
                                else {
                                    return false;
                                };
                                pt
                            }
                            Proj::Field { ty, .. } => *ty,
                            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                match value::kind(table, table.peeled(cur_ty)) {
                                    Some(
                                        TypeKind::Array { element, .. } | TypeKind::Slice(element),
                                    ) => *element,
                                    _ => return false,
                                }
                            }
                            Proj::Downcast { .. } | Proj::Subslice { .. } => cur_ty,
                        };
                    }
                    let parent_peeled = table.peeled(cur_ty);
                    if table.transparent_field(cur_ty).is_some()
                        || table.crosses_transparent_union(cur_ty)
                        || self.cx.soa_layout(parent_peeled).is_some()
                        || self.cx.pod_flat_layout(parent_peeled).is_some()
                        || self.cx.flat_i64_array_info(parent_peeled).is_some()
                        || self
                            .cx
                            .flat_fields_plan()
                            .is_some_and(|fp| fp.get(table, parent_peeled).is_some())
                    {
                        return false;
                    }
                    match last {
                        Proj::Index(_) | Proj::ConstantIndex { .. } => matches!(
                            value::kind(table, parent_peeled),
                            Some(TypeKind::Array { .. } | TypeKind::Slice(_))
                        ),
                        // `write_via_move` on a named/tuple field routes through
                        // `write_indirect(SlotKey::Field)` -> `__rt._put`, which overwrites the
                        // existing object in place rather than rebinding `base.field = v`.
                        Proj::Field { .. } => false,
                        _ => false,
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    ..
                } => true,
                OpKind::Intrinsic { name, .. } => matches!(
                    self.cx.interns.str(*name),
                    Some("offset" | "arith_offset" | "slice_get_unchecked")
                ),
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                    ..
                } => true,
                OpKind::NativeVec(nv) => matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                ),
                OpKind::SoaVec(soa) => matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                        | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
                ),
                _ => false,
            }
        };

        // Locate `(block_id, op_idx)` of this `read_via_copy` op.
        let mut loc: Option<(RBlockId, usize)> = None;
        'find: for (bb, block) in self.cx.func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if op.result == Some(res) {
                    loc = Some((bb, oi));
                    break 'find;
                }
            }
        }
        let Some((bb, op_idx)) = loc else {
            return false;
        };
        let pointee_peeled = table.peeled(pointee);
        let ops = &self.cx.func.blocks[bb].plain_ops;
        for later in &ops[op_idx + 1..] {
            // Check if `later` is a matching reference-replacing overwrite of `p1`.
            let mut uses_res = false;
            later.kind.for_each_use(|u| {
                if u == res {
                    uses_res = true;
                }
            });
            if uses_res {
                return false;
            }
            match &later.kind {
                OpKind::Intrinsic {
                    name, types, args, ..
                } if matches!(
                    self.cx.interns.str(*name),
                    Some(
                        "write_via_move"
                            | "volatile_store"
                            | "unaligned_volatile_store"
                            | "nontemporal_store"
                    )
                ) =>
                {
                    let same_ty = types
                        .first()
                        .is_some_and(|&t| table.peeled(t) == pointee_peeled);
                    let same_dst = args.first().is_some_and(|&p2| same_ptr(p1, p2));
                    if same_ty && same_dst {
                        return !needs_replaceable_slot || is_replaceable_indirect_slot(p1);
                    }
                    return false;
                }
                OpKind::StoreThrough { ptr: p2, .. } => {
                    let same_ty =
                        value::pointee_of(table, table.peeled(self.cx.func.values[*p2].ty))
                            .is_some_and(|t| table.peeled(t) == pointee_peeled);
                    if same_ty && same_ptr(p1, *p2) {
                        return !needs_replaceable_slot || is_replaceable_indirect_slot(p1);
                    }
                    return false;
                }
                OpKind::CellStore { cell, .. } => {
                    if let Some((Root::Cell(c), [])) = view_place(p1) {
                        if c == *cell && table.peeled(self.cx.func.cells[c].ty) == pointee_peeled {
                            return true;
                        }
                    }
                    return false;
                }
                OpKind::SetField {
                    base,
                    variant,
                    field,
                    ..
                } => {
                    if let Some((Root::Value(b), path)) = view_place(p1) {
                        let path_matches = match (variant, path) {
                            (None, [Proj::Field { field: pf, ty }]) => {
                                *pf == *field && table.peeled(*ty) == pointee_peeled
                            }
                            (
                                Some(v),
                                [Proj::Downcast { variant: dv, .. }, Proj::Field { field: pf, ty }],
                            ) => *dv == *v && *pf == *field && table.peeled(*ty) == pointee_peeled,
                            _ => false,
                        };
                        if b == *base && path_matches {
                            return !needs_replaceable_slot || is_replaceable_indirect_slot(p1);
                        }
                    }
                    return false;
                }
                // Pure, non-throwing, non-memory-reading ops (e.g. building the replacement
                // value or casting `p` before the immediate write) may sit between `read_via_copy`
                // and the overwrite.
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Cast { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::VtableEq { .. }
                | OpKind::Unary { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Binary { op: bin, .. } if !matches!(bin, BinaryOp::Div | BinaryOp::Rem) => {
                }
                _ => return false,
            }
        }
        false
    }

    /// `typed_swap_nonoverlapping(x, y)`: exchange the two pointees.
    fn typed_swap(&mut self) -> Res<Outcome> {
        let pointee = self.type_at(0)?;
        let x_val = self.args.first().copied();
        let y_val = self.args.get(1).copied();
        let x_direct = x_val.is_some_and(|v| self.cx.is_direct_ref_copy_cast(v));
        let y_direct = y_val.is_some_and(|v| self.cx.is_direct_ref_copy_cast(v));
        let (mut x, mut y) = (self.arg(0)?, self.arg(1)?);
        let both_w2 = !x_direct
            && !y_direct
            && self
                .cx
                .ptr_summary_of_val_or_expr(x_val, &x)
                .world
                .is_world2_linear()
            && self
                .cx
                .ptr_summary_of_val_or_expr(y_val, &y)
                .world
                .is_world2_linear();
        if both_w2 {
            if self.cx.table.is_zst(pointee) {
                return Ok(Outcome::Done(Vec::new()));
            }
            let byte_swap_len =
                crate::analysis::ptr_world::w2_byte_array_shape(self.cx.table, pointee)
                    .map(|(_signed, len)| len)
                    .or_else(|| {
                        matches!(
                            value::kind(self.cx.table, self.cx.table.peeled(pointee)),
                            Some(TypeKind::Bool)
                        )
                        .then_some(1)
                    });
            if let Some(len) = byte_swap_len {
                let mut stmts = Vec::new();
                let xo = self.cx.bind_temp_if_needed(
                    jsast::binary(BinOp::BitAnd, x, jsast::num(0x7fff_ffff_u32)),
                    &mut stmts,
                );
                let yo = self.cx.bind_temp_if_needed(
                    jsast::binary(BinOp::BitAnd, y, jsast::num(0x7fff_ffff_u32)),
                    &mut stmts,
                );
                let w2_u8 = || jsast::member(jsast::id("__rt"), ShimHelper::W2U8.name());
                match len {
                    1 => {
                        let (bind_t, t) = self.cx.temp(jsast::index(w2_u8(), xo.clone()));
                        stmts.push(bind_t);
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(w2_u8(), xo),
                            jsast::index(w2_u8(), yo.clone()),
                        ));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(w2_u8(), yo),
                            t,
                        ));
                    }
                    2 => {
                        let xo1 = jsast::binary(BinOp::Add, xo.clone(), jsast::num(1));
                        let yo1 = jsast::binary(BinOp::Add, yo.clone(), jsast::num(1));
                        let (bind_t0, t0) = self.cx.temp(jsast::index(w2_u8(), xo.clone()));
                        let (bind_t1, t1) = self.cx.temp(jsast::index(w2_u8(), xo1.clone()));
                        stmts.push(bind_t0);
                        stmts.push(bind_t1);
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(w2_u8(), xo),
                            jsast::index(w2_u8(), yo.clone()),
                        ));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(w2_u8(), xo1),
                            jsast::index(w2_u8(), yo1.clone()),
                        ));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(w2_u8(), yo),
                            t0,
                        ));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(w2_u8(), yo1),
                            t1,
                        ));
                    }
                    4 => {
                        let w2_dv = || jsast::member(jsast::id("__rt"), ShimHelper::W2Dv.name());
                        let (bind_t, t) = self.cx.temp(jsast::method_call(
                            w2_dv(),
                            "getUint32",
                            vec![xo.clone(), Expr::Bool(true)],
                        ));
                        stmts.push(bind_t);
                        stmts.push(jsast::expr_stmt(jsast::method_call(
                            w2_dv(),
                            "setUint32",
                            vec![
                                xo,
                                jsast::method_call(
                                    w2_dv(),
                                    "getUint32",
                                    vec![yo.clone(), Expr::Bool(true)],
                                ),
                                Expr::Bool(true),
                            ],
                        )));
                        stmts.push(jsast::expr_stmt(jsast::method_call(
                            w2_dv(),
                            "setUint32",
                            vec![yo, t, Expr::Bool(true)],
                        )));
                    }
                    _ => {
                        let (bind_t, t) = self.cx.temp(jsast::method_call(
                            w2_u8(),
                            "slice",
                            vec![
                                xo.clone(),
                                jsast::binary(BinOp::Add, xo.clone(), jsast::num(len as f64)),
                            ],
                        ));
                        stmts.push(bind_t);
                        stmts.push(jsast::expr_stmt(jsast::method_call(
                            w2_u8(),
                            "copyWithin",
                            vec![
                                xo,
                                yo.clone(),
                                jsast::binary(BinOp::Add, yo.clone(), jsast::num(len as f64)),
                            ],
                        )));
                        stmts.push(jsast::expr_stmt(jsast::method_call(
                            w2_u8(),
                            "set",
                            vec![t, yo],
                        )));
                    }
                }
                return Ok(Outcome::Done(stmts));
            }
            if !matches!(x, Expr::Ident(_)) {
                x = self.temp(x);
            }
            if !matches!(y, Expr::Ident(_)) {
                y = self.temp(y);
            }
            let read = self.cx.deref_read_val(pointee, x.clone(), x_val);
            let saved = self.temp(read);
            let y_read = self.cx.deref_read_val(pointee, y.clone(), y_val);
            let mut statements = self.cx.deref_write_val(pointee, x, x_val, y_read)?;
            statements.extend(self.cx.deref_write_val(pointee, y, y_val, saved)?);
            return Ok(Outcome::Done(statements));
        }
        let x_world = self.cx.ptr_summary_of_val_or_expr(x_val, &x).world;
        let y_world = self.cx.ptr_summary_of_val_or_expr(y_val, &y).world;
        if !x_direct
            && !y_direct
            && (x_world.is_world2_linear()
                || x_world.needs_w2_guard()
                || y_world.is_world2_linear()
                || y_world.needs_w2_guard())
            && matches!(
                value::kind(self.cx.table, self.cx.table.peeled(pointee)),
                Some(TypeKind::Bool)
            )
        {
            return Ok(Outcome::Done(
                self.typed_swap_bool_w2(x, y, x_world, y_world, false),
            ));
        }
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
            self.cx.clone_value(pointee, read)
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
            self.cx
                .write_indirect(pointee, super::super::ptr::IndirectDest::in_place(x), y_val)?
        } else {
            self.cx.deref_write(pointee, x, y_val)?
        };
        statements.extend(if y_direct {
            self.cx
                .write_indirect(pointee, super::super::ptr::IndirectDest::in_place(y), saved)?
        } else {
            self.cx.deref_write(pointee, y, saved)?
        });
        Ok(Outcome::Done(statements))
    }

    /// Raw-byte-preserving `typed_swap_nonoverlapping::<bool>` when either operand is
    /// `World2Linear` or `MixedStraddling`: avoids `!== 0` / `? 1 : 0` boolean normalization so
    /// non-`0`/`1` bytes survive untyped swaps while valid `0`/`1` bytes land as strict JS
    /// booleans in World-1 slots.
    fn typed_swap_bool_w2(
        &mut self,
        x: Expr,
        y: Expr,
        x_world: crate::analysis::ptr_world::PtrWorldKind,
        y_world: crate::analysis::ptr_world::PtrWorldKind,
        both_w2: bool,
    ) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        let w2_u8 = || jsast::member(jsast::id("__rt"), ShimHelper::W2U8.name());
        if both_w2 {
            let xo = self.cx.bind_temp_if_needed(
                jsast::binary(BinOp::BitAnd, x, jsast::num(0x7fff_ffff_u32)),
                &mut stmts,
            );
            let yo = self.cx.bind_temp_if_needed(
                jsast::binary(BinOp::BitAnd, y, jsast::num(0x7fff_ffff_u32)),
                &mut stmts,
            );
            let (bind_t, t) = self.cx.temp(jsast::index(w2_u8(), xo.clone()));
            stmts.push(bind_t);
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(w2_u8(), xo),
                jsast::index(w2_u8(), yo.clone()),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(w2_u8(), yo),
                t,
            ));
            return stmts;
        }
        let x = self.cx.bind_atom(&mut stmts, x).into_expr();
        let y = self.cx.bind_atom(&mut stmts, y).into_expr();
        let read_side = |cx: &mut super::super::JsCx<'_>,
                         p: &Expr,
                         world: crate::analysis::ptr_world::PtrWorldKind|
         -> Expr {
            let w2_read = jsast::index(
                w2_u8(),
                jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32)),
            );
            if world.is_world2_linear() {
                w2_read
            } else {
                let w1_read = super::super::ptr::SlotExpr::from_expr(p.clone()).read(cx);
                if world.needs_w2_guard() {
                    jsast::cond(super::super::JsCx::world2_ptr_guard(p), w2_read, w1_read)
                } else {
                    w1_read
                }
            }
        };
        let rx = read_side(self.cx, &x, x_world);
        let (bind_xv, xv) = self.cx.temp(rx);
        let ry = read_side(self.cx, &y, y_world);
        let (bind_yv, yv) = self.cx.temp(ry);
        stmts.push(bind_xv);
        stmts.push(bind_yv);
        let write_side = |cx: &mut super::super::JsCx<'_>,
                          p: &Expr,
                          world: crate::analysis::ptr_world::PtrWorldKind,
                          v: &Expr|
         -> Vec<Stmt> {
            let is_num = jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, v.clone()),
                jsast::string("number"),
            );
            let w2_byte = jsast::cond(
                is_num.clone(),
                jsast::binary(BinOp::BitAnd, v.clone(), jsast::num(255)),
                jsast::cond(v.clone(), jsast::num(1), jsast::num(0)),
            );
            let w2_stmt = jsast::assign_stmt(
                jsast::AssignTarget::index(
                    w2_u8(),
                    jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32)),
                ),
                w2_byte,
            );
            if world.is_world2_linear() {
                return vec![w2_stmt];
            }
            let w1_val = jsast::cond(
                is_num,
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, v.clone(), jsast::num(0)),
                    Expr::Bool(false),
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, v.clone(), jsast::num(1)),
                        Expr::Bool(true),
                        jsast::binary(BinOp::BitAnd, v.clone(), jsast::num(255)),
                    ),
                ),
                v.clone(),
            );
            let (mut w1_stmts, target) =
                super::super::ptr::SlotExpr::from_expr(p.clone()).element_target(cx);
            if let jsast::AssignTarget::Member { object: parent, .. } = &target {
                w1_stmts.extend(cx.raw_slot_parent_init_guards(parent.as_ref()));
            }
            w1_stmts.push(super::super::place::assign_slot_target_stmt(target, w1_val));
            if world.needs_w2_guard() {
                vec![jsast::if_else(
                    super::super::JsCx::world2_ptr_guard(p),
                    vec![w2_stmt],
                    w1_stmts,
                )]
            } else {
                w1_stmts
            }
        };
        stmts.extend(write_side(self.cx, &x, x_world, &yv));
        stmts.extend(write_side(self.cx, &y, y_world, &xv));
        stmts
    }

    /// `compare_bytes(a, b, count)`: lexicographic byte comparison with a Tier-A `Uint8Array`
    /// inline fast path when raw byte views and non-Rc raw allocations are absent.
    fn compare_bytes(&mut self) -> Res<Outcome> {
        let a_val = self.args.first().copied();
        let b_val = self.args.get(1).copied();
        let a = self.arg(0)?;
        let b = self.arg(1)?;
        let n = self.arg(2)?;
        if self.constant_u32(2) == Some(0) {
            return Ok(Outcome::Value(jsast::num(0)));
        }
        if self
            .cx
            .ptr_summary_of_val_or_expr(a_val, &a)
            .world
            .is_world2_linear()
            && self
                .cx
                .ptr_summary_of_val_or_expr(b_val, &b)
                .world
                .is_world2_linear()
        {
            let ao = self.temp(jsast::binary(BinOp::BitAnd, a, jsast::num(0x7fff_ffff_u32)));
            let bo = self.temp(jsast::binary(BinOp::BitAnd, b, jsast::num(0x7fff_ffff_u32)));
            let n = self.bind_atom(n).into_expr();
            let res = self.temp_var(jsast::num(0));
            let (bind_i, idx_name) = self.cx.temp_var(jsast::num(0));
            let idx = jsast::id(idx_name.clone());
            let w2_u8 = || jsast::member(jsast::id("__rt"), ShimHelper::W2U8.name());
            let (bind_d, d) = self.cx.temp(jsast::binary(
                BinOp::Sub,
                jsast::index(w2_u8(), jsast::binary(BinOp::Add, ao.clone(), idx.clone())),
                jsast::index(w2_u8(), jsast::binary(BinOp::Add, bo.clone(), idx.clone())),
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
                    jsast::AssignTarget::ident(idx_name.clone()),
                    jsast::num(1),
                )),
            ];
            let mut cmp_stmts = vec![bind_i];
            if self.cx.opts.is_optimized()
                && self.cx.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
                && self.constant_u32(2).is_none_or(|c| c >= 8)
            {
                let (bind_words, words) =
                    self.cx
                        .temp(jsast::binary(BinOp::UShr, n.clone(), jsast::num(2)));
                let (bind_ai, ai) =
                    self.cx
                        .temp(jsast::binary(BinOp::UShr, ao.clone(), jsast::num(2)));
                let (bind_bi, bi) =
                    self.cx
                        .temp(jsast::binary(BinOp::UShr, bo.clone(), jsast::num(2)));
                let (bind_w, w_name) = self.cx.temp_var(jsast::num(0));
                let w = jsast::id(w_name.clone());
                let w2_u32 = || jsast::member(jsast::id("__rt"), ShimHelper::W2U32.name());
                let word_cond = jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Lt, w.clone(), words),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(w2_u32(), jsast::binary(BinOp::Add, ai, w.clone())),
                        jsast::index(w2_u32(), jsast::binary(BinOp::Add, bi, w.clone())),
                    ),
                );
                let word_scan = jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Ge, n.clone(), jsast::num(8)),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::binary(
                                BinOp::BitAnd,
                                jsast::binary(BinOp::BitOr, ao.clone(), bo.clone()),
                                jsast::num(3),
                            ),
                            jsast::num(0),
                        ),
                    ),
                    vec![
                        bind_words,
                        bind_ai,
                        bind_bi,
                        bind_w,
                        jsast::while_(
                            word_cond,
                            vec![jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::ident(w_name),
                                jsast::num(1),
                            ))],
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(idx_name),
                            jsast::binary(BinOp::Shl, w, jsast::num(2)),
                        ),
                    ],
                );
                cmp_stmts.push(word_scan);
            }
            cmp_stmts.push(jsast::while_(jsast::binary(BinOp::Lt, idx, n), loop_body));
            self.prelude.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, ao, bo),
                cmp_stmts,
            ));
            return Ok(Outcome::Value(jsast::id(res)));
        }
        let heap = self.cx.heap();
        if !(self.cx.opts.is_optimized()
            && self.cx.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
            && heap.is_unregistered_typed_heap()
            && !heap.non_rc_raw_alloc_reachable()
            && !self.cx.plans.byte_views.raw_byte_derefs())
        {
            return Ok(Outcome::Value(shim_call(
                ShimHelper::CompareBytes,
                vec![a, b, n],
            )));
        }
        let a = self.bind_atom(a).into_expr();
        let b = self.bind_atom(b).into_expr();
        let n = self.bind_atom(n).into_expr();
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
    fn write_bytes(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        dst_val: Option<ValueId>,
        byte: Expr,
        count: Expr,
    ) -> Vec<Stmt> {
        let table = self.cx.table;
        if table.is_zst(pointee) {
            return Vec::new();
        }
        let peeled = table.peeled(pointee);
        let size = value::size_of(table, peeled).unwrap_or(1);
        let dst_w = self.cx.ptr_summary_of_val_or_expr(dst_val, &dst).world;
        if dst_w.is_world2_linear() {
            if count == jsast::num(0) {
                return Vec::new();
            }
            let count_is_nonzero_lit = matches!(count, Expr::Num(n) if n.is_finite() && n > 0.0);
            let mut stmts = Vec::new();
            let count_ref = if count_is_nonzero_lit {
                count
            } else {
                self.cx.bind_temp_if_needed(count, &mut stmts)
            };
            let (bind_d, doff) = self.cx.temp(jsast::binary(
                BinOp::BitAnd,
                dst,
                jsast::num(0x7fff_ffff_u32),
            ));
            let bytes = if size == 1 {
                count_ref.clone()
            } else {
                jsast::call(
                    jsast::member(jsast::id("Math"), "imul"),
                    vec![count_ref.clone(), jsast::num(size as f64)],
                )
            };
            let fill = jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("__rt"), ShimHelper::W2U8.name()),
                "fill",
                vec![
                    jsast::binary(BinOp::BitAnd, byte, jsast::num(255)),
                    doff.clone(),
                    jsast::binary(BinOp::Add, doff, bytes),
                ],
            ));
            if count_is_nonzero_lit {
                stmts.push(bind_d);
                stmts.push(fill);
            } else {
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictNe, count_ref, jsast::num(0)),
                    vec![bind_d, fill],
                ));
            }
            return stmts;
        }
        let one_byte =
            size == 1 && (table.int_info(peeled).is_some() || value::is_bool(table, peeled));
        let mut stmts = Vec::new();
        let mut args = if one_byte {
            let value = if value::is_bool(table, peeled) {
                match byte {
                    Expr::Num(n) if n.is_finite() => match (n as i64) & 255 {
                        0 => Expr::Bool(false),
                        1 => Expr::Bool(true),
                        b => jsast::num(b as f64),
                    },
                    other => {
                        let b = self.cx.bind_atom(&mut stmts, other).into_expr();
                        jsast::cond(
                            jsast::binary(BinOp::StrictEq, b.clone(), jsast::num(0)),
                            Expr::Bool(false),
                            jsast::cond(
                                jsast::binary(BinOp::StrictEq, b.clone(), jsast::num(1)),
                                Expr::Bool(true),
                                jsast::binary(BinOp::BitAnd, b, jsast::num(255)),
                            ),
                        )
                    }
                }
            } else {
                match table.int_info(peeled) {
                    Some((true, bits)) => value::mask(table.int_repr(peeled), true, bits, byte),
                    _ => byte,
                }
            };
            vec![dst, value, count]
        } else if let Some(union_size) = self.cx.byte_layout_union_size(peeled) {
            let fresh = jsast::new(jsast::id("Uint8Array"), vec![jsast::num(union_size as f64)]);
            vec![dst, byte, count, fresh]
        } else if let Some(template) = self.byte_array_zero_template(peeled) {
            vec![dst, byte, count, template]
        } else if let Some(pattern_fn) = self.byte_aggregate_pattern_fn(peeled) {
            vec![dst, byte, count, pattern_fn]
        } else {
            let Some(zero) = self.cx.zero_value_for_heap_plan(peeled, self.cx.heap()) else {
                return vec![jsast::expr_stmt(
                    self.cx.zombie(
                        "`write_bytes` is not supported by mires for this pointee: a byte \
                     pattern names a value only for a one byte pointee, and zero for a scalar one"
                            .to_owned(),
                    ),
                )];
            };
            vec![dst, byte, count, zero]
        };
        if size > 1 && dst_w.needs_w2_guard() {
            args.push(jsast::num(size as f64));
        }
        stmts.push(jsast::expr_stmt(shim_call(ShimHelper::WriteBytes, args)));
        stmts
    }

    /// Synthesizes a byte-typed zero template (`Uint8Array` / `Int8Array` / `[false, ...]` or
    /// nested arrays thereof) for fixed arrays of one-byte leaves (`u8`, `i8`, `bool`) so
    /// `__rt.write_bytes` can safely repeat non-zero byte patterns over them without loosening
    /// fail-closed rejection on wider element arrays like `[u32; N]`.
    fn byte_array_zero_template(&self, ty: TypeId) -> Option<Expr> {
        let table = self.cx.table;
        if self
            .cx
            .flat_fields_plan()
            .and_then(|p| p.get(table, ty))
            .is_some()
            || self.cx.soa_array_layout(ty).is_some()
        {
            return None;
        }
        byte_array_zero_template_inner(table, ty, 0)
    }

    /// Synthesizes a `($b) => ...` pattern factory for unpadded aggregates whose non-ZST leaves
    /// are all 1-byte scalars (`u8`, `i8`, `bool`), so `__rt.write_bytes` writes exact per-field
    /// signedness without runtime guessing (fixing `(i8, i8)` and `dev` `struct BytePair`).
    fn byte_aggregate_pattern_fn(&self, ty: TypeId) -> Option<Expr> {
        let table = self.cx.table;
        if self.cx.pod_flat_layout(ty).is_some()
            || self
                .cx
                .flat_fields_plan()
                .and_then(|p| p.get(table, ty))
                .is_some()
            || self.cx.soa_array_layout(ty).is_some()
        {
            return None;
        }
        let body = self.byte_aggregate_pattern_expr(ty, 0)?;
        Some(jsast::arrow(vec!["$b".to_owned()], body))
    }

    fn byte_aggregate_pattern_expr(&self, ty: TypeId, depth: u8) -> Option<Expr> {
        if depth > 8 {
            return None;
        }
        let table = self.cx.table;
        let peeled = table.peeled(ty);
        if table.is_zst(peeled) {
            return Some(jsast::undefined());
        }
        let desc = table.get(peeled)?;
        if desc.candidate().is_special_repr() {
            return None;
        }
        match &desc.kind {
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            } => Some(jsast::id("$b")),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            } => Some(jsast::binary(
                BinOp::Shr,
                jsast::binary(BinOp::Shl, jsast::id("$b"), jsast::num(24.0)),
                jsast::num(24.0),
            )),
            TypeKind::Bool => Some(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$b"), jsast::num(0.0)),
                jsast::boolean(false),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("$b"), jsast::num(1.0)),
                    jsast::boolean(true),
                    jsast::id("$b"),
                ),
            )),
            TypeKind::Array { element, length } => {
                let len = usize::try_from(*length).ok()?;
                let elem_peeled = table.peeled(*element);
                if matches!(
                    table.get(elem_peeled).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    })
                ) {
                    return Some(jsast::method_call(
                        jsast::new(jsast::id("Uint8Array"), vec![jsast::num(len as f64)]),
                        "fill",
                        vec![jsast::id("$b")],
                    ));
                }
                if matches!(
                    table.get(elem_peeled).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W8,
                    })
                ) {
                    let s = jsast::binary(
                        BinOp::Shr,
                        jsast::binary(BinOp::Shl, jsast::id("$b"), jsast::num(24.0)),
                        jsast::num(24.0),
                    );
                    return Some(jsast::method_call(
                        jsast::new(jsast::id("Int8Array"), vec![jsast::num(len as f64)]),
                        "fill",
                        vec![s],
                    ));
                }
                if len > 64 {
                    return None;
                }
                let mut elems = Vec::with_capacity(len);
                for _ in 0..len {
                    elems.push(self.byte_aggregate_pattern_expr(*element, depth + 1)?);
                }
                Some(jsast::array(elems))
            }
            TypeKind::Tuple(elems) => {
                let total = desc.layout.size()?;
                let mut sum = 0u64;
                let mut out = Vec::with_capacity(elems.len());
                for &et in elems {
                    let esz = table.get(table.peeled(et))?.layout.size()?;
                    sum = sum.checked_add(esz)?;
                    out.push(self.byte_aggregate_pattern_expr(et, depth + 1)?);
                }
                (sum == total).then_some(jsast::array(out))
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let total = desc.layout.size()?;
                let mut sum = 0u64;
                let mut entries = Vec::with_capacity(fields.len());
                for f in fields {
                    let fsz = table.get(table.peeled(f.ty))?.layout.size()?;
                    sum = sum.checked_add(fsz)?;
                    let k = value::key_name(self.cx.interns, f.key)?;
                    if k == "__proto__" {
                        return None;
                    }
                    let expr = self.byte_aggregate_pattern_expr(f.ty, depth + 1)?;
                    entries.push((k, expr));
                }
                (sum == total && !entries.is_empty()).then_some(jsast::object(entries))
            }
            _ => None,
        }
    }

    /// `raw_eq(a, b)`: whether the two pointees have the same bytes.
    fn raw_eq(&mut self) -> Res<Outcome> {
        let table = self.cx.table;
        let pointee = self.type_at(0)?;
        if table.is_zst(pointee) {
            return Ok(Outcome::Value(jsast::boolean(true)));
        }
        // A reference to an array or PodFlat byte buffer is the array itself, and `every` names
        // each element once.
        let is_flat_value_array = self.cx.pod_flat_layout(pointee).is_some()
            || self
                .cx
                .flat_array_shape(pointee)
                .is_some_and(|(element, _)| value::compares_by_value(table, element));
        if is_flat_value_array {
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
        if let Some(node) = pod_codec::classify_pod_with_pod_flat(
            table,
            self.cx.interns,
            pointee,
            pod_codec::ThinPtrPolicy::AllowRefsForPack,
            self.cx.env.plans.pod_flat,
        ) {
            let (lhs_val, rhs_val) = if value::is_slot(table, self.arg_ty(0)?) {
                let (a0, a1) = (self.arg(0)?, self.arg(1)?);
                let lhs = self.temp(a0);
                let rhs = self.temp(a1);
                if let Some(size) = self.cx.byte_layout_union_size(pointee) {
                    (
                        self.cx.read_byte_layout_slot_whole(lhs, size),
                        self.cx.read_byte_layout_slot_whole(rhs, size),
                    )
                } else {
                    (ptr::slot_element(lhs), ptr::slot_element(rhs))
                }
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
            "`raw_eq` is not supported by mires for this pointee: the bytes of a \
             value are not observable in a model where a value is a JavaScript object"
                .to_owned(),
        ))
    }
}

fn unwrap_sole_fields(cx: &JsCx<'_>, mut ty: TypeId) -> (TypeId, Vec<FieldKey>) {
    let mut keys = Vec::new();
    for _ in 0..16 {
        if cx.pod_flat_layout(ty).is_some() {
            break;
        }
        let Some((inner, key)) = cx.sole_field(ty) else {
            break;
        };
        keys.push(key);
        ty = inner;
    }
    (ty, keys)
}

fn apply_field_keys(
    interns: &mires_object::jir::interns::Interns,
    mut expr: Expr,
    keys: &[FieldKey],
) -> Expr {
    for &key in keys {
        expr = value::field_expr(interns, expr, key);
    }
    expr
}

/// Returns `true` when closed-world pointer-world facts prove that every lane of `TypeId` operand
/// `val` is a plain numeric hash word (produced by `TypeId::of::<T>()`), so `type_id_eq` can emit
/// direct `===` without a cold `typeof !== "number" && __rt.addr(...)` provenance fallback.
///
/// Fails closed whenever unoptimized, when the lane pointee is non-ZST, when `val` is locally
/// constructed via `Aggregate`/`Repeat`/`Transmute`/`PointerWithExposedProvenance`/non-u32 `Const`,
/// or when `ptr_summary_of_val(Some(val))` allows raw-byte reinterpretation, int-to-ptr, raw
/// allocations, or non-`World1Managed` pointers (including conservative global fallback when no
/// per-function `ptr_world` summary is available).
fn type_id_operand_is_pure_numeric(cx: &JsCx<'_>, mut val: ValueId, lane_pointee: TypeId) -> bool {
    if !cx.opts.is_optimized() || !cx.table.is_zst(lane_pointee) {
        return false;
    }
    for _ in 0..8 {
        let Some(op) = cx.def_of(val) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } if *inner != val => val = *inner,
            OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Const(_)
            | OpKind::Cast {
                kind: CastKind::Transmute | CastKind::PointerWithExposedProvenance,
                ..
            } => return false,
            _ => break,
        }
    }
    let summary = cx.ptr_summary_of_val(Some(val));
    summary.world == crate::analysis::ptr_world::PtrWorldKind::World1Managed
        && !summary.has_int_to_ptr
        && !summary.may_be_raw_alloc
        && !summary.touches_raw_bytes
        && !summary.byte_view.raw_byte_derefs()
}

struct ConstTypeIdInfo {
    target_ty: Option<TypeId>,
    words: Vec<u32>,
}

fn const_type_id_info(
    cx: &JsCx<'_>,
    mut v: ValueId,
    expected_len: usize,
    allow_scalar_int: bool,
) -> Option<ConstTypeIdInfo> {
    for _ in 0..8 {
        let op = cx.def_of(v)?;
        match &op.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } if *inner != v => v = *inner,
            OpKind::Const(tree) => {
                let mut cur = tree;
                for _ in 0..16 {
                    match cur {
                        ConstTree::Global {
                            target: GlobalReference::Type(ty),
                            offset,
                        } if expected_len == 1 => {
                            return Some(ConstTypeIdInfo {
                                target_ty: Some(*ty),
                                words: vec![u32::try_from(*offset).ok()?],
                            });
                        }
                        ConstTree::Aggregate(fields) if fields.len() == 1 && expected_len != 1 => {
                            cur = &fields[0];
                        }
                        ConstTree::Variant { fields, .. } if fields.len() == 1 => {
                            cur = &fields[0];
                        }
                        ConstTree::Aggregate(elems) if elems.len() == expected_len => {
                            let mut target_ty: Option<TypeId> = None;
                            let mut words = Vec::with_capacity(expected_len);
                            for (idx, elem) in elems.iter().enumerate() {
                                match elem {
                                    ConstTree::Global {
                                        target: GlobalReference::Type(ty),
                                        offset,
                                    } => {
                                        if let Some(prev) = target_ty {
                                            if prev != *ty {
                                                return None;
                                            }
                                        } else if idx > 0 {
                                            return None;
                                        } else {
                                            target_ty = Some(*ty);
                                        }
                                        words.push(u32::try_from(*offset).ok()?);
                                    }
                                    ConstTree::Address(offset)
                                        if idx > 0 && target_ty.is_some() =>
                                    {
                                        words.push(u32::try_from(*offset).ok()?);
                                    }
                                    ConstTree::Scalar { bits, width }
                                        if allow_scalar_int
                                            && target_ty.is_none()
                                            && width.bytes() <= 4 =>
                                    {
                                        words.push(u32::try_from(*bits).ok()?);
                                    }
                                    _ => return None,
                                }
                            }
                            return Some(ConstTypeIdInfo { target_ty, words });
                        }
                        _ => return None,
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn const_type_id_target_ty(cx: &JsCx<'_>, mut v: ValueId) -> Option<TypeId> {
    for _ in 0..8 {
        let op = cx.def_of(v)?;
        match &op.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } if *inner != v => v = *inner,
            OpKind::Const(tree) => {
                return crate::opt::type_id_fold::extract_const_type_id(tree).map(|(ty, _)| ty);
            }
            _ => return None,
        }
    }
    None
}

fn is_authenticated_core_std_op(op: StandardOperation) -> bool {
    crate::analysis::std_index::is_core_std_op(op)
        || matches!(
            op,
            StandardOperation::RefCellNew
                | StandardOperation::RefCellBorrow
                | StandardOperation::RefCellBorrowMut
                | StandardOperation::RefCellIntoInner
                | StandardOperation::RefCellGetMut
                | StandardOperation::RefCellReplace
                | StandardOperation::RefCellRefDeref
                | StandardOperation::RefCellRefMutDeref
                | StandardOperation::RefCellRefMutDerefMut
        )
}

/// Strictly authenticates whether `crate_id` belongs to Rust's `core` crate via rustc-tagged
/// standard/diagnostic items in `cx.plans.items` or `cx.table` (never via crate name strings).
fn is_authenticated_core_crate(cx: &JsCx<'_>, crate_id: u64) -> bool {
    for (item_id, entry) in cx.plans.items {
        if item_id.definition.crate_id == crate_id
            && entry.standard.is_some_and(is_authenticated_core_std_op)
        {
            return true;
        }
    }
    for desc in cx.table.iter() {
        if matches!(
            desc.candidate(),
            RepresentationCandidate::RefCell
                | RepresentationCandidate::RefCellRef
                | RepresentationCandidate::RefCellRefMut
        ) {
            if let TypeKind::Adt { def, .. } = desc.kind {
                if def.crate_id == crate_id {
                    return true;
                }
            }
        }
    }
    false
}

/// Matches a `TypeId` value produced by `<dyn core::any::Any>::type_id(&self)` (vtable slot 3 on
/// a strictly authenticated `dyn core::any::Any` trait object) and returns `(fat_arg, principal)`.
fn match_authenticated_dyn_any_type_id_call(
    cx: &JsCx<'_>,
    mut val: ValueId,
) -> Option<(ValueId, DefinitionId)> {
    const ANY_TYPE_ID_VTABLE_SLOT: u32 = 3;
    for _ in 0..8 {
        let op = cx.def_of(val)?;
        match &op.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } if *inner != val => val = *inner,
            OpKind::Deref(ptr) if *ptr != val => {
                let ptr_op = cx.def_of(*ptr)?;
                match &ptr_op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(inner),
                        path,
                        mutable: false,
                    } if path.is_empty() && *inner != val => val = *inner,
                    _ => return None,
                }
            }
            OpKind::Call {
                callee: RCallee::Virtual { slot, receiver },
                args,
                ..
            } if *slot == ANY_TYPE_ID_VTABLE_SLOT && args.len() == 1 => {
                let peeled_recv = cx.table.peeled(*receiver);
                let desc = cx.table.get(peeled_recv)?;
                let TypeKind::Dynamic {
                    principal: Some(principal),
                    ..
                } = desc.kind
                else {
                    return None;
                };
                let name = desc.name.and_then(|s| cx.interns.str(s))?;
                if name != "dyn core::any::Any" && !name.starts_with("dyn core::any::Any + ") {
                    return None;
                }
                if !is_authenticated_core_crate(cx, principal.def.crate_id) {
                    return None;
                }
                return Some((args[0], principal.def));
            }
            _ => return None,
        }
    }
    None
}

fn is_dyn_any_ptr_ty(table: &TypeTable, ty: TypeId, principal: DefinitionId) -> bool {
    let Some(pointee) = value::pointee_of(table, table.peeled(ty)) else {
        return false;
    };
    matches!(
        value::kind(table, table.peeled(pointee)),
        Some(TypeKind::Dynamic {
            principal: Some(p),
            ..
        }) if p.def == principal
    )
}

fn is_baseline_dyn_any_ptr(cx: &JsCx<'_>, val: ValueId, principal: DefinitionId) -> bool {
    let Some(def) = cx.func.values.get(val) else {
        return false;
    };
    def.carrier == Carrier::Baseline && is_dyn_any_ptr_ty(cx.table, def.ty, principal)
}

/// Peels `Copy`/`Move`/`Subtype` aliases to a non-inline baseline `ValueId`.
fn resolve_non_inline_baseline_val(cx: &JsCx<'_>, mut val: ValueId) -> Option<ValueId> {
    for _ in 0..8 {
        if !cx.is_inline(val) {
            return cx
                .func
                .values
                .get(val)
                .is_some_and(|def| def.carrier == Carrier::Baseline)
                .then_some(val);
        }
        let op = cx.def_of(val)?;
        match &op.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } if *inner != val => val = *inner,
            _ => return None,
        }
    }
    None
}

/// Resolves `fat` to a side-effect-free vtable metadata expression (`fat.$m` / `carrier.$m`)
/// without ever re-evaluating an inlined allocation or side-effecting call.
///
/// Handles:
/// - Non-inline `&dyn Any` / `Box<dyn Any>` fat-pointer locals (including `[Proj::Deref]`
///   reborrows);
/// - Pure slot derefs of non-inline `&Box<dyn Any>` / `&&dyn Any` (`BorrowView([Deref, Deref])`
///   and `Deref`) and local `Cell(Box<dyn Any> | &dyn Any)` borrows (`BorrowView(Cell, [Deref])`);
/// - Inlined `NativeRcDeref` / `RcDeref` on non-inline `&Rc<dyn Any>` (`NativeRc` or committed
///   `rcfree`), reading the `Rc<dyn Any>` carrier's `.$m` directly without re-running deref.
fn resolve_dyn_any_meta_expr(
    cx: &mut JsCx<'_>,
    mut fat: ValueId,
    principal: DefinitionId,
) -> Res<Option<Expr>> {
    for _ in 0..8 {
        if !cx.is_inline(fat) {
            if !is_baseline_dyn_any_ptr(cx, fat, principal) {
                return Ok(None);
            }
            return Ok(Some(jsast::member(cx.expr_of(fat)?, ptr::META)));
        }
        let Some(op) = cx.def_of(fat) else {
            return Ok(None);
        };
        match &op.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } if *inner != fat => fat = *inner,
            OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref]
                && *inner != fat
                && is_baseline_dyn_any_ptr(cx, *inner, principal) =>
            {
                fat = *inner;
            }
            OpKind::BorrowView {
                root: Root::Value(b_ref),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref, Proj::Deref] => {
                let Some(base_val) = resolve_non_inline_baseline_val(cx, *b_ref) else {
                    return Ok(None);
                };
                let Some(inner_ptr_ty) =
                    value::pointee_of(cx.table, cx.table.peeled(cx.func.values[base_val].ty))
                else {
                    return Ok(None);
                };
                if cx.table.is_indirect(inner_ptr_ty)
                    || !is_dyn_any_ptr_ty(cx.table, inner_ptr_ty, principal)
                {
                    return Ok(None);
                }
                let base_expr = cx.expr_of(base_val)?;
                let fat_expr = super::super::ptr::slot_element_read(cx, base_expr);
                return Ok(Some(jsast::member(fat_expr, ptr::META)));
            }
            OpKind::Deref(b_ref) => {
                let Some(base_val) = resolve_non_inline_baseline_val(cx, *b_ref) else {
                    return Ok(None);
                };
                let Some(inner_ptr_ty) =
                    value::pointee_of(cx.table, cx.table.peeled(cx.func.values[base_val].ty))
                else {
                    return Ok(None);
                };
                if cx.table.is_indirect(inner_ptr_ty)
                    || !is_dyn_any_ptr_ty(cx.table, inner_ptr_ty, principal)
                {
                    return Ok(None);
                }
                let base_expr = cx.expr_of(base_val)?;
                let fat_expr = super::super::ptr::slot_element_read(cx, base_expr);
                return Ok(Some(jsast::member(fat_expr, ptr::META)));
            }
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref] => {
                let cell_ty = cx.cell_ty(*cell)?;
                if cx.table.is_indirect(cell_ty) || !is_dyn_any_ptr_ty(cx.table, cell_ty, principal)
                {
                    return Ok(None);
                }
                let fat_expr = cx.cell_expr(*cell)?;
                return Ok(Some(jsast::member(fat_expr, ptr::META)));
            }
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::NativeRcDeref | StandardOperation::RcDeref,
                    ),
                args,
                ..
            } if args.len() == 1 => {
                let Some(rc_ref) = resolve_non_inline_baseline_val(cx, args[0]) else {
                    return Ok(None);
                };
                let Some(rc_ty) =
                    value::pointee_of(cx.table, cx.table.peeled(cx.func.values[rc_ref].ty))
                else {
                    return Ok(None);
                };
                let is_rcfree = crate::plan::rc_cell::is_rcfree_committed_ty(
                    cx.plans.repr.rc_cell_ops,
                    cx.plans.items,
                    cx.table,
                    rc_ty,
                );
                let is_native_rc = cx.heap().native_rc_enabled()
                    && cx.heap().is_native_rc_ty(cx.table, rc_ty)
                    && !crate::plan::rc_cell::is_rc_cell_committed_ty(
                        cx.plans.repr.rc_cell_ops,
                        cx.plans.items,
                        cx.table,
                        rc_ty,
                    );
                if !is_rcfree && !is_native_rc {
                    return Ok(None);
                }
                let Some(rc_pointee) = cx
                    .heap()
                    .native_rc_or_weak_pointee(cx.table, rc_ty)
                    .or_else(|| {
                        crate::analysis::heap::native_rc::global_rc_or_arc_parts(cx.table, rc_ty)
                            .map(|p| p.pointee_ty)
                    })
                else {
                    return Ok(None);
                };
                if !matches!(
                    value::kind(cx.table, cx.table.peeled(rc_pointee)),
                    Some(TypeKind::Dynamic {
                        principal: Some(p),
                        ..
                    }) if p.def == principal
                ) {
                    return Ok(None);
                }
                let rc_ref_expr = cx.expr_of(rc_ref)?;
                let carrier = if !cx.table.is_indirect(rc_ty) {
                    super::super::ptr::slot_element_read(cx, rc_ref_expr)
                } else {
                    let field = super::super::call::native_rc::rc_ptr_field_name(
                        cx.table, cx.interns, rc_ty,
                    );
                    jsast::member(rc_ref_expr, field)
                };
                return Ok(Some(jsast::member(carrier, ptr::META)));
            }
            OpKind::NativeRc(rc) => {
                let mires_jir_ssa::repr::NativeRcAction::Deref { recv } = rc.action else {
                    return Ok(None);
                };
                if !matches!(
                    rc.meta.pointee,
                    mires_jir_ssa::repr::NativeRcPointeeShape::Dyn
                ) {
                    return Ok(None);
                }
                let Some(rc_ref) = resolve_non_inline_baseline_val(cx, recv) else {
                    return Ok(None);
                };
                let Some(rc_ty) =
                    value::pointee_of(cx.table, cx.table.peeled(cx.func.values[rc_ref].ty))
                else {
                    return Ok(None);
                };
                if !matches!(
                    value::kind(cx.table, cx.table.peeled(rc.meta.pointee_ty)),
                    Some(TypeKind::Dynamic {
                        principal: Some(p),
                        ..
                    }) if p.def == principal
                ) {
                    return Ok(None);
                }
                let rc_ref_expr = cx.expr_of(rc_ref)?;
                let carrier = if !cx.table.is_indirect(rc_ty) {
                    super::super::ptr::slot_element_read(cx, rc_ref_expr)
                } else {
                    let field = super::super::call::native_rc::rc_ptr_field_name(
                        cx.table, cx.interns, rc_ty,
                    );
                    jsast::member(rc_ref_expr, field)
                };
                return Ok(Some(jsast::member(carrier, ptr::META)));
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

/// Conservative check mirroring `analysis::str_provenance::region::ty_may_carry_str`: returns
/// `true` if `ty` may transitively carry a shared `&str` (or opaque `dyn` / `fn` pointer).
fn ty_may_carry_str(table: &TypeTable, ty: TypeId) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        let peeled = table.peeled(cur);
        if !seen.insert(peeled) {
            continue;
        }
        let Some(desc) = table.get(peeled) else {
            return true;
        };
        if value::is_const_str_ptr(table, peeled) {
            return true;
        }
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::FnPtr { .. } | TypeKind::Foreign(_) => {
                return true;
            }
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                stack.push(*pointee);
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push(*element);
            }
            TypeKind::Adt { args, kind, .. } => {
                if desc.candidate() != RepresentationCandidate::String {
                    stack.extend(args.iter().copied());
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            stack.extend(fields.iter().map(|f| f.ty));
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                stack.extend(v.fields.iter().map(|f| f.ty));
                            }
                        }
                        AdtKind::Opaque => return true,
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef, ValueId};
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, DefinitionId, FnBody, GlobalReference, ItemId,
        Signature,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::LowerInput;
    use crate::opts::Profile;

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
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
                is_indirect: false,
                needs_clone: false,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: match int {
                    Some(i) => mires_object::jir::types::JsShape::Int(i),
                    None => mires_object::jir::types::JsShape::Plain,
                },
                is_freeze: false,
            },
        }
    }

    fn type_id_const(target: TypeId, words: [u32; 4]) -> ConstTree {
        ConstTree::Aggregate(vec![ConstTree::Aggregate(
            words
                .into_iter()
                .map(|w| ConstTree::Global {
                    target: GlobalReference::Type(target),
                    offset: u64::from(w),
                })
                .collect(),
        )])
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers dynamic-vs-const, dynamic-vs-dynamic, const-vs-const TypeId equality lowering and Node provenance parity"
    )]
    fn type_id_eq_lowers_directly_without_bigint_and_executes_in_node() {
        let mut interns = Interns::new();
        let eq_name = interns.intern_str("type_id_eq");
        let data_key = interns.intern_str("data");
        let tid_name = interns.intern_str("TypeId");

        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let raw_unit = TypeId(4);
        let ptr_arr = TypeId(5);
        let type_id_ty = TypeId(6);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut raw_d = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: unit,
                mutable: false,
            },
            4,
        );
        raw_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(raw_d);

        let mut arr_d = mk_desc(
            5,
            TypeKind::Array {
                element: raw_unit,
                length: 4,
            },
            16,
        );
        arr_d.js.is_indirect = true;
        arr_d.js.needs_clone = true;
        interns.types.insert(arr_d);

        let mut tid_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: tid_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(data_key),
                        ty: ptr_arr,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
        );
        tid_d.js.is_indirect = true;
        tid_d.js.needs_clone = true;
        interns.types.insert(tid_d);

        let lower = |fn_name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let _plans_1 = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::RawByteDerefs,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &_plans_1,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let target_words = [0x144b_08f1u32, 0x85a8_9e43, 0xb401_5888, 0x79f1_9461];

        // 1. Dynamic `TypeId` vs constant `TypeId::of::<u32>()`.
        let f_const = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 901,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![type_id_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: type_id_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: type_id_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: bool_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Const(type_id_const(u32_ty, target_words)),
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: eq_name,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        let js_const = lower("tid_is_u32", &f_const);
        assert!(
            !js_const.contains("BigInt") && js_const.contains("340461809"),
            "expected direct u32 word comparison without BigInt:\n{js_const}"
        );

        // 2. Dynamic vs dynamic `TypeId`.
        let f_dyn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 902,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![type_id_ty, type_id_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: type_id_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: type_id_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: bool_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: eq_name,
                        types: Vec::new(),
                        fallback: None,
                        args: vec![ValueId(0), ValueId(1)],
                        track_caller: CallerLocation::None,
                    },
                }],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        let js_dyn = lower("tid_eq_dyn", &f_dyn);
        assert!(
            !js_dyn.contains("BigInt") && js_dyn.contains(".data"),
            "expected direct 4-word comparison without BigInt:\n{js_dyn}"
        );

        // 3. Constant vs constant folds straight to boolean literal.
        let f_cc = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 903,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: bool_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: type_id_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: type_id_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: bool_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(0)),
                        origin: OriginId(0),
                        kind: OpKind::Const(type_id_const(u32_ty, target_words)),
                    },
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Const(type_id_const(u32_ty, target_words)),
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: eq_name,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        let js_cc = lower("tid_eq_const", &f_cc);
        assert!(
            js_cc.contains("return true;"),
            "expected constant TypeId equality fold:\n{js_cc}"
        );

        let script = format!(
            "{shim}\n{js_const}\n{js_dyn}\n{js_cc}\n\
             const u32Tid = {{ data: [340461809, 2242420291, 3019987080, 2045875297] }};\n\
             const other0 = {{ data: [340461808, 2242420291, 3019987080, 2045875297] }};\n\
             const other3 = {{ data: [340461809, 2242420291, 3019987080, 2045875298] }};\n\
             if (!tid_is_u32(u32Tid)) throw new Error('match failed');\n\
             if (tid_is_u32(other0) || tid_is_u32(other3)) throw new Error('mismatch failed');\n\
             if (!tid_eq_dyn(u32Tid, {{ data: [...u32Tid.data] }})) throw new Error('dyn match');\n\
             if (tid_eq_dyn(u32Tid, other0) || tid_eq_dyn(u32Tid, other3)) throw new Error('dyn mismatch');\n\
             if (!tid_eq_const()) throw new Error('const match');\n\
             const buf = new Uint8Array(4);\n\
             const p1 = {{ $b: buf, $o: 0 }};\n\
             const p2 = {{ $b: buf, $o: 0 }};\n\
             const addr = __rt.addr(p1, 1) >>> 0;\n\
             if (!tid_eq_dyn({{ data: [p1, 1, 2, 3] }}, {{ data: [p2, 1, 2, 3] }})) throw new Error('ptr obj eq');\n\
             if (!tid_eq_dyn({{ data: [p1, 1, 2, 3] }}, {{ data: [addr, 1, 2, 3] }})) throw new Error('ptr vs int eq');\n\
             if (tid_eq_dyn({{ data: [p1, 1, 2, 3] }}, {{ data: [addr + 1, 1, 2, 3] }})) throw new Error('ptr vs int ne');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    fn build_pod_flat_mem_fixture() -> (
        mires_object::jir::interns::Interns,
        crate::plan::pod_flat::PodFlatPlan,
        mires_object::jir::StrId,
    ) {
        use std::collections::BTreeMap;

        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
            TypeDescriptor, TypeId, TypeKind,
        };

        use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

        let mut interns = Interns::new();
        let k_p1 = interns.intern_str("parent1");
        let k_p2 = interns.intern_str("parent2");
        let n_small = interns.intern_str("SmallFlat");
        let n_large = interns.intern_str("LargeFlat");
        let raw_eq_name = interns.intern_str("raw_eq");

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let arr16_u8 = TypeId(4);
        let small_flat = TypeId(5);
        let large_flat = TypeId(6);
        let ref_small = TypeId(7);
        let mut_ptr_small = TypeId(8);
        let mut_ptr_large = TypeId(9);

        let mk_d = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        };
        interns
            .types
            .insert(mk_d(unit_ty, TypeKind::Tuple(Vec::new()), 0, false));
        interns
            .types
            .insert(mk_d(bool_ty, TypeKind::Bool, 1, false));
        let mut u8_d = mk_d(
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        );
        u8_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        u8_d.js.byte_element = true;
        interns.types.insert(u8_d);
        interns.types.insert(mk_d(
            arr16_u8,
            TypeKind::Array {
                element: u8_ty,
                length: 16,
            },
            16,
            true,
        ));
        interns.types.insert(mk_d(
            small_flat,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_small,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_p1),
                            ty: u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_p2),
                            ty: u8_ty,
                            offset: 1,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            2,
            true,
        ));
        interns.types.insert(mk_d(
            large_flat,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_large,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(k_p1),
                        ty: arr16_u8,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
            true,
        ));
        let mut ref_s = mk_d(
            ref_small,
            TypeKind::Reference {
                pointee: small_flat,
                mutable: false,
            },
            4,
            false,
        );
        ref_s.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(ref_s);
        let mut raw_s = mk_d(
            mut_ptr_small,
            TypeKind::RawPointer {
                pointee: small_flat,
                mutable: true,
            },
            4,
            false,
        );
        raw_s.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_s);
        let mut raw_l = mk_d(
            mut_ptr_large,
            TypeKind::RawPointer {
                pointee: large_flat,
                mutable: true,
            },
            4,
            false,
        );
        raw_l.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_l);

        let mut layouts = BTreeMap::new();
        layouts.insert(
            small_flat,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 2,
                depth: 1,
                fields: vec![
                    PodFlatFieldKind::ByteLeaf { offset: 0 },
                    PodFlatFieldKind::ByteLeaf { offset: 1 },
                ],
                nested_pod_flat: Vec::new(),
            },
        );
        layouts.insert(
            large_flat,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 16,
                depth: 2,
                fields: vec![PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 16,
                    ty: arr16_u8,
                }],
                nested_pod_flat: Vec::new(),
            },
        );
        (interns, PodFlatPlan::from_layouts(layouts), raw_eq_name)
    }

    #[test]
    fn pod_flat_bare_swap_and_raw_eq_operate_on_flat_bytes_not_struct_props() {
        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, Root, ValueDef};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::TypeId;
        use mires_object::opts::{OptimizerConfig, Opts};

        use super::{bare_swap_access_for, try_lower_bare_swap, BareSwapAccess};
        use crate::lower::js::{host, JsCx};
        use crate::lower::plan::Plan;

        let (interns, pf, raw_eq_name) = build_pod_flat_mem_fixture();
        let bool_ty = TypeId(2);
        let small_flat = TypeId(5);
        let large_flat = TypeId(6);
        let ref_small = TypeId(7);
        let mut_ptr_small = TypeId(8);
        let mut_ptr_large = TypeId(9);

        let mk_val = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mut values = IndexVec::new();
        let v_s0 = values.push(mk_val(small_flat));
        let v_s1 = values.push(mk_val(small_flat));
        let v_l0 = values.push(mk_val(large_flat));
        let v_l1 = values.push(mk_val(large_flat));
        let v_r0 = values.push(mk_val(ref_small));
        let v_r1 = values.push(mk_val(ref_small));
        let v_ps0 = values.push(mk_val(mut_ptr_small));
        let v_ps1 = values.push(mk_val(mut_ptr_small));
        let v_pl0 = values.push(mk_val(mut_ptr_large));
        let v_pl1 = values.push(mk_val(mut_ptr_large));
        let v_eq = values.push(mk_val(bool_ty));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![
                    small_flat, small_flat, large_flat, large_flat, ref_small, ref_small,
                ],
                result: bool_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values,
            blocks: IndexVec::from(vec![RBlock {
                params: vec![v_s0, v_s1, v_l0, v_l1, v_r0, v_r1],
                plain_ops: vec![
                    Op {
                        result: Some(v_ps0),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(v_s0),
                            path: Vec::new(),
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(v_ps1),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(v_s1),
                            path: Vec::new(),
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(v_pl0),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(v_l0),
                            path: Vec::new(),
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(v_pl1),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(v_l1),
                            path: Vec::new(),
                            mutable: true,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let mut plan = Plan::default();
        plan.names.insert(v_s0, "s0".to_owned());
        plan.names.insert(v_s1, "s1".to_owned());
        plan.names.insert(v_l0, "l0".to_owned());
        plan.names.insert(v_l1, "l1".to_owned());
        plan.names.insert(v_r0, "r0".to_owned());
        plan.names.insert(v_r1, "r1".to_owned());
        plan.names.insert(v_ps0, "ps0".to_owned());
        plan.names.insert(v_ps1, "ps1".to_owned());
        plan.names.insert(v_pl0, "pl0".to_owned());
        plan.names.insert(v_pl1, "pl1".to_owned());
        let opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let summary = ItemSummary::synthetic_available(JsName::from("pf_mem"), None);
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: host::EMPTY_ITEMS,
            pod_flat: Some(&pf),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // 1. `bare_swap_access_for` selects `FlatBytes`, never `Props(["parent1", ...])`.
        assert!(matches!(
            bare_swap_access_for(&cx, small_flat),
            Some(BareSwapAccess::FlatBytes(2))
        ));
        assert!(matches!(
            bare_swap_access_for(&cx, large_flat),
            Some(BareSwapAccess::FlatBytes(16))
        ));

        // 2. Small (<=8B) bare swap unrolls elementwise; large (>8B) uses ArrayBuffer.isView + slice/set + loop fallback.
        let small_stmts = try_lower_bare_swap(&mut cx, small_flat, &[v_ps0, v_ps1])
            .unwrap()
            .expect("small bare swap");
        let small_js = jsast::stmt_to_string(&jsast::Stmt::Block(small_stmts));
        assert!(
            small_js.contains("s0[0]")
                && small_js.contains("s1[1]")
                && !small_js.contains("parent1"),
            "small PodFlat swap must swap indices without struct property access:\n{small_js}"
        );

        let large_stmts = try_lower_bare_swap(&mut cx, large_flat, &[v_pl0, v_pl1])
            .unwrap()
            .expect("large bare swap");
        let large_js = jsast::stmt_to_string(&jsast::Stmt::Block(large_stmts));
        assert!(
            large_js.contains("ArrayBuffer.isView(l0)")
                && large_js.contains("l0.slice()")
                && large_js.contains("l0.set(l1)")
                && large_js.contains("while (")
                && !large_js.contains("parent1"),
            "large PodFlat swap must use TypedArray slice/set + loop fallback:\n{large_js}"
        );

        // 3. `raw_eq` on PodFlat emits `.every(($e, $i) => $e === ...[$i])`.
        let eq_op = Op {
            result: Some(v_eq),
            origin: OriginId(0),
            kind: OpKind::Intrinsic {
                name: raw_eq_name,
                types: vec![small_flat],
                fallback: None,
                args: vec![v_r0, v_r1],
                track_caller: CallerLocation::None,
            },
        };
        let eq_call = super::super::lower(
            &mut cx,
            &eq_op,
            raw_eq_name,
            &[small_flat],
            None,
            &[v_r0, v_r1],
            CallerLocation::None,
        )
        .unwrap();
        let eq_js = match eq_call {
            crate::lower::js::call::Lowered::Value(_, e) => jsast::expr_to_string(&e),
            _ => panic!("expected Lowered::Value from raw_eq"),
        };
        assert!(
            eq_js.contains("r0.every(($e, $i) => $e === ") && !eq_js.contains("parent1"),
            "PodFlat raw_eq must use .every without struct props: {eq_js}"
        );
    }

    #[test]
    fn flat_fields_bare_swap_swaps_flattened_leaf_props_in_node() {
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, Root, ValueDef};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, FloatWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::opts::{OptimizerConfig, Opts};

        use super::{bare_swap_access_for, try_lower_bare_swap, BareSwapAccess};
        use crate::lower::js::{host, JsCx};
        use crate::lower::plan::Plan;
        use crate::plan::flat_fields::{
            FlatArrayLayout, FlatFieldsEntry, FlatFieldsPlan, FlatLeafKind, FlatStructField,
            FlatStructLayout,
        };

        let mut interns = Interns::default();
        let f64_ty = TypeId(1);
        let arr2_ty = TypeId(2);
        let aabb_ty = TypeId(3);
        let mut_ptr_aabb = TypeId(4);
        let mut_ptr_arr2 = TypeId(5);
        let s_lower = interns.intern_str("lower");
        let s_upper = interns.intern_str("upper");
        let s_aabb = interns.intern_str("AABB");

        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: arr2_ty,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(arr2_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: aabb_ty,
            name: Some(s_aabb),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 11,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_aabb,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_lower),
                            ty: arr2_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_upper),
                            ty: arr2_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(aabb_ty)
            },
        });
        for (pid, pt) in [(mut_ptr_aabb, aabb_ty), (mut_ptr_arr2, arr2_ty)] {
            let mut js = JsFacts::plain(pid);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: pid,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: pt,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js,
            });
        }

        let mut entries = BTreeMap::new();
        entries.insert(
            arr2_ty,
            FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
                len: 2,
                elem_ty: f64_ty,
                elem_kind: FlatLeafKind::DirectScalar,
                keys: vec!["_0".to_owned(), "_1".to_owned()],
            }),
        );
        entries.insert(
            aabb_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::FlatArray {
                        prefix: "lower".to_owned(),
                        array_ty: arr2_ty,
                        len: 2,
                        elem_ty: f64_ty,
                        elem_kind: FlatLeafKind::DirectScalar,
                        keys: vec!["lower$0".to_owned(), "lower$1".to_owned()],
                    },
                    FlatStructField::FlatArray {
                        prefix: "upper".to_owned(),
                        array_ty: arr2_ty,
                        len: 2,
                        elem_ty: f64_ty,
                        elem_kind: FlatLeafKind::DirectScalar,
                        keys: vec!["upper$0".to_owned(), "upper$1".to_owned()],
                    },
                ],
                total_js_keys: 4,
            }),
        );
        let ff_plan = FlatFieldsPlan::from_entries(entries);

        let mk_val = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mut values = IndexVec::new();
        let v_a0 = values.push(mk_val(aabb_ty));
        let v_a1 = values.push(mk_val(aabb_ty));
        let v_p0 = values.push(mk_val(mut_ptr_aabb));
        let v_p1 = values.push(mk_val(mut_ptr_aabb));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 11,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![aabb_ty, aabb_ty],
                result: f64_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values,
            blocks: IndexVec::from(vec![RBlock {
                params: vec![v_a0, v_a1],
                plain_ops: vec![
                    Op {
                        result: Some(v_p0),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(v_a0),
                            path: Vec::new(),
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(v_p1),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(v_a1),
                            path: Vec::new(),
                            mutable: true,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let mut plan = Plan::default();
        plan.names.insert(v_a0, "a0".to_owned());
        plan.names.insert(v_a1, "a1".to_owned());
        plan.names.insert(v_p0, "p0".to_owned());
        plan.names.insert(v_p1, "p1".to_owned());
        let opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let summary = ItemSummary::synthetic_available(JsName::from("ff_swap"), None);
        let wp = crate::lower::WholeProgramPlans {
            items: host::EMPTY_ITEMS,
            flat_fields: Some(&ff_plan),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &wp,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        assert!(matches!(
            bare_swap_access_for(&cx, arr2_ty),
            Some(BareSwapAccess::Props(ref ks)) if ks.len() == 2 && ks[0].as_str() == "_0" && ks[1].as_str() == "_1"
        ));
        assert!(matches!(
            bare_swap_access_for(&cx, aabb_ty),
            Some(BareSwapAccess::Props(ref ks))
                if ks.iter().map(jsast::PropName::as_str).collect::<Vec<_>>()
                    == ["lower$0", "lower$1", "upper$0", "upper$1"]
        ));

        let swap_stmts = try_lower_bare_swap(&mut cx, aabb_ty, &[v_p0, v_p1])
            .unwrap()
            .expect("FlatFields bare swap must inline leaf props");
        let swap_js = jsast::stmt_to_string(&jsast::Stmt::Block(swap_stmts));
        assert!(
            swap_js.contains("a0.lower$0")
                && swap_js.contains("a1.upper$1")
                && !swap_js.contains("a0.lower;"),
            "FlatFields bare swap must swap flattened leaf keys:\n{swap_js}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             const a0 = {{ lower$0: 1, lower$1: 2, upper$0: 3, upper$1: 4 }};\n\
             const a1 = {{ lower$0: 5, lower$1: 6, upper$0: 7, upper$1: 8 }};\n\
             {swap_js}\n\
             assert.deepStrictEqual(a0, {{ lower$0: 5, lower$1: 6, upper$0: 7, upper$1: 8 }});\n\
             assert.deepStrictEqual(a1, {{ lower$0: 1, lower$1: 2, upper$0: 3, upper$1: 4 }});\n"
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node executable must be available");
        assert!(
            output.status.success(),
            "Node execution failed:\n{script}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end positive and fail-closed test matrix for scalar compare_bytes equality"
    )]
    fn scalar_compare_bytes_eq_elides_scale_and_compare_bytes_and_fails_closed() {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RBlockId, RTerm, ValueDef};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody,
            ItemId, Signature, UnaryOp,
        };
        use mires_object::jir::types::{
            FloatWidth, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
            TypeId, TypeKind,
        };
        use mires_object::opts::{OptimizerConfig, Opts, Profile};

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::{HeapPlan, TypedHeapMode};
        use crate::lower::js::{host, unsize, JsCx};
        use crate::lower::{LowerInput, StrWireRepr};

        let mut interns = Interns::new();
        let cmp_name = interns.intern_str("compare_bytes");

        let mk_scalar =
            |id: u128, kind: TypeKind, size: u64, int: Option<IntFacts>| TypeDescriptor {
                id: TypeId(id),
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: TypeId(id),
                    byte_element: size == 1,
                    shape: match int {
                        Some(i) => mires_object::jir::types::JsShape::Int(i),
                        None => mires_object::jir::types::JsShape::Plain,
                    },
                    is_freeze: false,
                },
            };
        let mk_slice = |id: u128, elem: TypeId| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: TypeKind::Slice(elem),
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        };
        let mk_ptr = |id: u128, pointee: TypeId, raw: bool, form: PointerForm| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: if raw {
                TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                }
            } else {
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                }
            },
            layout: LayoutFacts::sized(
                if form == PointerForm::FatSlice { 8 } else { 4 },
                NonZeroU64::new(4).unwrap(),
            ),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(form),
                is_freeze: false,
            },
        };

        let u32_ty = TypeId(1);
        let i32_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let i8_ty = TypeId(4);
        let bool_ty = TypeId(5);
        let char_ty = TypeId(6);
        let f32_ty = TypeId(7);
        let slice_i32 = TypeId(10);
        let ref_slice_i32 = TypeId(11);
        let ptr_u8 = TypeId(12);
        let slice_u8 = TypeId(13);
        let ref_slice_u8 = TypeId(14);
        let slice_bool = TypeId(15);
        let ref_slice_bool = TypeId(16);
        let slice_char = TypeId(17);
        let ref_slice_char = TypeId(18);
        let slice_f32 = TypeId(19);
        let ref_slice_f32 = TypeId(20);
        let slice_i8 = TypeId(21);
        let ref_slice_i8 = TypeId(22);
        let ptr_i32 = TypeId(23);

        for d in [
            mk_scalar(
                u32_ty.0,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
            mk_scalar(
                i32_ty.0,
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                4,
                Some(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
            ),
            mk_scalar(
                u8_ty.0,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
            ),
            mk_scalar(
                i8_ty.0,
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W8,
                },
                1,
                Some(IntFacts {
                    signed: true,
                    width: IntWidth::W8,
                }),
            ),
            mk_scalar(bool_ty.0, TypeKind::Bool, 1, None),
            mk_scalar(char_ty.0, TypeKind::Char, 4, None),
            mk_scalar(f32_ty.0, TypeKind::Float(FloatWidth::F32), 4, None),
            mk_slice(slice_i32.0, i32_ty),
            mk_ptr(ref_slice_i32.0, slice_i32, false, PointerForm::FatSlice),
            mk_ptr(ptr_u8.0, u8_ty, true, PointerForm::Slot),
            mk_slice(slice_u8.0, u8_ty),
            mk_ptr(ref_slice_u8.0, slice_u8, false, PointerForm::FatSlice),
            mk_slice(slice_bool.0, bool_ty),
            mk_ptr(ref_slice_bool.0, slice_bool, false, PointerForm::FatSlice),
            mk_slice(slice_char.0, char_ty),
            mk_ptr(ref_slice_char.0, slice_char, false, PointerForm::FatSlice),
            mk_slice(slice_f32.0, f32_ty),
            mk_ptr(ref_slice_f32.0, slice_f32, false, PointerForm::FatSlice),
            mk_slice(slice_i8.0, i8_ty),
            mk_ptr(ref_slice_i8.0, slice_i8, false, PointerForm::FatSlice),
            mk_ptr(ptr_i32.0, i32_ty, true, PointerForm::Slot),
        ] {
            interns.types.insert(d);
        }

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
            result,
            origin: OriginId(0),
            kind,
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 501,
            },
            instantiation: 1,
        };

        let heap_unreg = HeapPlan::default()
            .with_typed_heap_mode(TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let opts_size = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSize));

        let lower_fn = |func: &Func, opts: &Opts, bv_plan: ByteViewPlan| -> String {
            let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, opts);
            let structured = crate::lower::structure::structure_raw(func, &plan, &interns.types)
                .expect("structure");
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = JsName::new("cmp_eq".to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let _plans_2 = crate::lower::WholeProgramPlans {
                items: host::EMPTY_ITEMS,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &unsize::EMPTY_VTABLES,
                byte_views: bv_plan,
                heap: &heap_unreg,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&body),
                table: &interns.types,
                interns: &interns,
                opts,
                summary: &summary,
                origins: None,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: StrWireRepr::default(),
                origin_object: None,
                plans: &_plans_2,
                ascii: None,
            };
            let lowered = crate::lower::js::function::lower_raw(
                &input,
                func,
                &plan,
                structured.region,
                crate::lower::LoweringPhase::SizeProbe,
            )
            .expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let build_slice_eq =
            |slice_ty: TypeId, stride: u64, cmp_op: BinaryOp, const_bytes: Option<u128>| -> Func {
                let mut values = vec![
                    vdef(slice_ty), // v0: a
                    vdef(slice_ty), // v1: b
                    vdef(ptr_u8),   // v2: a as *const u8
                    vdef(ptr_u8),   // v3: b as *const u8
                    vdef(u32_ty),   // v4: len / const bytes
                    vdef(u32_ty),   // v5: const stride (unused if const_bytes or stride==1)
                    vdef(u32_ty),   // v6: bytes
                    vdef(i32_ty),   // v7: cmp = compare_bytes(v2, v3, v6)
                    vdef(i32_ty),   // v8: const 0
                    vdef(bool_ty),  // v9: cmp == 0 (or < 0)
                ];
                let _ = &mut values;
                let mut ops = vec![
                    mk_op(
                        Some(ValueId(2)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: slice_ty,
                            to: ptr_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: slice_ty,
                            to: ptr_u8,
                        },
                    ),
                ];
                let byte_arg = if let Some(bytes) = const_bytes {
                    ops.push(mk_op(
                        Some(ValueId(6)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: bytes,
                            width: mires_object::jir::types::IntWidth::W32,
                        }),
                    ));
                    ValueId(6)
                } else if stride == 1 {
                    ops.push(mk_op(
                        Some(ValueId(4)),
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v: ValueId(0),
                            ty: slice_ty,
                        },
                    ));
                    ValueId(4)
                } else {
                    ops.push(mk_op(
                        Some(ValueId(4)),
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v: ValueId(0),
                            ty: slice_ty,
                        },
                    ));
                    ops.push(mk_op(
                        Some(ValueId(5)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(stride),
                            width: mires_object::jir::types::IntWidth::W32,
                        }),
                    ));
                    ops.push(mk_op(
                        Some(ValueId(6)),
                        OpKind::Binary {
                            op: BinaryOp::Mul,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: u32_ty,
                        },
                    ));
                    ValueId(6)
                };
                ops.push(mk_op(
                    Some(ValueId(7)),
                    OpKind::Intrinsic {
                        name: cmp_name,
                        types: Vec::new(),
                        fallback: None,
                        args: vec![ValueId(2), ValueId(3), byte_arg],
                        track_caller: CallerLocation::None,
                    },
                ));
                ops.push(mk_op(
                    Some(ValueId(8)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ));
                ops.push(mk_op(
                    Some(ValueId(9)),
                    OpKind::Binary {
                        op: cmp_op,
                        l: ValueId(7),
                        r: ValueId(8),
                        ty: i32_ty,
                    },
                ));
                Func {
                    item,
                    sig: Signature {
                        arguments: vec![slice_ty, slice_ty],
                        result: bool_ty,
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                    },
                    cells: IndexVec::new(),
                    values: IndexVec::from(values),
                    blocks: IndexVec::from(vec![RBlock {
                        params: vec![ValueId(0), ValueId(1)],
                        plain_ops: ops,
                        term: RTerm::Return(Some(ValueId(9))),
                    }]),
                }
            };

        // Positive 1: `&[i32]` under ReleaseSize -> zero `__rt.scale`, zero `__rt.compare_bytes`!
        let f_i32 = build_slice_eq(ref_slice_i32, 4, BinaryOp::Eq, None);
        let js_i32 = lower_fn(&f_i32, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            !js_i32.contains("__rt.scale") && !js_i32.contains("__rt.compare_bytes"),
            "i32 slice eq must eliminate __rt.scale and __rt.compare_bytes even under ReleaseSize:\n{js_i32}"
        );

        // Positive 2: `&[u8]` (S == 1) -> zero `__rt.compare_bytes`.
        let f_u8 = build_slice_eq(ref_slice_u8, 1, BinaryOp::Eq, None);
        let js_u8 = lower_fn(&f_u8, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            !js_u8.contains("__rt.compare_bytes") && !js_u8.contains("__rt.scale"),
            "u8 slice eq must eliminate __rt.compare_bytes:\n{js_u8}"
        );

        // Positive 3: `&[bool]` -> zero `__rt.scale`, zero `__rt.compare_bytes`.
        let f_bool = build_slice_eq(ref_slice_bool, 1, BinaryOp::Ne, None);
        let js_bool = lower_fn(&f_bool, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            !js_bool.contains("__rt.compare_bytes") && !js_bool.contains("__rt.scale"),
            "bool slice ne must eliminate __rt.compare_bytes:\n{js_bool}"
        );

        // Positive 4: `&[char]` with const byte count 8 (2 elements) -> zero `__rt.scale` / `compare_bytes`.
        let f_char = build_slice_eq(ref_slice_char, 4, BinaryOp::Eq, Some(8));
        let js_char = lower_fn(&f_char, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            !js_char.contains("__rt.compare_bytes") && !js_char.contains("__rt.scale"),
            "char slice const-len eq must eliminate __rt.scale and __rt.compare_bytes:\n{js_char}"
        );

        // Positive 5: raw `*const i32` with dynamic `Mul` (non-PtrMetadata) uses `>>> 2` wrap-safe shift.
        let f_raw_i32 = Func {
            item,
            sig: Signature {
                arguments: vec![ptr_i32, ptr_i32, u32_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(ptr_i32), // v0: a
                vdef(ptr_i32), // v1: b
                vdef(u32_ty),  // v2: len
                vdef(ptr_u8),  // v3: a as *const u8
                vdef(ptr_u8),  // v4: b as *const u8
                vdef(u32_ty),  // v5: const 4
                vdef(u32_ty),  // v6: len * 4
                vdef(i32_ty),  // v7: compare_bytes
                vdef(i32_ty),  // v8: const 0
                vdef(bool_ty), // v9: cmp == 0
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: ptr_i32,
                            to: ptr_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: ptr_i32,
                            to: ptr_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 4,
                            width: mires_object::jir::types::IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Binary {
                            op: BinaryOp::Mul,
                            l: ValueId(2),
                            r: ValueId(5),
                            ty: u32_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::Intrinsic {
                            name: cmp_name,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(3), ValueId(4), ValueId(6)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(ValueId(8)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: mires_object::jir::types::IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(9)),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(7),
                            r: ValueId(8),
                            ty: i32_ty,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(9))),
            }]),
        };
        let js_raw_i32 = lower_fn(&f_raw_i32, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            !js_raw_i32.contains("__rt.scale") && !js_raw_i32.contains("__rt.compare_bytes"),
            "raw i32 ptr eq must eliminate __rt.scale and __rt.compare_bytes:\n{js_raw_i32}"
        );

        // Execute lowered `i32` slice & raw-ptr equality in Node to verify len===0 dangling safety,
        // len===1 string field-key safety, multi-element equality, and u32 Mul wrapping safety.
        if let Ok(output) = std::process::Command::new("node")
            .arg("-e")
            .arg(format!(
                "{js_i32}\n\
                 const f_raw = (function() {{ {js_raw_i32}; return cmp_eq; }})();\n\
                 if (cmp_eq({{ $b: null, $o: 0, $l: 0 }}, {{ $b: null, $o: 0, $l: 0 }}) !== true) throw new Error('empty');\n\
                 if (cmp_eq({{ $b: new Int32Array([1, 2, 3]), $o: 0, $l: 3 }}, {{ $b: [1, 2, 3], $o: 0, $l: 3 }}) !== true) throw new Error('eq3');\n\
                 if (cmp_eq({{ $b: new Int32Array([1, 2, 3]), $o: 0, $l: 3 }}, {{ $b: [1, 2, 4], $o: 0, $l: 3 }}) !== false) throw new Error('ne3');\n\
                 if (cmp_eq({{ $b: {{ x: 42 }}, $o: 'x', $l: 1 }}, {{ $b: {{ y: 42 }}, $o: 'y', $l: 1 }}) !== true) throw new Error('field_eq1');\n\
                 if (cmp_eq({{ $b: {{ x: 42 }}, $o: 'x', $l: 1 }}, {{ $b: {{ y: 99 }}, $o: 'y', $l: 1 }}) !== false) throw new Error('field_ne1');\n\
                 if (f_raw({{ $b: null, $o: 0 }}, {{ $b: null, $o: 0 }}, 0x40000000) !== true) throw new Error('wrap0');\n"
            ))
            .output()
        {
            assert!(
                output.status.success(),
                "Node verification failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        // Negative 1: `f32` MUST fail closed (`-0.0 === +0.0`, `NaN !== NaN`).
        let f_f32 = build_slice_eq(ref_slice_f32, 4, BinaryOp::Eq, None);
        let js_f32 = lower_fn(&f_f32, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            js_f32.contains("__rt.compare_bytes"),
            "f32 compare_bytes MUST fail closed:\n{js_f32}"
        );

        // Negative 2: ordering comparison (`cmp < 0`) MUST fail closed.
        let f_ord = build_slice_eq(ref_slice_i32, 4, BinaryOp::Lt, None);
        let js_ord = lower_fn(&f_ord, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            js_ord.contains("__rt.compare_bytes") && js_ord.contains("__rt.scale"),
            "ordering compare_bytes (< 0) MUST fail closed:\n{js_ord}"
        );

        // Negative 3: `raw_byte_derefs == true` MUST fail closed.
        let js_raw_bv = lower_fn(&f_i32, &opts_size, ByteViewPlan::RawByteDerefs);
        assert!(
            js_raw_bv.contains("__rt.compare_bytes") && js_raw_bv.contains("__rt.scale"),
            "raw_byte_derefs == true MUST fail closed:\n{js_raw_bv}"
        );

        // Negative 4: unaligned byte count (6 bytes for i32) MUST fail closed.
        let f_unaligned = build_slice_eq(ref_slice_i32, 4, BinaryOp::Eq, Some(6));
        let js_unaligned = lower_fn(&f_unaligned, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            js_unaligned.contains("__rt.compare_bytes"),
            "unaligned byte count MUST fail closed:\n{js_unaligned}"
        );

        // Negative 5: mismatched element types (`&[i8]` vs `&[u8]`) MUST fail closed.
        let mut f_mismatch = build_slice_eq(ref_slice_i8, 1, BinaryOp::Eq, None);
        f_mismatch.sig.arguments[1] = ref_slice_u8;
        f_mismatch.values[ValueId(1)].ty = ref_slice_u8;
        if let OpKind::Cast { from, .. } = &mut f_mismatch.blocks[RBlockId(0)].plain_ops[1].kind {
            *from = ref_slice_u8;
        }
        let js_mismatch = lower_fn(&f_mismatch, &opts_size, ByteViewPlan::ProxyFreeElideScalar);
        assert!(
            js_mismatch.contains("__rt.compare_bytes"),
            "mismatched i8 vs u8 slice compare_bytes MUST fail closed:\n{js_mismatch}"
        );

        // Sanity: `JsCx::with_heap` also refreshes `scalar_compare_eq` in test builders.
        let plan_i32 =
            crate::lower::fuse::plan_raw(&f_i32, None, &interns.types, &interns, &opts_size);
        let summary = ItemSummary::synthetic_available(JsName::new("cmp_eq".to_owned()), None);
        let _plans_2 = crate::lower::WholeProgramPlans {
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap_unreg,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_with_heap = JsCx::for_test(
            &f_i32,
            &plan_i32,
            &interns.types,
            &interns,
            &opts_size,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_2,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(cx_with_heap.is_skipped_ptr_to_int_decl(ValueId(2)));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds and runs a complete World-2 linear compare_bytes Node verification fixture"
    )]
    fn world2_linear_compare_bytes_word_scan_executes_in_node() {
        use crate::analysis::byte_views::ByteViewMode;
        use crate::analysis::heap::{HeapPlan, World2Mode};
        use crate::analysis::ptr_world::{analyze_ptr_world, PtrSkipContext, PtrWorldSolveConfig};
        use crate::item::LinkItem;
        use mires_jir_ssa::repr::RCallee;
        use mires_object::item::{AllocatorProvider, LinkJir, OptimizationInfo};
        use mires_object::jir::semantic::{BinaryOp, Body, BodySemantic, CallSemantic, FnBody};
        use mires_object::jir::types::JsShape;
        use mires_object::object::{ItemKind, ItemMap, Linkage};
        use mires_object::opts::{Opts, Profile};
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let mut interns = Interns::default();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let i32_ty = TypeId(3);
        let ptr_u8 = TypeId(4);
        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut p_desc = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            4,
        );
        p_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(p_desc);

        let s_alloc = interns.intern_str("__rust_alloc");
        let s_cmp = interns.intern_str("compare_bytes");
        let interns = Arc::new(interns);

        let f_id = ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 77,
            },
            instantiation: 1,
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
            result,
            kind,
            origin: OriginId(0),
        };
        // Allocates two over-aligned World-2 buffers, fills them from params (via offset), and compares.
        let func = Func {
            item: f_id,
            sig: Signature {
                arguments: vec![usize_ty, usize_ty, usize_ty],
                result: i32_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![
                vdef(usize_ty),
                vdef(usize_ty),
                vdef(usize_ty),
                vdef(usize_ty),
                vdef(usize_ty),
                vdef(ptr_u8),
                vdef(ptr_u8),
                vdef(ptr_u8),
                vdef(ptr_u8),
                vdef(i32_ty),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 32,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 99,
                                },
                                symbol: s_alloc,
                            },
                            args: vec![ValueId(3), ValueId(4)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 99,
                                },
                                symbol: s_alloc,
                            },
                            args: vec![ValueId(3), ValueId(4)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(5),
                            r: ValueId(0),
                            ty: ptr_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(8)),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(6),
                            r: ValueId(1),
                            ty: ptr_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(9)),
                        OpKind::Intrinsic {
                            name: s_cmp,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(7), ValueId(8), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(9))),
            }]),
        };

        let fname = JsName::from("w2_cmp_test");
        let fb = FnBody {
            item: f_id,
            signature: func.sig.clone(),
            semantic: BodySemantic::Ordinary,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
        };
        let summary = ItemSummary::synthetic_available(fname.clone(), Some(f_id));
        let item = LinkItem {
            name: fname.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "w2_cmp_test".to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Default,
            synthesized: None,
            jir: LinkJir::from_decoded(
                summary.clone(),
                Body::Function(fb),
                mires_object::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                Arc::clone(&interns),
            ),
        };
        let mut items = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        items.insert(fname.clone(), item);
        funcs.insert(fname.clone(), Ok(func.clone()));
        let reach: BTreeSet<JsName> = items.keys().cloned().collect();
        let ptr_plan = analyze_ptr_world(
            &items,
            &funcs,
            &reach,
            &BTreeSet::new(),
            &PtrSkipContext::baseline(),
            PtrWorldSolveConfig::from_modes(
                true,
                true,
                World2Mode::Off,
                ByteViewMode::RawByteDerefs,
                true,
                false,
            ),
        );
        let mut heap = HeapPlan::default();
        heap.set_ptr_world(ptr_plan);
        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let verified = func
            .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns)
            .expect("valid SSA");
        let item_index = crate::lower::js::host::ItemIndex::default();
        let drop_glue = crate::lower::js::host::DropGlueIndex::default();
        let vtables = crate::lower::js::unsize::VtableIndex::default();
        let plans = crate::lower::WholeProgramPlans {
            items: &item_index,
            drop_glue: &drop_glue,
            vtables: &vtables,
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &fname,
            summary: &summary,
            body: items[&fname].jir.body_ref().expect("body"),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower ok");
        let js = mires_jsast::jsast::stmt_to_string(&lowered.decl);
        assert!(
            js.contains("__rt._w2_u32[") && js.contains("__rt._w2_u8["),
            "World2Linear compare_bytes must emit aligned _w2_u32 word scan + _w2_u8 byte tail:\n{js}"
        );
        assert!(
            !js.contains("__rt.compare_bytes("),
            "World2Linear compare_bytes must not call __rt.compare_bytes:\n{js}"
        );

        let script = format!(
            "{shim}\n\
             const origAlloc = __rt.w2_alloc;\n\
             {js}\n\
             const pA = origAlloc(64, 32);\n\
             const pB = origAlloc(64, 32);\n\
             let idx = 0;\n\
             __rt.w2_alloc = () => (idx++ % 2 === 0 ? pA : pB);\n\
             __rt.write_bytes(pA, 0x33, 64);\n\
             __rt.write_bytes(pB, 0x33, 64);\n\
             if (w2_cmp_test(0, 0, 32) !== 0) throw new Error('equal aligned');\n\
             __rt.w2_store_i8((pB + 19) >>> 0, 0x35);\n\
             if (w2_cmp_test(0, 0, 20) >= 0) throw new Error('tail diff');\n\
             __rt.w2_store_i8((pA + 12) >>> 0, 0x80);\n\
             __rt.w2_store_i8((pB + 12) >>> 0, 0x7f);\n\
             if (w2_cmp_test(0, 0, 20) <= 0) throw new Error('unsigned high-bit diff');\n\
             if (w2_cmp_test(1, 1, 20) <= 0) throw new Error('unaligned diff');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let mut child = std::process::Command::new("node")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("node spawns");
        std::io::Write::write_all(
            child.stdin.as_mut().expect("piped stdin"),
            script.as_bytes(),
        )
        .expect("write node script");
        let output = child.wait_with_output().expect("node runs");
        assert!(
            output.status.success(),
            "Node execution failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end World2Linear lowering + Node execution for write_bytes, *mut [u8] -> *mut u8 cast, and [u8; 4] typed_swap/read/write"
    )]
    fn world2_linear_write_bytes_byte_slice_cast_and_byte_array_swap_execute_in_node() {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        use crate::analysis::byte_views::ByteViewMode;
        use crate::analysis::heap::{HeapPlan, World2Mode};
        use crate::analysis::ptr_world::{analyze_ptr_world, PtrSkipContext, PtrWorldSolveConfig};
        use crate::item::LinkItem;
        use mires_jir_ssa::repr::RCallee;
        use mires_object::item::{AllocatorProvider, LinkJir, OptimizationInfo};
        use mires_object::jir::semantic::{
            BinaryOp, Body, BodySemantic, CallSemantic, CastKind, FnBody,
        };
        use mires_object::jir::types::{DropKind, JsShape, LayoutShape};
        use mires_object::object::{ItemKind, ItemMap, Linkage};
        use mires_object::opts::{Opts, Profile};

        let mut interns = Interns::default();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let ptr_u8 = TypeId(3);
        let slice_u8 = TypeId(4);
        let ptr_slice_u8 = TypeId(5);
        let arr4_u8 = TypeId(6);
        let ptr_arr4_u8 = TypeId(7);

        interns.types.insert(mk_desc(
            u8_ty.0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            usize_ty.0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut p_u8_desc = mk_desc(
            ptr_u8.0,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            4,
        );
        p_u8_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(p_u8_desc);

        let mut slice_desc = mk_desc(slice_u8.0, TypeKind::Slice(u8_ty), 0);
        slice_desc.layout = LayoutFacts {
            shape: LayoutShape::Unsized {
                prefix_size: 0,
                align: std::num::NonZeroU64::new(1).unwrap(),
            },
            drop: DropKind::None,
        };
        slice_desc.js.is_indirect = true;
        interns.types.insert(slice_desc);

        let mut p_slice_desc = mk_desc(
            ptr_slice_u8.0,
            TypeKind::RawPointer {
                pointee: slice_u8,
                mutable: true,
            },
            8,
        );
        p_slice_desc.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(p_slice_desc);

        let mut arr4_desc = mk_desc(
            arr4_u8.0,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
        );
        arr4_desc.js.is_indirect = true;
        interns.types.insert(arr4_desc);

        let mut p_arr4_desc = mk_desc(
            ptr_arr4_u8.0,
            TypeKind::RawPointer {
                pointee: arr4_u8,
                mutable: true,
            },
            4,
        );
        p_arr4_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(p_arr4_desc);

        let s_alloc = interns.intern_str("__rust_alloc");
        let s_write_bytes = interns.intern_str("write_bytes");
        let s_typed_swap = interns.intern_str("typed_swap_nonoverlapping");
        let s_read = interns.intern_str("read_via_copy");
        let s_write = interns.intern_str("write_via_move");
        let interns = Arc::new(interns);

        let f_id = ItemId {
            definition: DefinitionId {
                crate_id: 42,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
            result,
            kind,
            origin: OriginId(0),
        };
        let mut values = IndexVec::new();
        for ty in [
            usize_ty,     // 0: fill_len
            u8_ty,        // 1: fill_byte
            usize_ty,     // 2: 16
            usize_ty,     // 3: 8
            ptr_u8,       // 4: alloc ptr
            ptr_slice_u8, // 5: SliceView *mut [u8]
            ptr_u8,       // 6: Cast *mut [u8] -> *mut u8
            usize_ty,     // 7: 4
            ptr_u8,       // 8: p + 4
            ptr_arr4_u8,  // 9: p as *mut [u8; 4]
            ptr_arr4_u8,  // 10: (p + 4) as *mut [u8; 4]
            arr4_u8,      // 11: read_via_copy(p)
            u8_ty,        // 12: 0xab
            u8_ty,        // 13: *p after swap
        ] {
            values.push(vdef(ty));
        }
        let func = Func {
            item: f_id,
            sig: Signature {
                arguments: vec![usize_ty, u8_ty],
                result: u8_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            values,
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(ValueId(2)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 16,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 99,
                                },
                                symbol: s_alloc,
                            },
                            args: vec![ValueId(2), ValueId(3)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::SliceView {
                            ptr: ValueId(4),
                            len: ValueId(2),
                        },
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(5),
                            from: ptr_slice_u8,
                            to: ptr_u8,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: s_write_bytes,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(6), ValueId(1), ValueId(0)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 4,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(8)),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(6),
                            r: ValueId(7),
                            ty: ptr_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(9)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(6),
                            from: ptr_u8,
                            to: ptr_arr4_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(10)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(8),
                            from: ptr_u8,
                            to: ptr_arr4_u8,
                        },
                    ),
                    mk_op(
                        Some(ValueId(11)),
                        OpKind::Intrinsic {
                            name: s_read,
                            types: vec![arr4_u8],
                            fallback: None,
                            args: vec![ValueId(9)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: s_write,
                            types: vec![arr4_u8],
                            fallback: None,
                            args: vec![ValueId(10), ValueId(11)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(ValueId(12)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0xab,
                            width: IntWidth::W8,
                        }),
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(8),
                            v: ValueId(12),
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: s_typed_swap,
                            types: vec![arr4_u8],
                            fallback: None,
                            args: vec![ValueId(9), ValueId(10)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(Some(ValueId(13)), OpKind::Deref(ValueId(6))),
                ],
                term: RTerm::Return(Some(ValueId(13))),
            }]),
        };

        let fname = JsName::from("w2_ops");
        let fb = FnBody {
            item: f_id,
            signature: func.sig.clone(),
            semantic: BodySemantic::Ordinary,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
        };
        let summary = ItemSummary::synthetic_available(fname.clone(), Some(f_id));
        let item = LinkItem {
            name: fname.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "w2_ops".to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Default,
            synthesized: None,
            jir: LinkJir::from_decoded(
                summary.clone(),
                Body::Function(fb),
                mires_object::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                Arc::clone(&interns),
            ),
        };
        let mut items = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        items.insert(fname.clone(), item);
        funcs.insert(fname.clone(), Ok(func.clone()));
        let reach: BTreeSet<JsName> = items.keys().cloned().collect();
        let ptr_plan = analyze_ptr_world(
            &items,
            &funcs,
            &reach,
            &BTreeSet::new(),
            &PtrSkipContext::baseline(),
            PtrWorldSolveConfig::from_modes(
                true,
                true,
                World2Mode::Active { all_raw: false },
                ByteViewMode::RawByteDerefs,
                true,
                false,
            ),
        );
        let mut heap = HeapPlan::default();
        heap.set_ptr_world(ptr_plan);
        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let verified = func
            .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns)
            .expect("valid SSA");
        let item_index = crate::lower::js::host::ItemIndex::default();
        let drop_glue = crate::lower::js::host::DropGlueIndex::default();
        let vtables = crate::lower::js::unsize::VtableIndex::default();
        let plans = crate::lower::WholeProgramPlans {
            items: &item_index,
            drop_glue: &drop_glue,
            vtables: &vtables,
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &fname,
            summary: &summary,
            body: items[&fname].jir.body_ref().expect("body"),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower ok");
        let js = mires_jsast::jsast::stmt_to_string(&lowered.decl);
        assert!(
            js.contains("__rt._w2_u8.fill(")
                && js.contains("__rt._w2_dv.getUint32(")
                && js.contains("__rt._w2_u8.slice(")
                && js.contains("__rt._w2_u8.set("),
            "World2Linear write_bytes + [u8; 4] swap/read/write must emit direct _w2_u8/_w2_dv ops:\n{js}"
        );
        assert!(
            !js.contains("__rt.write_bytes(")
                && !js.contains("__rt.read_array(")
                && !js.contains("__rt.write_array("),
            "World2Linear must not fall back to World-1 write_bytes/read_array/write_array:\n{js}"
        );

        let script = format!(
            "{shim}\n\
             {js}\n\
             if (w2_ops(16, 0x55) !== 0xab) throw new Error('expected swapped 0xab byte');\n\
             if (w2_ops(0, 0x77) !== 0xab) throw new Error('zero-count write_bytes must stay safe');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let mut child = std::process::Command::new("node")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("node spawns");
        std::io::Write::write_all(
            child.stdin.as_mut().expect("piped stdin"),
            script.as_bytes(),
        )
        .expect("write node script");
        let output = child.wait_with_output().expect("node runs");
        assert!(
            output.status.success(),
            "Node execution failed: {}\nJS:\n{js}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests closed-world numeric TypeId eq fast path and fail-closed checks for has_int_to_ptr, RawByteDerefs, and local Aggregate"
    )]
    fn type_id_eq_closed_world_numeric_elides_typeof_addr_and_fails_closed() {
        let mut interns = Interns::new();
        let eq_name = interns.intern_str("type_id_eq");
        let data_key = interns.intern_str("data");
        let tid_name = interns.intern_str("TypeId");

        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let raw_unit = TypeId(4);
        let ptr_arr = TypeId(5);
        let type_id_ty = TypeId(6);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1));
        let mut raw_d = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: unit,
                mutable: false,
            },
            4,
        );
        raw_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(raw_d);

        let mut arr_d = mk_desc(
            5,
            TypeKind::Array {
                element: raw_unit,
                length: 4,
            },
            16,
        );
        arr_d.js.is_indirect = true;
        arr_d.js.needs_clone = true;
        interns.types.insert(arr_d);

        let mut tid_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: tid_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(data_key),
                        ty: ptr_arr,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
        );
        tid_d.js.is_indirect = true;
        tid_d.js.needs_clone = true;
        interns.types.insert(tid_d);

        let lower_with = |fn_name: &str,
                          func: &Func,
                          byte_views: ByteViewPlan,
                          has_int_to_ptr: bool|
         -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                byte_views,
                has_int_to_ptr,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // 1. Dynamic `TypeId` vs `TypeId::of` const.
        let mut f_dyn_const = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![type_id_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::new(),
        };
        let p_a = f_dyn_const.values.push(ValueDef {
            ty: type_id_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_c = f_dyn_const.values.push(ValueDef {
            ty: type_id_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_res = f_dyn_const.values.push(ValueDef {
            ty: bool_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        f_dyn_const.blocks.push(RBlock {
            params: vec![p_a],
            plain_ops: vec![
                Op {
                    result: Some(v_c),
                    kind: OpKind::Const(type_id_const(bool_ty, [11, 22, 33, 44])),
                    origin: OriginId(0),
                },
                Op {
                    result: Some(v_res),
                    kind: OpKind::Intrinsic {
                        name: eq_name,
                        args: vec![p_a, v_c],
                        types: Vec::new(),
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
            ],
            term: RTerm::Return(Some(v_res)),
        });

        let js_fast = lower_with(
            "tid_fast",
            &f_dyn_const,
            ByteViewPlan::ProxyFreeElideScalar,
            false,
        );
        assert!(
            !js_fast.contains("typeof") && !js_fast.contains("__rt.addr"),
            "closed-world numeric TypeId eq must emit direct === without typeof/__rt.addr:\n{js_fast}"
        );
        assert!(
            js_fast.contains("=== 11") && js_fast.contains("=== 44"),
            "expected direct word comparison:\n{js_fast}"
        );

        // Fail closed on `has_int_to_ptr = true`.
        let js_int2ptr = lower_with(
            "tid_int2ptr",
            &f_dyn_const,
            ByteViewPlan::ProxyFreeElideScalar,
            true,
        );
        assert!(
            js_int2ptr.contains("typeof") && js_int2ptr.contains("__rt.addr"),
            "has_int_to_ptr=true MUST fail closed and keep typeof/__rt.addr fallback:\n{js_int2ptr}"
        );

        // Fail closed on `ByteViewPlan::RawByteDerefs`.
        let js_raw_bytes = lower_with(
            "tid_raw_bytes",
            &f_dyn_const,
            ByteViewPlan::RawByteDerefs,
            false,
        );
        assert!(
            js_raw_bytes.contains("typeof") && js_raw_bytes.contains("__rt.addr"),
            "RawByteDerefs MUST fail closed and keep typeof/__rt.addr fallback:\n{js_raw_bytes}"
        );

        // Fail closed on local `Transmute` producing a `TypeId` even when byte_views is clean.
        let mut f_transmute = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ptr_arr],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::new(),
        };
        let p_arr = f_transmute.values.push(ValueDef {
            ty: ptr_arr,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_tid = f_transmute.values.push(ValueDef {
            ty: type_id_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_c2 = f_transmute.values.push(ValueDef {
            ty: type_id_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_res2 = f_transmute.values.push(ValueDef {
            ty: bool_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        f_transmute.blocks.push(RBlock {
            params: vec![p_arr],
            plain_ops: vec![
                Op {
                    result: Some(v_tid),
                    kind: OpKind::Aggregate {
                        ty: type_id_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![p_arr],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(v_c2),
                    kind: OpKind::Const(type_id_const(bool_ty, [11, 22, 33, 44])),
                    origin: OriginId(0),
                },
                Op {
                    result: Some(v_res2),
                    kind: OpKind::Intrinsic {
                        name: eq_name,
                        args: vec![v_tid, v_c2],
                        types: Vec::new(),
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
            ],
            term: RTerm::Return(Some(v_res2)),
        });
        let js_agg = lower_with(
            "tid_agg",
            &f_transmute,
            ByteViewPlan::ProxyFreeElideScalar,
            false,
        );
        assert!(
            js_agg.contains("typeof") && js_agg.contains("__rt.addr"),
            "locally Aggregate-constructed TypeId MUST fail closed and keep typeof/__rt.addr:\n{js_agg}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests direct vtable identity lowering for type_id_eq(<dyn core::any::Any>::type_id(fat), TypeId::of::<T>()) and fail-closed checks"
    )]
    fn type_id_eq_dyn_any_lowers_to_vtable_identity_and_fails_closed() {
        const CORE_CRATE: u64 = 7;
        const SPOOF_CRATE: u64 = 99;
        const ANY_DEF: DefinitionId = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 100,
        };
        const SPOOF_ANY_DEF: DefinitionId = DefinitionId {
            crate_id: SPOOF_CRATE,
            local_hash: 100,
        };

        let mut interns = Interns::new();
        let eq_name = interns.intern_str("type_id_eq");
        let data_key = interns.intern_str("data");
        let tid_name = interns.intern_str("TypeId");
        let dyn_any_name = interns.intern_str("dyn core::any::Any + Send + Sync");
        let str_field_name = interns.intern_str("s");
        let has_str_name = interns.intern_str("HasStr");
        let transparent_name = interns.intern_str("TransparentU32");

        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let raw_unit = TypeId(4);
        let ptr_arr = TypeId(5);
        let type_id_ty = TypeId(6);
        let dyn_any_ty = TypeId(7);
        let ref_dyn_any_ty = TypeId(8);
        let dyn_spoof_ty = TypeId(9);
        let ref_dyn_spoof_ty = TypeId(10);
        let transparent_u32_ty = TypeId(11);
        let str_ty = TypeId(12);
        let ref_str_ty = TypeId(13);
        let has_str_ty = TypeId(14);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut raw_d = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: unit,
                mutable: false,
            },
            4,
        );
        raw_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(raw_d);

        let mut arr_d = mk_desc(
            5,
            TypeKind::Array {
                element: raw_unit,
                length: 4,
            },
            16,
        );
        arr_d.js.is_indirect = true;
        arr_d.js.needs_clone = true;
        interns.types.insert(arr_d);

        let mut tid_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: 42,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: tid_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(data_key),
                        ty: ptr_arr,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
        );
        tid_d.js.is_indirect = true;
        tid_d.js.needs_clone = true;
        interns.types.insert(tid_d);

        for (dyn_id, ref_id, def) in [(7u128, 8u128, ANY_DEF), (9u128, 10u128, SPOOF_ANY_DEF)] {
            let mut dyn_d = TypeDescriptor {
                id: TypeId(dyn_id),
                name: Some(dyn_any_name),
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def)),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                js: JsFacts::plain(TypeId(dyn_id)),
            };
            dyn_d.js.is_indirect = true;
            interns.types.insert(dyn_d);

            let mut ref_d = mk_desc(
                ref_id,
                TypeKind::Reference {
                    pointee: TypeId(dyn_id),
                    mutable: false,
                },
                8,
            );
            ref_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
            interns.types.insert(ref_d);
        }

        let mut transp_d = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: SPOOF_CRATE,
                    local_hash: 55,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Transparent,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: transparent_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        );
        transp_d.js.peeled = u32_ty;
        interns.types.insert(transp_d);

        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(str_ty),
        });
        let mut ref_str_d = mk_desc(
            13,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
        );
        ref_str_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(ref_str_d);
        interns.types.insert(mk_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: SPOOF_CRATE,
                    local_hash: 56,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: has_str_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(str_field_name),
                        ty: ref_str_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        ));

        let mk_fn = |recv_ty: TypeId,
                     ref_recv_ty: TypeId,
                     slot: u32,
                     const_tree: ConstTree,
                     const_first: bool|
         -> Func {
            let mut f = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: SPOOF_CRATE,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![ref_recv_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::new(),
                blocks: IndexVec::new(),
            };
            let p_fat = f.values.push(ValueDef {
                ty: ref_recv_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            let v_tid = f.values.push(ValueDef {
                ty: type_id_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            let v_c = f.values.push(ValueDef {
                ty: type_id_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            let v_res = f.values.push(ValueDef {
                ty: bool_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            let args = if const_first {
                vec![v_c, v_tid]
            } else {
                vec![v_tid, v_c]
            };
            f.blocks.push(RBlock {
                params: vec![p_fat],
                plain_ops: vec![
                    Op {
                        result: Some(v_tid),
                        kind: OpKind::Call {
                            callee: mires_jir_ssa::repr::RCallee::Virtual {
                                slot,
                                receiver: recv_ty,
                            },
                            args: vec![p_fat],
                            track_caller: CallerLocation::None,
                            semantic: mires_object::jir::semantic::CallSemantic::Ordinary,
                        },
                        origin: OriginId(0),
                    },
                    Op {
                        result: Some(v_c),
                        kind: OpKind::Const(const_tree),
                        origin: OriginId(0),
                    },
                    Op {
                        result: Some(v_res),
                        kind: OpKind::Intrinsic {
                            name: eq_name,
                            args,
                            types: Vec::new(),
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        origin: OriginId(0),
                    },
                ],
                term: RTerm::Return(Some(v_res)),
            });
            f
        };

        let mut base_items = host::ItemIndex::new();
        base_items.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: 50,
                },
                instantiation: 0,
            },
            host::ItemEntry {
                name: "core_tid_eq".to_owned(),
                params: Some(2),
                result: Some(bool_ty),
                arguments: vec![type_id_ty, type_id_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(mires_object::jir::semantic::StandardOperation::TypeIdEq),
            },
        );
        // Spoofed `is_core: true` item WITHOUT rustc-tagged `StandardOperation` must NOT authenticate `SPOOF_CRATE`.
        base_items.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: SPOOF_CRATE,
                    local_hash: 51,
                },
                instantiation: 0,
            },
            host::ItemEntry {
                name: "spoof_core_fn".to_owned(),
                params: Some(0),
                result: Some(bool_ty),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let mut base_vtables = unsize::VtableIndex::new();
        base_vtables.insert(
            (
                u32_ty,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ANY_DEF,
                )),
            ),
            "vt_u32_any".to_owned(),
        );
        base_vtables.insert(
            (
                u32_ty,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    SPOOF_ANY_DEF,
                )),
            ),
            "vt_u32_spoof".to_owned(),
        );
        base_vtables.insert(
            (
                has_str_ty,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ANY_DEF,
                )),
            ),
            "vt_has_str_any".to_owned(),
        );

        let lower_case = |fn_name: &str,
                          func: &Func,
                          vtables: &unsize::VtableIndex,
                          optimized: bool,
                          fat_str: bool,
                          has_int_to_ptr: bool,
                          byte_views: ByteViewPlan|
         -> (String, std::collections::BTreeSet<JsName>) {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = if optimized {
                crate::opts::Opts::default()
                    .with_optimizer(crate::opts::OptimizerConfig::on())
                    .with_profile(Some(Profile::ReleaseSpeed))
            } else {
                crate::opts::Opts::default()
            };
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None)
                .with_fat_str(fat_str);
            let plans = crate::lower::WholeProgramPlans {
                items: &base_items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables,
                heap: &heap,
                byte_views,
                has_int_to_ptr,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::from_fat(fat_str),
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            (jsast::stmt_to_string(&lowered.decl), lowered.refs)
        };

        // Positive 1: (dyn, const) and (const, dyn), even with `has_int_to_ptr = true` and `RawByteDerefs`.
        for (name, const_first) in [("pos_dyn_const", false), ("pos_const_dyn", true)] {
            let f = mk_fn(
                dyn_any_ty,
                ref_dyn_any_ty,
                3,
                type_id_const(u32_ty, [11, 22, 33, 44]),
                const_first,
            );
            let (js, refs) = lower_case(
                name,
                &f,
                &base_vtables,
                true,
                false,
                true,
                ByteViewPlan::RawByteDerefs,
            );
            assert!(
                js.contains(".$m === vt_u32_any"),
                "{name}: expected direct vtable identity check `.$m === vt_u32_any`:\n{js}"
            );
            assert!(
                !js.contains("=== 11") && !js.contains("=== 44"),
                "{name}: must not emit 4-word TypeId comparison:\n{js}"
            );
            assert!(
                refs.contains(&JsName::from("vt_u32_any")),
                "{name}: LoweredItem::refs must record vt_u32_any"
            );
        }

        // Positive 2: rustc 1.102+ word-0 provenance + trailing `ConstTree::Address` words.
        let addr_const = ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Type(u32_ty),
                offset: 11,
            },
            ConstTree::Address(22),
            ConstTree::Address(33),
            ConstTree::Address(44),
        ])]);
        let f_addr = mk_fn(dyn_any_ty, ref_dyn_any_ty, 3, addr_const, false);
        let (js_addr, _) = lower_case(
            "pos_rustc_102",
            &f_addr,
            &base_vtables,
            true,
            false,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            js_addr.contains(".$m === vt_u32_any"),
            "rustc 1.102+ word-0 provenance const must lower to vtable identity:\n{js_addr}"
        );

        // Fail-closed 1: unoptimized dev mode.
        let f_dev = mk_fn(
            dyn_any_ty,
            ref_dyn_any_ty,
            3,
            type_id_const(u32_ty, [11, 22, 33, 44]),
            false,
        );
        let (js_dev, _) = lower_case(
            "neg_dev",
            &f_dev,
            &base_vtables,
            false,
            false,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_dev.contains("vt_u32_any") && js_dev.contains("=== 11"),
            "unoptimized dev mode must fail closed:\n{js_dev}"
        );

        // Fail-closed 2: spoofed user `trait Any`.
        let f_spoof = mk_fn(
            dyn_spoof_ty,
            ref_dyn_spoof_ty,
            3,
            type_id_const(u32_ty, [11, 22, 33, 44]),
            false,
        );
        let (js_spoof, _) = lower_case(
            "neg_spoof",
            &f_spoof,
            &base_vtables,
            true,
            false,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_spoof.contains("vt_u32_spoof") && js_spoof.contains("=== 11"),
            "spoofed user trait Any must fail closed:\n{js_spoof}"
        );

        // Fail-closed 3: missing vtable in `plans.vtables` (never fold to `false`).
        let empty_vts = unsize::VtableIndex::new();
        let (js_missing, _) = lower_case(
            "neg_missing_vt",
            &f_dev,
            &empty_vts,
            true,
            false,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_missing.contains("vt_u32_any") && js_missing.contains("=== 11"),
            "missing vtable must fail closed to 4-word compare (never false):\n{js_missing}"
        );

        // Fail-closed 4: `#[repr(transparent)]` wrapper must not alias inner type's vtable.
        let f_transp = mk_fn(
            dyn_any_ty,
            ref_dyn_any_ty,
            3,
            type_id_const(transparent_u32_ty, [55, 66, 77, 88]),
            false,
        );
        let (js_transp, _) = lower_case(
            "neg_transparent",
            &f_transp,
            &base_vtables,
            true,
            false,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_transp.contains("vt_u32_any") && js_transp.contains("=== 55"),
            "repr(transparent) wrapper must NOT alias inner type's vtable:\n{js_transp}"
        );

        // Fail-closed 5: `fat_str = true` with `&str`-carrying concrete type (or `$fstr` vtable).
        let f_has_str = mk_fn(
            dyn_any_ty,
            ref_dyn_any_ty,
            3,
            type_id_const(has_str_ty, [1, 2, 3, 4]),
            false,
        );
        let (js_fat_str, _) = lower_case(
            "neg_fat_str",
            &f_has_str,
            &base_vtables,
            true,
            true,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_fat_str.contains("vt_has_str_any") && js_fat_str.contains("=== 1"),
            "fat_str with &str-carrying type must fail closed:\n{js_fat_str}"
        );
        let mut fstr_vt = unsize::VtableIndex::new();
        fstr_vt.insert(
            (
                u32_ty,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ANY_DEF,
                )),
            ),
            "vt_u32_any$fstr".to_owned(),
        );
        let (js_fstr_vt, _) = lower_case(
            "neg_fstr_suffix",
            &f_dev,
            &fstr_vt,
            true,
            false,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_fstr_vt.contains("vt_u32_any$fstr") && js_fstr_vt.contains("=== 11"),
            "$fstr-cloned vtable must fail closed:\n{js_fstr_vt}"
        );

        // Fail-closed 6: wrong vtable slot (`slot != 3`).
        let f_slot = mk_fn(
            dyn_any_ty,
            ref_dyn_any_ty,
            4,
            type_id_const(u32_ty, [11, 22, 33, 44]),
            false,
        );
        let (js_slot, _) = lower_case(
            "neg_wrong_slot",
            &f_slot,
            &base_vtables,
            true,
            false,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_slot.contains("vt_u32_any") && js_slot.contains("=== 11"),
            "non-slot-3 virtual call must fail closed:\n{js_slot}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers &Box<dyn Any>, Cell<Box<dyn Any>>, NativeRc<dyn Any>, and fail-closed side-effecting inline fat resolution"
    )]
    fn dyn_any_type_id_eq_resolves_box_and_native_rc_fat_and_fails_closed_on_inline_call() {
        use mires_jir_ssa::repr::{CellDef, CellId, Proj, RCallee, Root};
        use mires_object::jir::semantic::{CallSemantic, DirectItemRef, StandardOperation};
        use mires_object::jir::types::{
            AdtKind, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
            TransparentField,
        };

        const CORE_CRATE: u64 = 7;
        const ALLOC_CRATE: u64 = 8;
        const USER_CRATE: u64 = 99;
        const ANY_DEF: DefinitionId = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 1,
        };
        let mut interns = Interns::new();
        let tid_eq_name = interns.intern_str("type_id_eq");
        let dyn_any_name = interns.intern_str("dyn core::any::Any");
        let box_name = interns.intern_str("Box");
        let rc_name = interns.intern_str("Rc");
        let rc_deref_name = interns.intern_str("native_rc_deref");
        let side_effect_name = interns.intern_str("make_dyn_any");

        let bool_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let zst_ty = TypeId(3);
        let tid_lane_ptr_ty = TypeId(4);
        let tid_arr_ty = TypeId(5);
        let tid_ty = TypeId(6);
        let dyn_any_ty = TypeId(7);
        let ref_dyn_any_ty = TypeId(8);
        let raw_dyn_any_ty = TypeId(9);
        let box_dyn_any_ty = TypeId(10);
        let ref_box_dyn_any_ty = TypeId(11);
        let rc_dyn_any_ty = TypeId(12);
        let ref_rc_dyn_any_ty = TypeId(13);

        interns.types.insert(mk_desc(1, TypeKind::Bool, 1));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns
            .types
            .insert(mk_desc(3, TypeKind::Tuple(Vec::new()), 0));
        let mut lane_d = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: zst_ty,
                mutable: false,
            },
            4,
        );
        lane_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(lane_d);
        let mut arr_d = mk_desc(
            5,
            TypeKind::Array {
                element: tid_lane_ptr_ty,
                length: 4,
            },
            16,
        );
        arr_d.js.is_indirect = true;
        interns.types.insert(arr_d);
        let mut tid_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: tid_eq_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: tid_arr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            16,
        );
        tid_d.js.peeled = tid_arr_ty;
        tid_d.js.is_indirect = true;
        interns.types.insert(tid_d);

        let mut dyn_d = TypeDescriptor {
            id: dyn_any_ty,
            name: Some(dyn_any_name),
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ANY_DEF,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(dyn_any_ty),
        };
        dyn_d.js.is_indirect = true;
        interns.types.insert(dyn_d);

        let mut ref_dyn_d = mk_desc(
            8,
            TypeKind::Reference {
                pointee: dyn_any_ty,
                mutable: false,
            },
            8,
        );
        ref_dyn_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
        interns.types.insert(ref_dyn_d);

        let mut raw_dyn_d = mk_desc(
            9,
            TypeKind::RawPointer {
                pointee: dyn_any_ty,
                mutable: false,
            },
            8,
        );
        raw_dyn_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
        interns.types.insert(raw_dyn_d);

        let mut box_d = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 10,
                },
                args: vec![dyn_any_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: box_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_dyn_any_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            8,
        );
        box_d.js.peeled = raw_dyn_any_ty;
        box_d.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: raw_dyn_any_ty,
        });
        box_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
        interns.types.insert(box_d);

        let mut ref_box_d = mk_desc(
            11,
            TypeKind::Reference {
                pointee: box_dyn_any_ty,
                mutable: false,
            },
            4,
        );
        ref_box_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ref_box_d);

        let mut rc_d = mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 11,
                },
                args: vec![dyn_any_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rc_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_dyn_any_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            8,
        );
        rc_d.js.peeled = raw_dyn_any_ty;
        rc_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
        interns.types.insert(rc_d);

        let mut ref_rc_d = mk_desc(
            13,
            TypeKind::Reference {
                pointee: rc_dyn_any_ty,
                mutable: false,
            },
            4,
        );
        ref_rc_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ref_rc_d);

        let mut items = host::ItemIndex::new();
        items.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            host::ItemEntry {
                name: "core_str_eq".to_owned(),
                params: Some(2),
                result: Some(bool_ty),
                arguments: vec![u32_ty, u32_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::StrEq),
            },
        );
        let mut vtables = unsize::VtableIndex::new();
        vtables.insert(
            (
                u32_ty,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ANY_DEF,
                )),
            ),
            "vt_u32_any".to_owned(),
        );

        let tid_const = ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Type(u32_ty),
                offset: 11,
            },
            ConstTree::Address(22),
            ConstTree::Address(33),
            ConstTree::Address(44),
        ])]);
        let vdef = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let lower_case = |fn_name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None)
                .with_native_rc(true);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                has_int_to_ptr: false,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. `&Box<dyn Any>` -> `BorrowView([Deref, Deref])` (inlined single-use!) -> `p.$b[p.$o].$m === vt_u32_any`
        let f_ref_box = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 200,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_box_dyn_any_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![
                vdef(ref_box_dyn_any_ty),
                vdef(ref_dyn_any_ty),
                vdef(tid_ty),
                vdef(tid_ty),
                vdef(bool_ty),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: vec![Proj::Deref, Proj::Deref],
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 3,
                                receiver: dyn_any_ty,
                            },
                            args: vec![ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Const(tid_const.clone()),
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: tid_eq_name,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(2), ValueId(3)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        let js_ref_box = lower_case("pos_ref_box_dyn_any", &f_ref_box);
        assert!(
            js_ref_box.contains(".$m === vt_u32_any") && !js_ref_box.contains("=== 11"),
            "&Box<dyn Any> BorrowView([Deref, Deref]) must resolve to .$m === vt_u32_any:\n{js_ref_box}"
        );

        // 2. Local `Cell(Box<dyn Any>)` -> `BorrowView(Cell, [Deref])` -> `c.$m === vt_u32_any`
        let f_cell_box = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 201,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![box_dyn_any_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![
                vdef(box_dyn_any_ty),
                vdef(ref_dyn_any_ty),
                vdef(tid_ty),
                vdef(tid_ty),
                vdef(bool_ty),
            ]),
            cells: IndexVec::from(vec![CellDef {
                ty: box_dyn_any_ty,
                boxed: false,
                preserve_identity: false,
                origin: OriginId(0),
            }]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::CellAlloc(CellId(0)),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(0),
                        },
                    },
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 3,
                                receiver: dyn_any_ty,
                            },
                            args: vec![ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Const(tid_const.clone()),
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: tid_eq_name,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(2), ValueId(3)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        let js_cell_box = lower_case("pos_cell_box_dyn_any", &f_cell_box);
        assert!(
            js_cell_box.contains(".$m === vt_u32_any") && !js_cell_box.contains("=== 11"),
            "Cell(Box<dyn Any>) BorrowView([Deref]) must resolve to .$m === vt_u32_any:\n{js_cell_box}"
        );

        // 3. `&Rc<dyn Any>` -> `NativeRcDeref` -> reads carrier `.$m === vt_u32_any` cleanly!
        let f_rc_dyn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 202,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_rc_dyn_any_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![
                vdef(ref_rc_dyn_any_ty),
                vdef(ref_dyn_any_ty),
                vdef(tid_ty),
                vdef(tid_ty),
                vdef(bool_ty),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: ALLOC_CRATE,
                                        local_hash: 50,
                                    },
                                    instantiation: 0,
                                },
                                link_name: rc_deref_name,
                            },
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 3,
                                receiver: dyn_any_ty,
                            },
                            args: vec![ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Const(tid_const.clone()),
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: tid_eq_name,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(2), ValueId(3)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        let js_rc_dyn = lower_case("pos_rc_dyn_any", &f_rc_dyn);
        assert!(
            js_rc_dyn.contains(".$m === vt_u32_any") && !js_rc_dyn.contains("=== 11"),
            "&Rc<dyn Any> NativeRcDeref must resolve to .$m === vt_u32_any:\n{js_rc_dyn}"
        );

        // 4. Fail-closed negative: arbitrary side-effecting call producing `&dyn Any` that stays
        //    inline must NOT be re-evaluated (`make_dyn_any` must appear at most once).
        let f_side_effect = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 203,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: bool_ty,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(ref_dyn_any_ty),
                vdef(tid_ty),
                vdef(tid_ty),
                vdef(bool_ty),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(0)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: USER_CRATE,
                                        local_hash: 299,
                                    },
                                    instantiation: 0,
                                },
                                link_name: side_effect_name,
                            },
                            args: Vec::new(),
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 3,
                                receiver: dyn_any_ty,
                            },
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Const(tid_const),
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: tid_eq_name,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(1), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(3))),
            }]),
        };
        let js_side = lower_case("neg_inline_side_effect_call", &f_side_effect);
        assert_eq!(
            js_side.matches("make_dyn_any(").count(),
            1,
            "arbitrary call producing &dyn Any must NEVER be evaluated twice:\n{js_side}"
        );
        let _ = DirectItemRef {
            item: f_side_effect.item,
            link_name: side_effect_name,
        };
    }
}
