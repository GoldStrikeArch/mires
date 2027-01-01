//! Canonical fresh containers, uninitialized values, and zero-value synthesizers.

#[cfg(test)]
use std::collections::BTreeSet;

use mires_jsast::jsast::{self, Expr};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::classify::{can_omit_zst_struct_fields, key_name, kind};
use super::enum_repr::{
    enum_value, int_tag_shape, pad_uniform_int_tag_expr, typed_placeholder_expr,
    uniform_int_tag_pad_expr, zero_variant, IntTagShape, TAG, UNIFORM_INT_TAG_MAX_KEYS,
};
use super::integers::int_literal;
use super::FlatPlans;

fn soa_zero_cols_expr(layout: &crate::plan::soa_vec::SoaLayout, len: u64) -> Expr {
    let entries = layout
        .fields
        .iter()
        .map(|f| {
            let col = if len <= 32 {
                // Keep `PACKED_SMI_ELEMENTS` (avoid `new Array(len).fill(0)` which stays `HOLEY`).
                jsast::array((0..len).map(|_| jsast::num(0.0)).collect())
            } else {
                jsast::new(jsast::id(f.scalar.ta_ctor()), vec![jsast::num(len as f64)])
            };
            (f.col_name.clone(), col)
        })
        .collect();
    jsast::object(entries)
}

/// The empty container a value of `ty` is assembled in when MIR writes its fields one by one into a
/// local that was never assigned whole (`lower/assembly.rs`): `[]`
/// for a tuple, an array or the environment of a closure or an async closure, `{}` for a struct, a
/// union or an enum with a payload. `None` for every other value, including a zero-sized one and a
/// transparent wrapper around a scalar, whose field write is a write of the whole value.
pub fn fresh_container(table: &TypeTable, ty: TypeId) -> Option<Expr> {
    if table.is_zst(ty) {
        return None;
    }
    if let Some(size) = super::super::byte_layout_union::byte_layout_union_size_table(table, ty) {
        return Some(jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::num(size as f64)],
        ));
    }
    match kind(table, ty)? {
        TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. } => Some(jsast::array(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
            ..
        } => Some(jsast::object(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } if matches!(
            table.enum_repr(table.peeled(ty)),
            Some(
                EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(
                        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false }
                    )
            )
        ) =>
        {
            Some(jsast::object(Vec::new()))
        }
        _ => None,
    }
}

/// Like [`fresh_container`], but under `optimized == true` pre-populates plain `1..=12`-field
/// structs (`{ f0: <typed>, f1: <typed>, ... }`) and uniform internal
/// `EnumRepr::IntTag { fieldless: false }` enums (`{ TAG: 0, k0: <typed>, ... }`) with
/// V8-representation-matched placeholders so field-by-field MIR assembly enters the canonical
/// monomorphic V8 Hidden Class immediately with zero property-representation deprecations.
#[cfg(test)]
pub fn fresh_container_for_with_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    split_i64_fields: Option<&BTreeSet<(TypeId, u32)>>,
) -> Option<Expr> {
    fresh_container_for_with_flat_plans(
        table,
        interns,
        ty,
        optimized,
        FlatPlans {
            pod_flat,
            flat_i64_array,
            flat_fields: None,
            split_i64_fields,
            soa: None,
            native_map_iters: None,
            committed_collections: None,
            heap: None,
            string_capacity_observed: None,
        },
    )
}

pub(in crate::lower::js) fn fresh_container_for_with_flat_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
    plans: FlatPlans<'_>,
) -> Option<Expr> {
    let pod_flat = plans.pod_flat;
    let flat_i64_array = plans.flat_i64_array;
    let split_i64_fields = plans.split_i64_fields;
    if table.is_zst(ty) {
        return None;
    }
    let peeled = table.peeled(ty);
    if let Some(size) = super::super::byte_layout_union::byte_layout_union_size_table(table, peeled)
    {
        return Some(jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::num(size as f64)],
        ));
    }
    if let Some(layout) = pod_flat.and_then(|p| p.get(table, peeled)) {
        return Some(jsast::new(
            jsast::id(layout.elem.ta_ctor()),
            vec![jsast::num(layout.len as f64)],
        ));
    }
    if let Some(info) = flat_i64_array.and_then(|p| p.info(table, ty)) {
        return Some(super::super::constant::flat_i64_array_zero_expr(info));
    }
    if let Some((layout, len)) = plans.soa_array_layout(table, peeled) {
        return Some(soa_zero_cols_expr(layout, len));
    }
    if let Some(entry) = plans.flat_fields.and_then(|p| p.get(table, ty)) {
        use crate::plan::flat_fields::FlatStructField;
        let entries: Vec<(String, Expr)> = match entry {
            crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => {
                let ph = typed_placeholder_expr(table, arr.elem_ty);
                arr.keys.iter().map(|k| (k.clone(), ph.clone())).collect()
            }
            crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                let mut entries = Vec::with_capacity(st.total_js_keys);
                for f in &st.fields {
                    match f {
                        FlatStructField::Zst => {}
                        FlatStructField::Direct { key, ty } => {
                            entries.push((key.clone(), typed_placeholder_expr(table, *ty)));
                        }
                        FlatStructField::UnboxedString { key, .. } => {
                            entries.push((key.clone(), jsast::string("")));
                        }
                        FlatStructField::FlatArray { keys, elem_ty, .. } => {
                            let ph = typed_placeholder_expr(table, *elem_ty);
                            for k in keys {
                                entries.push((k.clone(), ph.clone()));
                            }
                        }
                        FlatStructField::FlatStruct { leaves, .. } => {
                            for leaf in leaves {
                                entries.push((
                                    leaf.full_key.clone(),
                                    typed_placeholder_expr(table, leaf.ty),
                                ));
                            }
                        }
                    }
                }
                entries
            }
        };
        return Some(jsast::object(entries));
    }
    let desc = table.get(peeled)?;
    match &desc.kind {
        TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. } => Some(jsast::array(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if optimized
                && desc.candidate() == RepresentationCandidate::None
                && !matches!(
                    desc.boundary_kind(),
                    BoundaryKind::StdHashMap | BoundaryKind::StdHashSet | BoundaryKind::HostHashMap
                )
                && desc.layout.is_sized()
                && desc.js.unsized_tail().is_none()
                && !fields.is_empty()
            {
                let omit_zst = can_omit_zst_struct_fields(table, interns, peeled);
                let mut entries: Vec<(String, Expr)> = Vec::with_capacity(fields.len());
                let mut valid = true;
                for (fi, field) in fields.iter().enumerate() {
                    if omit_zst && table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(key) = key_name(interns, field.key) else {
                        valid = false;
                        break;
                    };
                    if split_i64_fields.is_some_and(|s| s.contains(&(peeled, fi as u32))) {
                        let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                        if entries.iter().any(|(k, _)| k == &k_lo || k == &k_hi) {
                            valid = false;
                            break;
                        }
                        entries.push((k_lo, jsast::num(0)));
                        entries.push((k_hi, jsast::num(0)));
                    } else {
                        if key == "__proto__" || entries.iter().any(|(k, _)| k == &key) {
                            valid = false;
                            break;
                        }
                        entries.push((key, typed_placeholder_expr(table, field.ty)));
                    }
                    if entries.len() > UNIFORM_INT_TAG_MAX_KEYS {
                        valid = false;
                        break;
                    }
                }
                if valid && !entries.is_empty() {
                    return Some(jsast::object(entries));
                }
            }
            Some(jsast::object(Vec::new()))
        }
        TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        } => Some(jsast::object(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } if matches!(
            table.enum_repr(peeled),
            Some(
                EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(
                        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false }
                    )
            )
        ) =>
        {
            if optimized {
                match int_tag_shape(table, interns, peeled) {
                    Some(IntTagShape::Uniform(union_keys)) => {
                        let mut entries = Vec::with_capacity(1 + union_keys.len());
                        entries.push((TAG.to_string(), jsast::num(0)));
                        for key in union_keys {
                            let pad = uniform_int_tag_pad_expr(table, interns, peeled, &key);
                            entries.push((key, pad));
                        }
                        return Some(jsast::object(entries));
                    }
                    Some(IntTagShape::CompactPerVariant { .. }) => {
                        return Some(jsast::object_of(vec![(TAG, jsast::num(0))]));
                    }
                    None => {}
                }
            }
            Some(jsast::object(Vec::new()))
        }
        _ => None,
    }
}

#[cfg(test)]
pub fn fresh_container_for_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<Expr> {
    fresh_container_for_with_plans(table, interns, ty, optimized, pod_flat, None, None)
}

#[cfg(test)]
pub fn fresh_container_for(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
) -> Option<Expr> {
    fresh_container_for_with_plans(table, interns, ty, optimized, None, None, None)
}

/// The value of an *uninitialized* place of type `ty` (`rvalue.rs:811-820`): `undefined`,
/// `new Uint8Array(N)`/`new Int8Array(N)` for a `PodFlat` struct/tuple, `new Int32Array(2 * N)`
/// for a `FlatI64Array`, or `new Array(N)` for an array payload.
#[cfg(test)]
pub fn uninit_with_plans(
    table: &TypeTable,
    ty: TypeId,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> Expr {
    uninit_with_flat_plans(
        table,
        ty,
        FlatPlans {
            pod_flat,
            flat_i64_array,
            flat_fields: None,
            split_i64_fields: None,
            soa: None,
            native_map_iters: None,
            committed_collections: None,
            heap: None,
            string_capacity_observed: None,
        },
    )
}

pub(in crate::lower::js) fn uninit_with_flat_plans(
    table: &TypeTable,
    ty: TypeId,
    plans: FlatPlans<'_>,
) -> Expr {
    uninit_with_flat_plans_at(table, ty, plans, 0)
}

fn uninit_flat_leaf(table: &TypeTable, ty: TypeId, plans: FlatPlans<'_>, depth: u32) -> Expr {
    if depth < 16 {
        let nested = uninit_with_flat_plans_at(table, ty, plans, depth + 1);
        if nested != jsast::undefined() {
            return nested;
        }
    }
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Bool) => jsast::boolean(false),
        Some(
            TypeKind::Char
            | TypeKind::Float(..)
            | TypeKind::RawPointer { .. }
            | TypeKind::FnPtr { .. },
        ) => jsast::num(0),
        Some(TypeKind::Integer { .. }) => {
            int_literal(table, peeled, 0).unwrap_or_else(|| jsast::num(0))
        }
        _ => typed_placeholder_expr(table, ty),
    }
}

fn uninit_with_flat_plans_at(
    table: &TypeTable,
    ty: TypeId,
    plans: FlatPlans<'_>,
    depth: u32,
) -> Expr {
    let peeled = table.peeled(ty);
    if let Some(size) = super::super::byte_layout_union::byte_layout_union_size_table(table, peeled)
    {
        return jsast::new(jsast::id("Uint8Array"), vec![jsast::num(size as f64)]);
    }
    if let Some(layout) = plans.pod_flat.and_then(|p| p.get(table, peeled)) {
        return jsast::new(
            jsast::id(layout.elem.ta_ctor()),
            vec![jsast::num(layout.len as f64)],
        );
    }
    if let Some(info) = plans.flat_i64_array.and_then(|p| p.info(table, ty)) {
        return super::super::constant::flat_i64_array_zero_expr(info);
    }
    if let Some((layout, len)) = plans.soa_array_layout(table, peeled) {
        return soa_zero_cols_expr(layout, len);
    }
    if depth < 16 {
        if let Some(entry) = plans.flat_fields.and_then(|p| p.get(table, ty)) {
            use crate::plan::flat_fields::FlatStructField;
            let entries: Vec<(String, Expr)> = match entry {
                crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => {
                    let elem = uninit_flat_leaf(table, arr.elem_ty, plans, depth);
                    arr.keys.iter().map(|k| (k.clone(), elem.clone())).collect()
                }
                crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                    let mut entries = Vec::with_capacity(st.total_js_keys);
                    for f in &st.fields {
                        match f {
                            FlatStructField::Zst => {}
                            FlatStructField::Direct { key, ty } => {
                                entries.push((
                                    key.clone(),
                                    uninit_flat_leaf(table, *ty, plans, depth),
                                ));
                            }
                            FlatStructField::UnboxedString { key, .. } => {
                                entries.push((key.clone(), jsast::string("")));
                            }
                            FlatStructField::FlatArray { keys, elem_ty, .. } => {
                                let elem = uninit_flat_leaf(table, *elem_ty, plans, depth);
                                for k in keys {
                                    entries.push((k.clone(), elem.clone()));
                                }
                            }
                            FlatStructField::FlatStruct { leaves, .. } => {
                                for leaf in leaves {
                                    entries.push((
                                        leaf.full_key.clone(),
                                        uninit_flat_leaf(table, leaf.ty, plans, depth),
                                    ));
                                }
                            }
                        }
                    }
                    entries
                }
            };
            return jsast::object(entries);
        }
    }
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Array { element, length }) if *length > 0 => {
            if let Some((ctor, _)) = super::super::rvalue::typed_array_ctor(table, *element) {
                jsast::new(jsast::id(ctor), vec![jsast::num(*length as f64)])
            } else {
                jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)])
            }
        }
        Some(TypeKind::Array { length, .. }) => {
            jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)])
        }
        _ => jsast::undefined(),
    }
}

#[cfg(test)]
pub fn uninit_with_pod_flat(
    table: &TypeTable,
    ty: TypeId,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Expr {
    uninit_with_plans(table, ty, pod_flat, None)
}

/// The JavaScript value a `ty` whose bytes are all zero has, if this lowering can spell one
/// (`alloc_support.rs::zero_value`, over the type table instead of a scratch allocation).
#[cfg(test)]
pub fn zero_value(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<Expr> {
    ZeroCx {
        table,
        interns,
        native_string: false,
        native_vec: false,
        heap: None,
        plans: FlatPlans::default(),
    }
    .zero_value_at(ty, 0)
}

/// Empty universal flat `Vec<T, Global>` literal matching `NativeVecNew` (`{ buf, len }`).
pub fn empty_native_vec_expr(table: &TypeTable, interns: &Interns, vec_ty: TypeId) -> Option<Expr> {
    let elem = crate::analysis::heap::global_vec_elem_ty(table, vec_ty)?;
    let elem_desc = table.get(elem)?;
    if elem_desc.layout.is_zst() {
        return Some(jsast::object_of(vec![
            ("buf", jsast::undefined()),
            ("len", jsast::num(0)),
        ]));
    }
    if let Some(k) = crate::analysis::heap::native_vec_ta_kind(table, interns, elem) {
        return Some(jsast::object_of(vec![
            (
                "buf",
                super::super::shim_call(ShimHelper::NvEt, vec![jsast::num(f64::from(k))]),
            ),
            ("len", jsast::num(0)),
        ]));
    }
    let align = elem_desc.layout.align().unwrap_or(1).max(1);
    Some(jsast::object_of(vec![
        (
            "buf",
            super::super::shim_call(ShimHelper::NvEa, vec![jsast::num(align as f64)]),
        ),
        ("len", jsast::num(0)),
    ]))
}

/// Empty universal flat `Vec<T, Global>` literal honoring [`crate::analysis::heap::HeapPlan::bare_arr_vec_types`]
/// and [`crate::analysis::heap::HeapPlan::packed_arr_vec_types`]:
/// returns a bare JS `[]` for bare-array vectors or a fresh mutable `{ buf: [], len: 0 }` for
/// dense `PACKED_ELEMENTS` array vectors instead of the shared frozen `_nv_ea` sentinel.
pub fn empty_native_vec_expr_for_heap(
    table: &TypeTable,
    interns: &Interns,
    vec_ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
) -> Option<Expr> {
    match crate::plan::vec_repr::VecTier::resolve(table, heap, None, vec_ty) {
        crate::plan::vec_repr::VecTier::Native {
            utf16_str: true, ..
        } => Some(jsast::object_of(vec![
            ("buf", jsast::string("")),
            ("len", jsast::num(0)),
        ])),
        crate::plan::vec_repr::VecTier::Native { bare: true, .. } => Some(jsast::array(Vec::new())),
        crate::plan::vec_repr::VecTier::Native { packed: true, .. } => {
            Some(jsast::object_of(vec![
                ("buf", jsast::array(Vec::new())),
                ("len", jsast::num(0)),
            ]))
        }
        crate::plan::vec_repr::VecTier::Native { .. } => {
            empty_native_vec_expr(table, interns, vec_ty)
        }
        crate::plan::vec_repr::VecTier::Baseline | crate::plan::vec_repr::VecTier::Soa { .. } => {
            None
        }
    }
}

pub(in crate::lower::js) fn zero_value_for_heap_plan_with_flat_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
    plans: FlatPlans<'_>,
) -> Option<Expr> {
    ZeroCx {
        table,
        interns,
        native_string: heap.native_string_enabled(),
        native_vec: heap.native_vec_enabled(),
        heap: Some(heap),
        plans,
    }
    .zero_value_at(ty, 0)
}

#[cfg(test)]
pub fn zero_value_for_heap_plan_with_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> Option<Expr> {
    ZeroCx {
        table,
        interns,
        native_string: heap.native_string_enabled(),
        native_vec: heap.native_vec_enabled(),
        heap: Some(heap),
        plans: FlatPlans {
            pod_flat,
            flat_i64_array,
            flat_fields: None,
            split_i64_fields: Some(heap.split_i64_fields()),
            soa: None,
            native_map_iters: None,
            committed_collections: None,
            heap: Some(heap),
            string_capacity_observed: Some(heap.string_capacity_observed()),
        },
    }
    .zero_value_at(ty, 0)
}

pub fn zero_value_for_heap_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    native_string: bool,
    native_vec: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<Expr> {
    ZeroCx {
        table,
        interns,
        native_string,
        native_vec,
        heap: None,
        plans: FlatPlans {
            pod_flat,
            ..FlatPlans::default()
        },
    }
    .zero_value_at(ty, 0)
}

pub fn zero_value_for_heap(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    native_string: bool,
    native_vec: bool,
) -> Option<Expr> {
    zero_value_for_heap_with_pod_flat(table, interns, ty, native_string, native_vec, None)
}

/// Shared context threaded through recursive zero-value synthesis.
#[derive(Clone, Copy)]
struct ZeroCx<'a> {
    table: &'a TypeTable,
    interns: &'a Interns,
    native_string: bool,
    native_vec: bool,
    heap: Option<&'a crate::analysis::heap::HeapPlan>,
    plans: FlatPlans<'a>,
}

impl ZeroCx<'_> {
    fn zero_value_at(self, ty: TypeId, depth: u32) -> Option<Expr> {
        let Self {
            table,
            interns,
            native_string,
            native_vec,
            heap,
            plans,
        } = self;
        if depth > 16 {
            return None;
        }
        let descriptor = table.get(ty)?;
        if !descriptor.layout.is_sized() {
            return None;
        }
        if descriptor.layout.is_zst() {
            return Some(jsast::undefined());
        }
        if native_string && descriptor.candidate() == RepresentationCandidate::String {
            return Some(if heap.is_none_or(|h| h.string_capacity_observed()) {
                jsast::object_of(vec![("s", jsast::string("")), ("cap", jsast::num(0))])
            } else {
                jsast::object_of(vec![("s", jsast::string(""))])
            });
        }
        if native_vec {
            if let Some(h) = heap {
                match crate::plan::vec_repr::VecTier::resolve_direct(table, h, plans.soa, ty) {
                    crate::plan::vec_repr::VecTier::Soa { layout, .. } => {
                        return Some(super::super::soa::empty_vec_expr(layout));
                    }
                    crate::plan::vec_repr::VecTier::Native { .. } => {
                        if let Some(empty) = empty_native_vec_expr_for_heap(table, interns, ty, h) {
                            return Some(empty);
                        }
                    }
                    crate::plan::vec_repr::VecTier::Baseline => {}
                }
            } else if crate::analysis::heap::is_direct_global_vec_ty(table, ty) {
                if let Some(soa) = plans.soa {
                    if let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(table, ty) {
                        if let Some(layout) = soa.get(table, elem_ty) {
                            return Some(super::super::soa::empty_vec_expr(layout));
                        }
                    }
                }
                if let Some(empty) = empty_native_vec_expr(table, interns, ty) {
                    return Some(empty);
                }
            }
        }
        if let Some(inner) = descriptor.js.transparent {
            if let Some(value) = self.zero_value_at(inner.ty, depth + 1) {
                return Some(value);
            }
            // A transparent union (such as `MaybeUninit<&str>` inside `BTreeMap` `LeafNode::keys`)
            // is valid for all-zero / uninitialized storage even when its active payload type has no
            // zero value of its own.
            if matches!(
                descriptor.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            ) {
                return Some(jsast::undefined());
            }
            return None;
        }
        if let Some(size) = super::super::byte_layout_union::byte_layout_union_size_table(table, ty)
        {
            return Some(jsast::new(
                jsast::id("Uint8Array"),
                vec![jsast::num(size as f64)],
            ));
        }
        if let Some(layout) = plans.pod_flat.and_then(|p| p.get(table, ty)) {
            return Some(jsast::new(
                jsast::id(layout.elem.ta_ctor()),
                vec![jsast::num(layout.len as f64)],
            ));
        }
        if let Some(info) = plans.flat_i64_array.and_then(|p| p.info(table, ty)) {
            return Some(super::super::constant::flat_i64_array_zero_expr(info));
        }
        if let Some((layout, len)) = plans.soa_array_layout(table, ty) {
            return Some(soa_zero_cols_expr(layout, len));
        }
        if let Some(entry) = plans.flat_fields.and_then(|p| p.get(table, ty)) {
            use crate::plan::flat_fields::FlatStructField;
            return match entry {
                crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => {
                    let z = self.zero_value_at(arr.elem_ty, depth + 1)?;
                    Some(jsast::object(
                        arr.keys.iter().map(|k| (k.clone(), z.clone())).collect(),
                    ))
                }
                crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                    let mut entries = Vec::with_capacity(st.total_js_keys);
                    for f in &st.fields {
                        match f {
                            FlatStructField::Zst => {}
                            FlatStructField::Direct { key, ty } => {
                                entries.push((key.clone(), self.zero_value_at(*ty, depth + 1)?));
                            }
                            FlatStructField::UnboxedString { key, .. } => {
                                entries.push((key.clone(), jsast::string("")));
                            }
                            FlatStructField::FlatArray { keys, elem_ty, .. } => {
                                let z = self.zero_value_at(*elem_ty, depth + 1)?;
                                for k in keys {
                                    entries.push((k.clone(), z.clone()));
                                }
                            }
                            FlatStructField::FlatStruct { leaves, .. } => {
                                for leaf in leaves {
                                    entries.push((
                                        leaf.full_key.clone(),
                                        self.zero_value_at(leaf.ty, depth + 1)?,
                                    ));
                                }
                            }
                        }
                    }
                    Some(jsast::object(entries))
                }
            };
        }
        match &descriptor.kind {
            TypeKind::Bool => Some(jsast::boolean(false)),
            TypeKind::Char | TypeKind::Float(..) => Some(jsast::num(0)),
            TypeKind::Integer { .. } => int_literal(table, ty, 0),
            // A zeroed pointer is the null address, which is the number zero.
            TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. } => Some(jsast::num(0)),
            TypeKind::Pattern(base) => self.zero_value_at(*base, depth + 1),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let omit_zst = can_omit_zst_struct_fields(table, interns, ty);
                let peeled_ty = table.peeled(ty);
                let mut entries = Vec::with_capacity(fields.len());
                for (fi, field) in fields.iter().enumerate() {
                    if omit_zst && table.is_zst(field.ty) {
                        continue;
                    }
                    let key = key_name(interns, field.key)?;
                    if plans.is_split_i64_field(peeled_ty, fi as u32) {
                        let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                        entries.push((k_lo, jsast::num(0)));
                        entries.push((k_hi, jsast::num(0)));
                        continue;
                    }
                    entries.push((key, self.zero_value_at(field.ty, depth + 1)?));
                }
                Some(jsast::object(entries))
            }
            TypeKind::Adt {
                kind:
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        ..
                    },
                ..
            } => {
                let index = zero_variant(table, variants.as_slice(), tag_layout)?;
                let variant = variants.get(mires_object::jir::types::VariantIdx(index))?;
                let mut fields = Vec::with_capacity(variant.fields.len());
                for field in &variant.fields {
                    let key = key_name(interns, field.key)?;
                    fields.push((key, self.zero_value_at(field.ty, depth + 1)?));
                }
                let expr = enum_value(table, interns, ty, index, fields)?;
                Some(pad_uniform_int_tag_expr(
                    table,
                    interns,
                    table.peeled(ty),
                    expr,
                ))
            }
            TypeKind::Tuple(elements) => Some(jsast::array(
                elements
                    .iter()
                    .map(|element| self.zero_value_at(*element, depth + 1))
                    .collect::<Option<Vec<_>>>()?,
            )),
            TypeKind::Array { element, length } => {
                let zero = self.zero_value_at(*element, depth + 1)?;
                Some(jsast::array((0..*length).map(|_| zero.clone()).collect()))
            }
            _ => None,
        }
    }
}
