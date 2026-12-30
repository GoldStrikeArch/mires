//! Outlined per-type deep-clone helper planning and synthesis.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

use mires_jsast::jsast;
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, RepresentationCandidate, TypeId, TypeKind, TypeTable, VariantDescriptor,
};

use crate::item::{JsName, LinkItem};
use crate::ptr_key::InternsKey;

use super::classify::{can_omit_zst_struct_fields, key_name};
use super::clone::{
    clone_expr_with_flat_plans, clone_struct_inline, compact_variant_clone_object, shallow_clone,
    uniform_shallow_clone_object, uniform_variant_clone_object, CloneCx, ClonePolicy,
};
use super::enum_repr::{int_tag_shape, tag_literal, variant_tag, IntTagShape, TAG};
use super::FlatPlans;

/// The number of enum variants past which a copy stops being rebuilt inline variant by variant
/// in speed mode and instead calls a deduplicated per-type clone helper function (`value.rs:592`).
const MAX_CLONED_VARIANTS: usize = 8;

/// Minimum number of deep-cloning enum variants to outline a per-type clone helper in `Size` mode.
const MIN_SIZE_CLONED_ENUM_VARIANTS: usize = 3;

/// Minimum number of deep-cloning struct fields to outline a per-type clone helper in `Size` mode.
const MIN_SIZE_CLONED_STRUCT_DEEP_FIELDS: usize = 4;

/// Minimum number of live struct fields (with at least one deep-cloning field) to outline a
/// per-type clone helper in `Size` mode.
const MIN_SIZE_CLONED_STRUCT_LIVE_FIELDS: usize = 6;

/// Prefix of synthesized per-type deep-clone helpers for large enums and (in `ReleaseSize`)
/// medium deep-cloning enums and large deep-cloning structs.
pub const LARGE_ENUM_CLONE_PREFIX: &str = "$__mires_clone_";

fn nested_clone_mask(nested_clone: crate::lower::NestedClone) -> u8 {
    u8::from(nested_clone.map)
        | (u8::from(nested_clone.native_string) << 1)
        | (u8::from(nested_clone.native_vec) << 2)
        | (u8::from(nested_clone.rc_cell) << 3)
}

pub(super) fn nested_clone_from_mask(mask: u8) -> Option<crate::lower::NestedClone> {
    if mask > 15 {
        return None;
    }
    Some(crate::lower::NestedClone {
        map: (mask & 1) != 0,
        native_string: (mask & 2) != 0,
        native_vec: (mask & 4) != 0,
        rc_cell: (mask & 8) != 0,
    })
}

/// Deterministic link name of the deep-clone helper synthesized for `ty` under `policy`.
pub fn clone_helper_name(
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
) -> String {
    let mask = nested_clone_mask(nested_clone);
    match (policy, mask) {
        (ClonePolicy::Speed, 0) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}", ty.0),
        (ClonePolicy::Speed, m) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}_m{m}", ty.0),
        (ClonePolicy::Size, 0) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}_s", ty.0),
        (ClonePolicy::Size, m) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}_s{m}", ty.0),
    }
}

/// Deterministic link name of the deep-clone helper synthesized for a large enum `ty`.
#[cfg(test)]
pub fn large_enum_clone_helper_name(ty: TypeId, nested_clone: crate::lower::NestedClone) -> String {
    clone_helper_name(ty, nested_clone, ClonePolicy::Speed)
}

pub(super) fn parse_large_enum_clone_helper_name(
    name: &str,
) -> Option<(TypeId, crate::lower::NestedClone, ClonePolicy)> {
    let rest = name.strip_prefix(LARGE_ENUM_CLONE_PREFIX)?;
    let (hex, mask, policy) = if let Some((hex, mask_str)) = rest.split_once("_s") {
        let mask = if mask_str.is_empty() {
            0
        } else {
            mask_str.parse::<u8>().ok()?
        };
        (hex, mask, ClonePolicy::Size)
    } else if let Some((hex, mask_str)) = rest.split_once("_m") {
        (hex, mask_str.parse::<u8>().ok()?, ClonePolicy::Speed)
    } else {
        (rest, 0, ClonePolicy::Speed)
    };
    if hex.len() != 32 {
        return None;
    }
    let raw = u128::from_str_radix(hex, 16).ok()?;
    let nested_clone = nested_clone_from_mask(mask)?;
    Some((TypeId(raw), nested_clone, policy))
}

pub(super) fn enum_payload_needs_deep_or_proto_clone(
    table: &TypeTable,
    interns: &Interns,
    variants: &[VariantDescriptor],
) -> bool {
    variants.iter().any(|variant| {
        variant.fields.iter().any(|field| {
            table.needs_clone(field.ty)
                || key_name(interns, field.key).as_deref() == Some("__proto__")
        })
    })
}

fn ty_has_nested_deep_clone(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    let peeled = table.peeled(ty);
    if !table.needs_clone(peeled) {
        return false;
    }
    if depth >= 2 {
        return true;
    }
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
            ..
        } => fields
            .iter()
            .any(|f| !table.is_zst(f.ty) && table.needs_clone(f.ty)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.iter().any(|v| {
            v.fields
                .iter()
                .any(|f| !table.is_zst(f.ty) && table.needs_clone(f.ty))
        }),
        TypeKind::Array { element, .. } => table.needs_clone(*element),
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| !table.is_zst(e) && table.needs_clone(e)),
        TypeKind::Closure { .. } => desc
            .js
            .positional_fields()
            .iter()
            .any(|f| !table.is_zst(f.ty) && table.needs_clone(f.ty)),
        _ => false,
    }
}

/// Whether `peeled` is a deep-cloning struct large or nested enough to outline into a shared
/// per-type clone helper in `ReleaseSize`.
pub(super) fn struct_needs_clone_helper_size(
    table: &TypeTable,
    interns: &Interns,
    peeled: TypeId,
) -> bool {
    if !table.needs_clone(peeled) {
        return false;
    }
    let Some(descriptor) = table.get(peeled) else {
        return false;
    };
    if matches!(
        descriptor.candidate(),
        RepresentationCandidate::Vec | RepresentationCandidate::String
    ) {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &descriptor.kind
    else {
        return false;
    };
    let omit_zst = can_omit_zst_struct_fields(table, interns, peeled);
    let mut live_fields = 0usize;
    let mut cloned_fields = 0usize;
    let mut has_nested_deep = false;
    for field in fields {
        let is_zst = table.is_zst(field.ty);
        if !(omit_zst && is_zst) {
            live_fields += 1;
        }
        if !is_zst && table.needs_clone(field.ty) {
            cloned_fields += 1;
            if ty_has_nested_deep_clone(table, field.ty, 1) {
                has_nested_deep = true;
            }
        }
    }
    cloned_fields >= MIN_SIZE_CLONED_STRUCT_DEEP_FIELDS
        || (live_fields >= MIN_SIZE_CLONED_STRUCT_LIVE_FIELDS && cloned_fields >= 1)
        || (cloned_fields >= 2 && has_nested_deep)
}

pub(super) fn enum_needs_clone_helper_with_policy(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    policy: ClonePolicy,
) -> bool {
    let peeled = table.peeled(ty);
    let Some(descriptor) = table.get(peeled) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return false;
    };
    if let Some(repr) = table.enum_repr(peeled) {
        if repr.niche_variants().is_some()
            || repr.err_box_variants().is_some()
            || repr.typeof_union().is_some()
            || repr.tagged_int().is_some()
            || repr.is_primitive()
        {
            return false;
        }
    }
    if let Some(IntTagShape::CompactPerVariant {
        variants: compact_variants,
        ..
    }) = int_tag_shape(table, interns, peeled)
    {
        if compact_variants.len() > MAX_CLONED_VARIANTS {
            return true;
        }
        if policy == ClonePolicy::Size {
            let payload_variants = compact_variants
                .iter()
                .filter(|v| !v.keys.is_empty())
                .count();
            return payload_variants >= MIN_SIZE_CLONED_ENUM_VARIANTS;
        }
        return false;
    }
    if !enum_payload_needs_deep_or_proto_clone(table, interns, variants.as_slice()) {
        return false;
    }
    if variants.len() > MAX_CLONED_VARIANTS {
        return true;
    }
    if policy == ClonePolicy::Size {
        let deep_variants = variants
            .iter()
            .filter(|variant| {
                variant.fields.iter().any(|field| {
                    (!table.is_zst(field.ty) && table.needs_clone(field.ty))
                        || key_name(interns, field.key).as_deref() == Some("__proto__")
                })
            })
            .count();
        return deep_variants >= MIN_SIZE_CLONED_ENUM_VARIANTS;
    }
    false
}

/// Whether `ty` outlines its structural copy to a per-type clone helper under `policy`.
pub fn type_needs_clone_helper(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    policy: ClonePolicy,
) -> bool {
    let peeled = table.peeled(ty);
    enum_needs_clone_helper_with_policy(table, interns, peeled, policy)
        || (policy == ClonePolicy::Size && struct_needs_clone_helper_size(table, interns, peeled))
}

/// Every synthesized deep-clone helper name that lowerings over reachable items of `work_table`
/// may emit (covering both `Speed` large-enum helpers and `Size` medium-enum / large-struct
/// helpers).
pub fn all_large_enum_clone_helper_names(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> Vec<JsName> {
    let mut seen_interns: HashSet<InternsKey<'_>> = HashSet::new();
    let mut seen_types: HashSet<TypeId> = HashSet::new();
    let mut out = Vec::new();
    for name in reachable {
        let Some(item) = work_table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if !seen_interns.insert(InternsKey::of(interns)) {
            continue;
        }
        let table = &interns.types;
        for desc in table.iter() {
            let peeled = table.peeled(desc.id);
            if !seen_types.insert(peeled) {
                continue;
            }
            let speed = type_needs_clone_helper(table, interns, peeled, ClonePolicy::Speed);
            let size = speed || type_needs_clone_helper(table, interns, peeled, ClonePolicy::Size);
            if !size {
                continue;
            }
            for mask in 0..8u8 {
                let nc = nested_clone_from_mask(mask).expect("mask 0..8 is valid");
                if speed {
                    out.push(JsName::new(clone_helper_name(
                        peeled,
                        nc,
                        ClonePolicy::Speed,
                    )));
                }
                out.push(JsName::new(clone_helper_name(
                    peeled,
                    nc,
                    ClonePolicy::Size,
                )));
            }
        }
    }
    out
}

fn finish_clone_helper_item(
    name: &JsName,
    param: &str,
    body: Vec<jsast::Stmt>,
) -> crate::lower::LoweredItem {
    let decl = jsast::function(name.as_str(), vec![param.to_owned()], body);
    let refs = crate::link::compile::refs_of(&decl, name);
    crate::lower::LoweredItem {
        decl,
        refs,
        names: Vec::new(),
        loc: None,
        dts: None,
        zombies: Vec::new(),
        js_alloc_origins: Vec::new(),
        bigints: BTreeSet::new(),
        hoisted_consts: BTreeMap::new(),
    }
}

pub(super) fn build_large_enum_clone_lowering(
    name: &JsName,
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Option<crate::lower::LoweredItem> {
    let peeled = table.peeled(ty);
    let descriptor = table.get(peeled)?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    let shape = int_tag_shape(table, interns, peeled);
    let param = "$v";
    if let Some(IntTagShape::CompactPerVariant {
        variants: compact_variants,
        ..
    }) = shape
    {
        let helper_plans = FlatPlans {
            pod_flat: plans.pod_flat,
            flat_i64_array: plans.flat_i64_array,
            flat_fields: plans.flat_fields,
            split_i64_fields: plans.split_i64_fields,
            soa: None,
            native_map_iters: plans.native_map_iters,
            committed_collections: plans.committed_collections,
            heap: plans.heap,
            string_capacity_observed: plans.string_capacity_observed,
        };
        let cx = CloneCx {
            table,
            interns,
            nested_clone,
            policy,
            plans: helper_plans,
        };
        let mut payload_indices: Vec<usize> = Vec::new();
        let mut has_unit_variant = false;
        for (index, layout) in compact_variants.iter().enumerate() {
            if layout.keys.is_empty() {
                has_unit_variant = true;
            } else {
                payload_indices.push(index);
            }
        }
        let mut cases = Vec::with_capacity(payload_indices.len() + 1);
        if has_unit_variant {
            for &index in &payload_indices {
                let tag = variant_tag(table, interns, peeled, index as u32)
                    .unwrap_or_else(|| jsast::num(index as f64));
                let rebuilt = compact_variant_clone_object(
                    cx,
                    jsast::id(param),
                    tag.clone(),
                    &compact_variants[index],
                );
                cases.push(jsast::case(tag, vec![jsast::ret(rebuilt)]));
            }
            cases.push(jsast::default_case(vec![jsast::ret(jsast::object_of(
                vec![(TAG, jsast::member(jsast::id(param), TAG))],
            ))]));
        } else if let Some((&last_idx, rest)) = payload_indices.split_last() {
            for &index in rest {
                let tag = variant_tag(table, interns, peeled, index as u32)
                    .unwrap_or_else(|| jsast::num(index as f64));
                let rebuilt = compact_variant_clone_object(
                    cx,
                    jsast::id(param),
                    tag.clone(),
                    &compact_variants[index],
                );
                cases.push(jsast::case(tag, vec![jsast::ret(rebuilt)]));
            }
            let last_tag = variant_tag(table, interns, peeled, last_idx as u32)
                .unwrap_or_else(|| jsast::num(last_idx as f64));
            let default_copy = compact_variant_clone_object(
                cx,
                jsast::id(param),
                last_tag,
                &compact_variants[last_idx],
            );
            cases.push(jsast::default_case(vec![jsast::ret(default_copy)]));
        } else {
            cases.push(jsast::default_case(vec![jsast::ret(jsast::object_of(
                vec![(TAG, jsast::member(jsast::id(param), TAG))],
            ))]));
        }
        let body = vec![jsast::switch(jsast::member(jsast::id(param), TAG), cases)];
        return Some(finish_clone_helper_item(name, param, body));
    }
    let uniform_keys = match shape {
        Some(IntTagShape::Uniform(keys)) => Some(keys),
        _ => None,
    };
    let mut cases = Vec::new();
    for (index, variant) in variants.iter().enumerate() {
        let needs_explicit = variant.fields.iter().any(|field| {
            table.needs_clone(field.ty)
                || key_name(interns, field.key).as_deref() == Some("__proto__")
        });
        if !needs_explicit {
            continue;
        }
        let tag = variant_tag(table, interns, peeled, index as u32)
            .unwrap_or_else(|| tag_literal(interns, variant));
        let rebuilt = if let Some(ref union_keys) = uniform_keys {
            uniform_variant_clone_object(
                CloneCx {
                    table,
                    interns,
                    nested_clone,
                    policy,
                    plans,
                },
                peeled,
                jsast::id(param),
                tag.clone(),
                variant,
                union_keys,
            )
        } else {
            let mut entries = vec![(TAG.to_string(), tag.clone())];
            for field in &variant.fields {
                let key = key_name(interns, field.key).unwrap_or_default();
                let read = jsast::member(jsast::id(param), key.clone());
                let read = if table.needs_clone(field.ty) {
                    clone_expr_with_flat_plans(
                        table,
                        interns,
                        field.ty,
                        read,
                        nested_clone,
                        policy,
                        FlatPlans {
                            pod_flat: plans.pod_flat,
                            flat_i64_array: plans.flat_i64_array,
                            flat_fields: plans.flat_fields,
                            split_i64_fields: plans.split_i64_fields,
                            soa: None,
                            native_map_iters: plans.native_map_iters,
                            committed_collections: plans.committed_collections,
                            heap: plans.heap,
                            string_capacity_observed: plans.string_capacity_observed,
                        },
                    )
                } else {
                    read
                };
                entries.push((key, read));
            }
            jsast::object(entries)
        };
        cases.push(jsast::case(tag, vec![jsast::ret(rebuilt)]));
    }
    let default_copy = if let Some(ref union_keys) = uniform_keys {
        uniform_shallow_clone_object(jsast::id(param), union_keys)
    } else {
        shallow_clone(jsast::id(param))
    };
    cases.push(jsast::default_case(vec![jsast::ret(default_copy)]));
    let body = vec![jsast::switch(jsast::member(jsast::id(param), TAG), cases)];
    Some(finish_clone_helper_item(name, param, body))
}

fn build_struct_clone_lowering(
    name: &JsName,
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Option<crate::lower::LoweredItem> {
    let peeled = table.peeled(ty);
    let descriptor = table.get(peeled)?;
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    let param = "$v";
    let body_expr = clone_struct_inline(
        CloneCx {
            table,
            interns,
            nested_clone,
            policy,
            plans,
        },
        peeled,
        descriptor,
        fields.as_slice(),
        false,
        jsast::id(param),
    );
    Some(finish_clone_helper_item(
        name,
        param,
        vec![jsast::ret(body_expr)],
    ))
}

pub(super) fn build_clone_helper_lowering(
    name: &JsName,
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Option<crate::lower::LoweredItem> {
    let peeled = table.peeled(ty);
    let descriptor = table.get(peeled)?;
    match &descriptor.kind {
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => build_large_enum_clone_lowering(
            name,
            table,
            interns,
            peeled,
            nested_clone,
            policy,
            plans,
        ),
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => build_struct_clone_lowering(name, table, interns, peeled, nested_clone, policy, plans),
        _ => None,
    }
}

fn needed_enum_clone_lowerings_inner<'a>(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: impl IntoIterator<Item = &'a JsName>,
    referenced: &BTreeSet<JsName>,
    is_existing: impl Fn(&JsName) -> bool,
    plans: FlatPlans<'_>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    let mut queue: VecDeque<JsName> = referenced
        .iter()
        .filter(|name| !is_existing(name) && name.as_str().starts_with(LARGE_ENUM_CLONE_PREFIX))
        .cloned()
        .collect();
    if queue.is_empty() {
        return Vec::new();
    }
    // Deduplicate borrowed `Interns` once by `InternsKey` (preserving deterministic first-seen
    // order in `reachable`) and resolve only the requested `TypeId`s on demand via `TypeTable::get`
    // instead of scanning every descriptor across every `TypeTable`.
    let mut unique_interns: Vec<&Interns> = Vec::new();
    let mut seen_interns: HashSet<InternsKey<'_>> = HashSet::new();
    for name in reachable {
        let Some(item) = work_table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            unique_interns.push(interns);
        }
    }
    let mut type_sources: BTreeMap<TypeId, Option<&Interns>> = BTreeMap::new();
    let mut emitted: BTreeSet<JsName> = BTreeSet::new();
    let mut out = Vec::new();
    while let Some(name) = queue.pop_front() {
        if is_existing(&name) || !emitted.insert(name.clone()) {
            continue;
        }
        let Some((ty, nested_clone, policy)) = parse_large_enum_clone_helper_name(name.as_str())
        else {
            continue;
        };
        let Some(interns) = *type_sources.entry(ty).or_insert_with(|| {
            unique_interns.iter().copied().find(|interns| {
                let table = &interns.types;
                table.get(ty).is_some()
                    && table.peeled(ty) == ty
                    && type_needs_clone_helper(table, interns, ty, ClonePolicy::Size)
            })
        }) else {
            continue;
        };
        let table = &interns.types;
        let Some(lowering) =
            build_clone_helper_lowering(&name, table, interns, ty, nested_clone, policy, plans)
        else {
            continue;
        };
        for r in &lowering.refs {
            if !is_existing(r)
                && !emitted.contains(r)
                && r.as_str().starts_with(LARGE_ENUM_CLONE_PREFIX)
            {
                queue.push_back(r.clone());
            }
        }
        out.push((name, lowering));
    }
    out
}

/// Synthesizes [`crate::lower::LoweredItem`]s for every per-type clone helper transitively
/// referenced by `referenced` that is not already in `existing`, using only `reachable` items'
/// specialized `TypeTable`s (never unreachable items whose `Interns` were not rewritten by
/// `plan::enum_repr::specialize_table`).
#[cfg(test)]
pub fn needed_enum_clone_lowerings_with_pod_flat(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    referenced: &BTreeSet<JsName>,
    existing: &BTreeSet<JsName>,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    needed_enum_clone_lowerings_inner(
        work_table,
        reachable,
        referenced,
        |name| existing.contains(name),
        FlatPlans {
            pod_flat,
            flat_i64_array: None,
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

/// Synthesizes [`crate::lower::LoweredItem`]s for every per-type clone helper transitively
/// referenced by `referenced` that is not already present in `work_table`, checking
/// `work_table.contains_key` directly so callers never have to clone all `work_table.keys()`.
pub fn needed_enum_clone_lowerings_for_table<'a>(
    work_table: &BTreeMap<JsName, LinkItem>,
    candidate_items: impl IntoIterator<Item = &'a JsName>,
    referenced: &BTreeSet<JsName>,
    plans: FlatPlans<'_>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    needed_enum_clone_lowerings_inner(
        work_table,
        candidate_items,
        referenced,
        |name| work_table.contains_key(name),
        plans,
    )
}

#[cfg(test)]
pub fn needed_enum_clone_lowerings(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    referenced: &BTreeSet<JsName>,
    existing: &BTreeSet<JsName>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    needed_enum_clone_lowerings_with_pod_flat(work_table, reachable, referenced, existing, None)
}
