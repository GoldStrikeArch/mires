//! Operators, casts, aggregates, discriminants, and pointer coercions that require no vtable name.

mod aggregate;
mod binary;
mod cast;
mod discriminant;
mod int32_analysis;
#[cfg(test)]
mod tests;

pub(super) use aggregate::{is_typed_array_zero_elem, typed_array_ctor};
pub use binary::{BinaryArgs, U32Norm};
#[cfg(test)]
pub(super) use int32_analysis::int32_only_values;
pub(super) use int32_analysis::{
    carried_overflow_pairs, compute_u32_reprs, CarriedPair, LocalU32TypedArrays, U32ReprInputs,
};

use mires_object::jir::types::{
    EnumRepr, IntRepr, SpecializedEnumRepr, TypeId, TypeKind, TypeTable, TypeofTag,
    TypeofUnionRepr, WireEnumRepr,
};

/// Returns `true` when every variant of `tu` maps to a unique JS `typeof` result string:
/// no `StringOrObject` variant (whose runtime value can be either `"string"` or `"object"`),
/// and not both `Null` and `Object` (since `typeof null === "object"`).
///
/// When true, `discriminant(a) == discriminant(b)` is 100% equivalent to `typeof a === typeof b`.
pub(super) fn typeof_union_has_unique_typeof_tags(tu: TypeofUnionRepr) -> bool {
    let mut has_null = false;
    let mut has_object = false;
    for tv in tu.variants() {
        match tv.tag {
            TypeofTag::StringOrObject => return false,
            TypeofTag::Null => has_null = true,
            TypeofTag::Object => has_object = true,
            TypeofTag::Boolean | TypeofTag::Number | TypeofTag::String => {}
        }
    }
    !(has_null && has_object)
}

fn is_single_disjoint_non_null_non_float_primitive(
    table: &TypeTable,
    payload: TypeId,
    bstr_enabled: bool,
) -> bool {
    let payload = table.peeled(payload);
    let Some(desc) = table.get(payload) else {
        return false;
    };
    if desc.js.is_indirect || desc.js.crosses_transparent_union {
        return false;
    }
    match desc.kind {
        TypeKind::Bool | TypeKind::Char => true,
        TypeKind::Integer { .. } => table.int_repr(payload) == IntRepr::Number,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => {
            !bstr_enabled
                && matches!(
                    table.get(table.peeled(pointee)).map(|d| &d.kind),
                    Some(TypeKind::Str)
                )
        }
        TypeKind::Adt { .. } => matches!(
            table.enum_repr(payload),
            Some(
                EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                    | EnumRepr::Specialized(
                        SpecializedEnumRepr::IntTag { fieldless: true }
                            | SpecializedEnumRepr::ZeroNicheU32 { .. }
                            | SpecializedEnumRepr::TaggedInt(_)
                    )
            )
        ),
        _ => false,
    }
}

/// Returns `true` when `enum_ty` is a `SpecializedEnumRepr::NullNiche` enum whose `none_variant`
/// is all-ZST (`null`) and whose `some_variant` carries a single non-ZST payload that is either:
/// - a `TypeofUnion` whose variants are ALL pairwise-disjoint non-null, non-float JS primitives
///   (e.g. `Option<Key>` over `{null, u32, &str}`), or
/// - a single direct non-null, non-float JS primitive (`bool`, `char`, `IntRepr::Number` integer,
///   host `&str` when `!bstr_enabled`, or fieldless numeric/tag enum).
///
/// Strictly rejects floats (`f32`/`f64`, because `NaN !== NaN` and `-0 === +0`), `BigInt`,
/// `Object`/`StringOrObject`, and nested `TypeofTag::Null` (which would collide with `None`).
pub(super) fn null_niche_of_disjoint_non_float_primitives(
    table: &TypeTable,
    enum_ty: TypeId,
    bstr_enabled: bool,
) -> Option<(
    mires_object::jir::types::VariantIdx,
    mires_object::jir::types::VariantIdx,
    u32,
)> {
    let peeled = table.peeled(enum_ty);
    let Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    })) = table.enum_repr(peeled)
    else {
        return None;
    };
    let variants = table.variants(peeled);
    if variants.len() != 2 {
        return None;
    }
    let none_v = variants.get(none_variant.as_usize())?;
    if !none_v.fields.iter().all(|f| table.is_zst(f.ty)) {
        return None;
    }
    let some_v = variants.get(some_variant.as_usize())?;
    let mut payload_field: Option<(u32, TypeId)> = None;
    for (idx, field) in some_v.fields.iter().enumerate() {
        if table.is_zst(field.ty) {
            continue;
        }
        if payload_field.is_some() {
            return None;
        }
        payload_field = Some((idx as u32, field.ty));
    }
    let (some_field, payload_ty) = payload_field?;
    let payload_peeled = table.peeled(payload_ty);
    let payload_desc = table.get(payload_peeled)?;
    if payload_desc.js.is_indirect || payload_desc.js.crosses_transparent_union {
        return None;
    }
    let ok = if let Some(inner_tu) = table
        .enum_repr(payload_peeled)
        .and_then(|repr| repr.typeof_union())
    {
        typeof_union_is_disjoint_non_float_primitives(table, payload_peeled, inner_tu, bstr_enabled)
            && inner_tu
                .variants()
                .iter()
                .all(|tv| tv.tag != TypeofTag::Null)
    } else {
        is_single_disjoint_non_null_non_float_primitive(table, payload_peeled, bstr_enabled)
    };
    ok.then_some((none_variant, some_variant, some_field))
}

/// Returns `true` when every variant of `TypeofUnion` enum `enum_ty` has a pairwise-disjoint
/// non-float JS primitive representation where JS `===` is bijective with Rust structural `==`:
/// - `TypeofTag::Null`: all-ZST unit variant (`null === null`),
/// - `TypeofTag::Boolean`: `bool`,
/// - `TypeofTag::Number`: non-float `IntRepr::Number` integer (`u8`..`u32`, `i8`..`i32`, `usize`,
///   `isize`), `char`, or fieldless numeric/`IntTag`/`ZeroNicheU32`/`TaggedInt` enum (NEVER
///   `f32`/`f64`, so `NaN` cannot occur),
/// - `TypeofTag::String`: host JS `string` (`&str` when `!bstr_enabled`, or fieldless
///   `WireEnumRepr::Tag { fieldless: true }` enum).
///
/// Strictly rejects `Object`, `StringOrObject`, floats, `BigInt`, and unknown payload shapes.
pub(super) fn typeof_union_is_disjoint_non_float_primitives(
    table: &TypeTable,
    enum_ty: TypeId,
    tu: TypeofUnionRepr,
    bstr_enabled: bool,
) -> bool {
    let variants = table.variants(table.peeled(enum_ty));
    if variants.len() != tu.len() {
        return false;
    }
    for (vi, tv) in tu.variants().iter().enumerate() {
        match tv.tag {
            TypeofTag::Null => {
                if tv.field_idx().is_some() {
                    return false;
                }
            }
            TypeofTag::Object | TypeofTag::StringOrObject => return false,
            TypeofTag::Boolean | TypeofTag::Number | TypeofTag::String => {
                let Some(fi) = tv.field_idx() else {
                    return false;
                };
                let Some(field) = variants.get(vi).and_then(|v| v.fields.get(fi)) else {
                    return false;
                };
                let payload = table.peeled(field.ty);
                let Some(desc) = table.get(payload) else {
                    return false;
                };
                if desc.js.is_indirect || desc.js.crosses_transparent_union {
                    return false;
                }
                let ok = match tv.tag {
                    TypeofTag::Boolean => matches!(desc.kind, TypeKind::Bool),
                    TypeofTag::Number => match desc.kind {
                        TypeKind::Integer { .. } => table.int_repr(payload) == IntRepr::Number,
                        TypeKind::Char => true,
                        TypeKind::Adt { .. } => matches!(
                            table.enum_repr(payload),
                            Some(
                                EnumRepr::Wire(WireEnumRepr::Number { .. })
                                    | EnumRepr::Specialized(
                                        SpecializedEnumRepr::IntTag { fieldless: true }
                                            | SpecializedEnumRepr::ZeroNicheU32 { .. }
                                            | SpecializedEnumRepr::TaggedInt(_)
                                    )
                            )
                        ),
                        _ => false,
                    },
                    TypeofTag::String => match desc.kind {
                        TypeKind::Reference {
                            pointee,
                            mutable: false,
                        } => {
                            !bstr_enabled
                                && matches!(
                                    table.get(table.peeled(pointee)).map(|d| &d.kind),
                                    Some(TypeKind::Str)
                                )
                        }
                        TypeKind::Adt { .. } => matches!(
                            table.enum_repr(payload),
                            Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }))
                        ),
                        _ => false,
                    },
                    TypeofTag::Null | TypeofTag::Object | TypeofTag::StringOrObject => false,
                };
                if !ok {
                    return false;
                }
            }
        }
    }
    true
}
