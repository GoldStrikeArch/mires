//! Which types the escape analysis may scalarize, read off their [`TypeDescriptor`].
//!
//! One question, asked of a type and a variant: *if a value of this shape never escaped, what
//! would its fields be?* The answer is the field types in field order, which is everything
//! [`super::partial_escape`] needs — the JavaScript keys never come up, because a scalarized
//! aggregate is never printed.
//!
//! The filter is the plan's, tightened in one place. `needs_drop` is refused outright rather than
//! only an own `Drop` impl: a `Drop` op on a node escapes it anyway, and refusing here keeps drop
//! glue out of the pass.
//!
//! A field may itself be an aggregate — that is what `Option<(u32, u32)>` needs — so a node's
//! field may hold *another* node. The one thing that costs is [`Copy`]: copying a node whose field
//! holds a real object would alias that object rather than duplicate it, so
//! [`shape_survives_copy`] answers whether a node of this shape may be copied at all.
//!
//! [`Copy`]: crate::jir::repr::OpKind::Copy
//!
//! [`TypeDescriptor`]: crate::jir::types::TypeDescriptor

use crate::jir::semantic::TypeId;
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldIdx, NominalAbi, PinnedBoundary, SpecializedEnumRepr,
    TypeKind, TypeTable, VariantIdx, WireEnumRepr,
};

/// The most fields a scalarized aggregate may have. Above it the per-field block parameters at a
/// merge cost more than the object they replace.
const MAX_FIELDS: usize = 12;

/// One variant of a multi-variant scalarizable enum eligible for PEA scalarization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnumVariantShape {
    pub logical_discr: i128,
    pub fields: Vec<TypeId>,
}

/// Shape of a multi-variant scalarizable enum eligible for PEA scalarization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnumShape {
    pub variants: Vec<EnumVariantShape>,
}

/// Shape of a non-multi-variant aggregate eligible for scalarization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScalarShape {
    pub fields: Vec<TypeId>,
    pub survives_copy: bool,
}

/// The scalarization shape of `ty`, or `None` when a value of it may not be scalarized — asked of
/// a type alone, so a multi-variant enum has no answer.
pub fn scalar_shape(table: &TypeTable, ty: TypeId) -> Option<ScalarShape> {
    scalar_shape_inner(table, ty, false)
}

/// Like [`scalar_shape`], also admitting aggregates with static `layout.needs_drop()` so PEA can
/// scalarize non-dropping uses (e.g. `Option<String>`, `(String, Vec<T>)`) while any live
/// non-`DropGlue::None` `OpKind::Drop` still escapes the node.
pub fn scalar_shape_allow_drop(table: &TypeTable, ty: TypeId) -> Option<ScalarShape> {
    scalar_shape_inner(table, ty, true)
}

fn scalar_shape_inner(
    table: &TypeTable,
    ty: TypeId,
    allow_needs_drop: bool,
) -> Option<ScalarShape> {
    if let Some(TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    }) = table.get(ty).map(|d| &d.kind)
    {
        if variants.len() != 1 {
            return None;
        }
    }
    let fields = variant_shape_inner(table, ty, 0, allow_needs_drop)?;
    let needs_drop = table.get(ty).is_some_and(|d| d.layout.needs_drop());
    let survives_copy = !needs_drop && shape_survives_copy(table, &fields);
    Some(ScalarShape {
        fields,
        survives_copy,
    })
}

/// The field types of `ty`'s `variant`, in field order, or `None` when a value of that shape may
/// not be scalarized.
pub fn variant_shape(table: &TypeTable, ty: TypeId, variant: u32) -> Option<Vec<TypeId>> {
    variant_shape_inner(table, ty, variant, false)
}

/// Like [`variant_shape`], also admitting static `layout.needs_drop()` aggregates.
pub fn variant_shape_allow_drop(
    table: &TypeTable,
    ty: TypeId,
    variant: u32,
) -> Option<Vec<TypeId>> {
    variant_shape_inner(table, ty, variant, true)
}

fn variant_shape_inner(
    table: &TypeTable,
    ty: TypeId,
    variant: u32,
    allow_needs_drop: bool,
) -> Option<Vec<TypeId>> {
    let descriptor = table.get(ty)?;
    let layout = descriptor.layout;
    if !layout.is_sized() || layout.is_zst() || (!allow_needs_drop && layout.needs_drop()) {
        return None;
    }
    if descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.candidate().is_special_repr()
        || descriptor.boundary_kind() != BoundaryKind::None
    {
        return None;
    }
    if descriptor.js.transparent.is_some() || descriptor.js.unsized_tail().is_some() {
        return None;
    }
    let own_fields =
        || -> Vec<TypeId> { descriptor.aggregate_fields().iter().map(|f| f.ty).collect() };
    let fields: Vec<TypeId> = match &descriptor.kind {
        TypeKind::Tuple(_) => {
            if variant != 0 {
                return None;
            }
            own_fields()
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => {
            if variant != 0 {
                return None;
            }
            own_fields()
        }
        // The table lists one `Index(0)` entry for an array, so the fields are spelled here.
        TypeKind::Array { element, length } => {
            if variant != 0 || *length > MAX_FIELDS as u64 {
                return None;
            }
            vec![*element; *length as usize]
        }
        TypeKind::Closure { upvars, .. } => {
            if variant != 0 {
                return None;
            }
            upvars.clone()
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            if !matches!(
                table.enum_repr(ty),
                Some(
                    EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                        | EnumRepr::Specialized(
                            SpecializedEnumRepr::IntTag { fieldless: false }
                                | SpecializedEnumRepr::NullNiche { .. }
                                | SpecializedEnumRepr::SentinelNiche { .. }
                        )
                )
            ) || variants.iter().any(|v| v.fields.len() > MAX_FIELDS)
            {
                return None;
            }
            variants
                .get(VariantIdx(variant))?
                .fields
                .iter()
                .map(|f| f.ty)
                .collect()
        }
        _ => return None,
    };
    if fields.is_empty() || fields.len() > MAX_FIELDS {
        return None;
    }
    Some(fields)
}

/// The variant shapes of a multi-variant scalarizable enum (`Tag { fieldless: false }`,
/// `IntTag { fieldless: false }`, `NullNiche`, or `SentinelNiche`), when every variant has at most
/// [`MAX_FIELDS`] copy-safe fields and may be scalarized into `(tag, slots...)`.
pub fn enum_shape(table: &TypeTable, ty: TypeId) -> Option<EnumShape> {
    let descriptor = table.get(ty)?;
    let layout = descriptor.layout;
    if !layout.is_sized() || layout.is_zst() || layout.needs_drop() {
        return None;
    }
    if descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.candidate().is_special_repr()
        || descriptor.boundary_kind() != BoundaryKind::None
    {
        return None;
    }
    if descriptor.js.transparent.is_some() || descriptor.js.unsized_tail().is_some() {
        return None;
    }
    if !matches!(
        table.enum_repr(ty),
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                | EnumRepr::Specialized(
                    SpecializedEnumRepr::IntTag { fieldless: false }
                        | SpecializedEnumRepr::NullNiche { .. }
                        | SpecializedEnumRepr::SentinelNiche { .. }
                )
        )
    ) {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    if variants.len() <= 1 {
        return None;
    }
    let mut total_fields = 0usize;
    let mut out = Vec::with_capacity(variants.len());
    for variant in variants {
        if variant.fields.len() > MAX_FIELDS {
            return None;
        }
        let fields: Vec<TypeId> = variant.fields.iter().map(|f| f.ty).collect();
        if !shape_survives_copy(table, &fields) {
            return None;
        }
        total_fields = total_fields.saturating_add(fields.len());
        out.push(EnumVariantShape {
            logical_discr: variant.logical_discr,
            fields,
        });
    }
    if total_fields == 0 || total_fields > MAX_FIELDS * 4 {
        return None;
    }
    Some(EnumShape { variants: out })
}

/// Whether a node of this shape may be duplicated by sharing its field values.
///
/// A `Copy` of a scalarized node is spelled as a fresh node over the same values, which is Rust
/// `Copy` semantics exactly when no field is an object with an identity — an aggregate field would
/// be *aliased* by the copy, and writing through one of the two would show in the other.
pub fn shape_survives_copy(table: &TypeTable, fields: &[TypeId]) -> bool {
    !fields.iter().any(|field| table.needs_clone(*field))
}

/// Whether `OpKind::Field` can name every field of `ty`'s `variant`.
///
/// An array's fields are reached by index rather than by name — the type table lists one field
/// descriptor for the element — so a rewrite that would have to *read* an array's fields back out
/// of a real array has nothing to print, and the node escapes instead.
pub fn field_reads_resolve(table: &TypeTable, ty: TypeId, variant: u32, fields: usize) -> bool {
    let downcast = (variant != 0).then_some(VariantIdx(variant));
    (0..fields as u32).all(|field| table.field(ty, downcast, FieldIdx(field)).is_some())
}

/// The width and signedness of the integer `[u8; N]` may be transmuted to, when `ty` is that array
/// type and `to` is that integer (`js/unsize.rs::bytes_to_int`).
pub fn byte_array_transmute(table: &TypeTable, ty: TypeId, to: TypeId) -> Option<(TypeId, u32)> {
    let Some(TypeKind::Array { element, length }) = table.get(ty).map(|d| &d.kind) else {
        return None;
    };
    if table.int_info(*element) != Some((false, 8)) {
        return None;
    }
    let (_, bits) = table.int_info(to)?;
    if !matches!(bits, 16 | 32 | 64) || *length != u64::from(bits / 8) {
        return None;
    }
    // Both ends have to be the plain types the emitter's cast path expects, with no transparent
    // wrapper to rebuild around the result.
    if !matches!(
        table.get(to).map(|d| &d.kind),
        Some(TypeKind::Integer { .. })
    ) {
        return None;
    }
    Some((*element, bits))
}

/// Whether `ty` is a zero-sized type with at least one valid inhabitant.
///
/// Rejects `!`, empty enums, and ZST aggregates whose fields are uninhabited so optimizers never
/// synthesize `ConstTree::Unit` at an uninhabited type (e.g. `Infallible = !` in Rust 1.100+).
pub(crate) fn is_inhabited_zst(table: &TypeTable, ty: TypeId) -> bool {
    fn rec(table: &TypeTable, ty: TypeId, visiting: &mut Vec<TypeId>) -> bool {
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if !desc.layout.is_zst() {
            return false;
        }
        if visiting.contains(&ty) {
            return false;
        }
        visiting.push(ty);
        let ok = match &desc.kind {
            TypeKind::Never => false,
            TypeKind::Pattern(base) => rec(table, *base, visiting),
            TypeKind::Tuple(elems) => elems.iter().all(|e| rec(table, *e, visiting)),
            TypeKind::Array { element, length } => *length == 0 || rec(table, *element, visiting),
            TypeKind::Closure { upvars, .. } => upvars.iter().all(|u| rec(table, *u, visiting)),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.iter().all(|f| rec(table, f.ty, visiting))
                }
                AdtKind::Enum { variants, .. } => variants
                    .iter()
                    .any(|v| v.fields.iter().all(|f| rec(table, f.ty, visiting))),
                AdtKind::Opaque => true,
            },
            TypeKind::FnDef { .. } => true,
            _ => true,
        };
        visiting.pop();
        ok
    }
    rec(table, ty, &mut Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::StrId;
    use crate::jir::semantic::DefinitionId;
    use crate::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, JsFacts, LayoutFacts, StructMeta,
        TypeDescriptor, VariantDescriptor,
    };
    use mires_object::index_vec::IndexVec;

    fn zst_desc(id: u128, kind: TypeKind) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(TypeId(id)),
        }
    }

    #[test]
    fn is_inhabited_zst_rejects_never_and_empty_enums_and_accepts_partially_inhabited_enums() {
        let mut table = TypeTable::new();
        let unit = TypeId(1);
        let never = TypeId(2);
        let empty_enum = TypeId(3);
        let cf_never_unit = TypeId(4);
        let arr_never_0 = TypeId(5);
        let arr_never_1 = TypeId(6);
        let wrap_never = TypeId(7);

        table.insert(zst_desc(1, TypeKind::Tuple(Vec::new())));
        table.insert(zst_desc(2, TypeKind::Never));
        table.insert(zst_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::new(),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
        ));
        table.insert(zst_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: never,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: unit,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
        ));
        table.insert(zst_desc(
            5,
            TypeKind::Array {
                element: never,
                length: 0,
            },
        ));
        table.insert(zst_desc(
            6,
            TypeKind::Array {
                element: never,
                length: 1,
            },
        ));
        table.insert(zst_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: never,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
        ));

        assert!(is_inhabited_zst(&table, unit));
        assert!(!is_inhabited_zst(&table, never));
        assert!(!is_inhabited_zst(&table, empty_enum));
        assert!(is_inhabited_zst(&table, cf_never_unit));
        assert!(is_inhabited_zst(&table, arr_never_0));
        assert!(!is_inhabited_zst(&table, arr_never_1));
        assert!(!is_inhabited_zst(&table, wrap_never));
    }

    #[test]
    fn null_and_sentinel_niche_enums_admitted_in_candidates_and_fail_closed_on_boundary_or_drop() {
        use crate::jir::types::{
            DropKind, EnumBoundaryKind, IntFacts, IntWidth, JsShape, PointerForm,
        };

        let mut table = TypeTable::new();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let u32_ty = TypeId(10);
        let ref_ty = TypeId(11);
        let opt_null = TypeId(12);
        let opt_sentinel = TypeId(13);
        let opt_result_boundary = TypeId(14);
        let opt_drop = TypeId(15);

        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        let mut ref_js = JsFacts::plain(ref_ty);
        ref_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: ref_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_js,
        });

        let make_opt =
            |id: TypeId, hash: u64, payload: TypeId, layout: LayoutFacts, meta: EnumMeta| {
                let mut js = JsFacts::plain(id);
                js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
                TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: hash,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Enum {
                            variants: IndexVec::from(vec![
                                VariantDescriptor {
                                    name: StrId(0),
                                    logical_discr: 0,
                                    fields: IndexVec::new(),
                                },
                                VariantDescriptor {
                                    name: StrId(1),
                                    logical_discr: 1,
                                    fields: IndexVec::from(vec![FieldDescriptor {
                                        key: FieldKey::Index(0),
                                        ty: payload,
                                        offset: 0,
                                    }]),
                                },
                            ]),
                            tag_layout: EnumTagLayout::None,
                            result_ok_variant: None,
                            tag_key: None,
                            meta,
                        },
                    },
                    layout,
                    js,
                }
            };

        table.insert(make_opt(
            opt_null,
            10,
            ref_ty,
            LayoutFacts::sized(4, align4),
            EnumMeta::default(),
        ));
        table.set_specialized_enum_repr(
            opt_null,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        table.insert(make_opt(
            opt_sentinel,
            11,
            u32_ty,
            LayoutFacts::sized(8, align4),
            EnumMeta::default(),
        ));
        table.set_specialized_enum_repr(
            opt_sentinel,
            SpecializedEnumRepr::SentinelNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            },
        );

        let res_meta = EnumMeta {
            boundary_kind: EnumBoundaryKind::Result,
            ..EnumMeta::default()
        };
        table.insert(make_opt(
            opt_result_boundary,
            12,
            ref_ty,
            LayoutFacts::sized(4, align4),
            res_meta,
        ));
        table.set_specialized_enum_repr(
            opt_result_boundary,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        let mut drop_layout = LayoutFacts::sized(4, align4);
        drop_layout.drop = DropKind::Structural;
        table.insert(make_opt(
            opt_drop,
            13,
            ref_ty,
            drop_layout,
            EnumMeta::default(),
        ));
        table.set_specialized_enum_repr(
            opt_drop,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        assert_eq!(variant_shape(&table, opt_null, 1), Some(vec![ref_ty]));
        assert_eq!(variant_shape(&table, opt_null, 0), None);
        assert!(enum_shape(&table, opt_null).is_some());
        assert!(scalar_shape(&table, opt_null).is_none());

        assert_eq!(variant_shape(&table, opt_sentinel, 1), Some(vec![u32_ty]));
        assert!(enum_shape(&table, opt_sentinel).is_some());

        // Fail closed on non-None BoundaryKind and needs_drop.
        assert!(variant_shape(&table, opt_result_boundary, 1).is_none());
        assert!(enum_shape(&table, opt_result_boundary).is_none());
        assert!(variant_shape(&table, opt_drop, 1).is_none());
        assert!(enum_shape(&table, opt_drop).is_none());
        assert_eq!(
            variant_shape_allow_drop(&table, opt_drop, 1),
            Some(vec![ref_ty])
        );
    }
}
