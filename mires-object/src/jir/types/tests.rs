use std::num::NonZeroU64;
use std::sync::Arc;

use serde::Serialize;

use super::*;
use crate::index_vec::IndexVec;
use crate::jir::interns::StrId;
use crate::jir::semantic::{DefinitionId, DirectItemRef, ItemId};

fn descriptor(id: u128, kind: TypeKind, peeled: u128) -> TypeDescriptor {
    TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind,
        layout: LayoutFacts::default(),
        js: JsFacts::plain(TypeId(peeled)),
    }
}

#[test]
fn ptr_info_pointee_and_visit_types_handle_wrappers_and_cycles() {
    let mut table = TypeTable::new();
    // TypeId(1): i32
    table.insert(descriptor(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        1,
    ));
    // TypeId(2): &mut i32
    table.insert(descriptor(
        2,
        TypeKind::Reference {
            pointee: TypeId(1),
            mutable: true,
        },
        2,
    ));
    // TypeId(3): transparent wrapper peeling to *const Node (TypeId(4))
    table.insert(descriptor(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: vec![TypeId(5)],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: TypeId(4),
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
    ));
    // TypeId(4): *const Node (TypeId(5))
    table.insert(descriptor(
        4,
        TypeKind::RawPointer {
            pointee: TypeId(5),
            mutable: false,
        },
        4,
    ));
    // TypeId(5): recursive struct Node { val: i32, next: *const Node }
    table.insert(descriptor(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(1),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(StrId(2)),
                        ty: TypeId(1),
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(StrId(3)),
                        ty: TypeId(4),
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        5,
    ));

    assert_eq!(table.ptr_info(TypeId(1)), None);
    assert_eq!(table.ptr_info(TypeId(2)), Some((TypeId(1), true, false)));
    assert_eq!(table.pointee(TypeId(2)), Some(TypeId(1)));
    assert_eq!(table.ptr_info(TypeId(3)), Some((TypeId(5), false, true)));
    assert_eq!(table.pointee(TypeId(3)), Some(TypeId(5)));

    let mut without_ptrs = Vec::new();
    table.visit_types(TypeId(5), TypeWalk::ByValue, &mut |id| {
        without_ptrs.push(id)
    });
    assert_eq!(without_ptrs, vec![TypeId(5), TypeId(1), TypeId(4)]);

    let mut through_ptrs = Vec::new();
    table.visit_types(TypeId(3), TypeWalk::ThroughPointers, &mut |id| {
        through_ptrs.push(id)
    });
    assert_eq!(
        through_ptrs,
        vec![TypeId(3), TypeId(4), TypeId(5), TypeId(1)]
    );

    let mut with_args_3 = Vec::new();
    table.visit_types(TypeId(3), TypeWalk::WithAdtArgs, &mut |id| {
        with_args_3.push(id)
    });
    assert_eq!(
        with_args_3,
        vec![TypeId(3), TypeId(5), TypeId(1), TypeId(4)]
    );

    // An ADT with an unstored generic argument: `ThroughPointers` skips `args`, `WithAdtArgs` visits it.
    table.insert(descriptor(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 6,
            },
            args: vec![TypeId(2)],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(4),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        6,
    ));
    let mut skip_args = Vec::new();
    table.visit_types(TypeId(6), TypeWalk::ThroughPointers, &mut |id| {
        skip_args.push(id)
    });
    assert_eq!(skip_args, vec![TypeId(6)]);

    let mut with_args = Vec::new();
    table.visit_types(TypeId(6), TypeWalk::WithAdtArgs, &mut |id| {
        with_args.push(id)
    });
    assert_eq!(with_args, vec![TypeId(6), TypeId(2), TypeId(1)]);
}

#[test]
fn type_table_insert_remove_replace_and_canonical_wire_bytes() {
    let d1 = descriptor(1, TypeKind::Bool, 1);
    let d2 = descriptor(2, TypeKind::Char, 2);
    let d3 = descriptor(3, TypeKind::Never, 3);
    let d4 = descriptor(4, TypeKind::Str, 4);

    let mut forward = TypeTable::new();
    for d in [&d1, &d2, &d3, &d4] {
        assert!(forward.insert(d.clone()));
    }
    assert!(!forward.insert(d2.clone()));

    let mut reversed = TypeTable::new();
    for d in [&d4, &d3, &d2, &d1] {
        assert!(reversed.insert(d.clone()));
    }
    assert_eq!(forward, reversed);
    forward.verify().expect("forward verifies");
    reversed.verify().expect("reversed verifies");

    // Serialization produces identical sorted wire bytes regardless of insertion order.
    let bytes_fwd = postcard::to_allocvec(&forward).expect("serialize forward");
    let bytes_rev = postcard::to_allocvec(&reversed).expect("serialize reversed");
    assert_eq!(bytes_fwd, bytes_rev);

    let decoded: TypeTable = postcard::from_bytes(&bytes_rev).expect("deserialize");
    assert_eq!(decoded, forward);
    assert_eq!(
        decoded.ids().collect::<Vec<_>>(),
        vec![TypeId(1), TypeId(2), TypeId(3), TypeId(4)]
    );

    // Removing first, middle, last, and absent ids keeps index & entries consistent.
    assert!(!reversed.remove(TypeId(99)));
    assert!(reversed.remove(TypeId(4))); // index 0 -> swaps with last
    assert!(reversed.remove(TypeId(2))); // middle
    assert!(reversed.remove(TypeId(1))); // last
    assert_eq!(reversed.len(), 1);
    assert_eq!(reversed.get(TypeId(3)), Some(&d3));
    assert_eq!(reversed.get(TypeId(4)), None);
    reversed.verify().expect("after removes");

    // Replace updates existing or inserts missing.
    let mut d3_updated = d3.clone();
    d3_updated.kind = TypeKind::Opaque;
    reversed.replace(d3_updated.clone());
    assert_eq!(reversed.get(TypeId(3)), Some(&d3_updated));
    reversed.replace(d1.clone());
    assert_eq!(reversed.len(), 2);
    assert_eq!(reversed.get(TypeId(1)), Some(&d1));
    reversed.verify().expect("after replace");

    // `from_vec` deduplicates keeping first occurrence.
    let deduped = TypeTable::from_vec(vec![d3.clone(), d1.clone(), d3_updated]);
    assert_eq!(deduped.len(), 2);
    assert_eq!(deduped.get(TypeId(3)), Some(&d3));
    assert_eq!(deduped.get(TypeId(1)), Some(&d1));
    deduped.verify().expect("deduped verifies");
}

#[test]
fn layout_shape_and_drop_kind_derive_queries_consistently() {
    let zst = LayoutFacts::zst();
    assert_eq!(zst.size(), Some(0));
    assert_eq!(zst.unsized_prefix(), None);
    assert_eq!(zst.align(), Some(1));
    assert!(zst.is_sized());
    assert!(zst.is_zst());
    assert!(zst.is_1zst());
    assert!(!zst.needs_drop());
    assert!(!zst.has_own_drop());

    let aligned_zst = LayoutFacts::sized(0, NonZeroU64::new(8).unwrap());
    assert!(aligned_zst.is_zst());
    assert!(!aligned_zst.is_1zst());

    let unsized_tail =
        LayoutFacts::unsized_layout(12, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own);
    assert_eq!(unsized_tail.size(), None);
    assert_eq!(unsized_tail.unsized_prefix(), Some(12));
    assert_eq!(unsized_tail.align(), Some(4));
    assert!(!unsized_tail.is_sized());
    assert!(!unsized_tail.is_zst());
    assert!(unsized_tail.needs_drop());
    assert!(unsized_tail.has_own_drop());

    let unknown_sized = LayoutFacts::unknown(true).with_drop(DropKind::Structural);
    assert_eq!(unknown_sized.size(), None);
    assert_eq!(unknown_sized.align(), None);
    assert!(unknown_sized.is_sized());
    assert!(!unknown_sized.is_zst());
    assert!(unknown_sized.needs_drop());
    assert!(!unknown_sized.has_own_drop());
}

#[test]
fn specialized_enum_repr_overlay_never_serializes_and_derives_primitive_enum() {
    let mut table = TypeTable::new();
    let mut opt = descriptor(
        1,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(1),
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        1,
    );
    opt.layout = LayoutFacts::sized(1, NonZeroU64::MIN);
    opt.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    table.insert(opt);

    assert_eq!(
        table.enum_repr(TypeId(1)),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    );
    assert!(!table.is_primitive_enum(TypeId(1)));
    assert_eq!(
        table.variant(TypeId(1), VariantIdx(1)).unwrap().name,
        StrId(1)
    );
    assert!(table.variant(TypeId(1), VariantIdx(2)).is_none());

    // Install link-time specialization in the non-serialized overlay.
    table.set_specialized_enum_repr(TypeId(1), SpecializedEnumRepr::IntTag { fieldless: true });
    table.set_sentinel_none(Some("$sn".to_owned()));
    assert_eq!(
        table.enum_repr(TypeId(1)),
        Some(EnumRepr::Specialized(SpecializedEnumRepr::IntTag {
            fieldless: true
        }))
    );
    assert!(table.is_primitive_enum(TypeId(1)));

    // Round-tripping through postcard strips the link-time overlay cleanly.
    let bytes = postcard::to_allocvec(&table).expect("serialize type table");
    let decoded: TypeTable = postcard::from_bytes(&bytes).expect("deserialize type table");
    assert_eq!(
        decoded.enum_repr(TypeId(1)),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    );
    assert!(!decoded.is_primitive_enum(TypeId(1)));
    assert_eq!(decoded.sentinel_none(), None);
    assert_eq!(decoded.specialized_enum_repr(TypeId(1)), None);
}

#[test]
fn export_schema_rejects_duplicate_keys_on_construction_and_deserialization() {
    let def_ref = DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        },
        link_name: StrId(9),
    };
    let schema = ExportSchema::try_new(
        vec![(VariantIdx(1), StrId(10)), (VariantIdx(0), StrId(11))],
        vec![
            (
                VariantIdx(0),
                FieldIdx(0),
                ExportFieldPolicy::Wire {
                    rename: Some(StrId(2)),
                    default: ExportFieldDefault::Default(Some(def_ref)),
                    skip_if_none: true,
                },
            ),
            (
                VariantIdx(0),
                FieldIdx(1),
                ExportFieldPolicy::Omit {
                    default_fn: Some(def_ref),
                },
            ),
        ],
    )
    .expect("unique keys verify");
    assert_eq!(
        schema.variant_names(),
        &[(VariantIdx(1), StrId(10)), (VariantIdx(0), StrId(11))]
    );
    assert_eq!(
        schema
            .field(VariantIdx(0), FieldIdx(0))
            .and_then(ExportFieldPolicy::rename),
        Some(StrId(2))
    );
    assert!(schema
        .field(VariantIdx(0), FieldIdx(1))
        .is_some_and(ExportFieldPolicy::is_omit));

    let wire = postcard::to_allocvec(&schema).unwrap();
    let decoded: ExportSchema = postcard::from_bytes(&wire).unwrap();
    assert_eq!(decoded, schema);

    // Duplicate variant rename fails on construction and checked Deserialize.
    assert!(ExportSchema::try_new(
        vec![(VariantIdx(0), StrId(1)), (VariantIdx(0), StrId(2))],
        Vec::new()
    )
    .is_err());
    #[derive(Serialize)]
    struct ForgedExportSchema {
        variant_names: Vec<(VariantIdx, StrId)>,
        fields: Vec<(VariantIdx, FieldIdx, ExportFieldPolicy)>,
    }
    let dup_wire = postcard::to_allocvec(&ForgedExportSchema {
        variant_names: vec![(VariantIdx(0), StrId(1)), (VariantIdx(0), StrId(2))],
        fields: Vec::new(),
    })
    .unwrap();
    assert!(postcard::from_bytes::<ExportSchema>(&dup_wire).is_err());

    // Duplicate (variant, field) entry fails.
    assert!(ExportSchema::try_new(
        Vec::new(),
        vec![
            (
                VariantIdx(0),
                FieldIdx(0),
                ExportFieldPolicy::Omit { default_fn: None }
            ),
            (
                VariantIdx(0),
                FieldIdx(0),
                ExportFieldPolicy::Omit { default_fn: None }
            ),
        ],
    )
    .is_err());
    // Duplicate wire rename within the same variant fails.
    assert!(ExportSchema::try_new(
        Vec::new(),
        vec![
            (
                VariantIdx(0),
                FieldIdx(0),
                ExportFieldPolicy::Wire {
                    rename: Some(StrId(5)),
                    default: ExportFieldDefault::Required,
                    skip_if_none: false,
                },
            ),
            (
                VariantIdx(0),
                FieldIdx(1),
                ExportFieldPolicy::Wire {
                    rename: Some(StrId(5)),
                    default: ExportFieldDefault::Required,
                    skip_if_none: false,
                },
            ),
        ],
    )
    .is_err());
}

#[test]
fn sig_abi_rust_call_carries_spread_arity() {
    let rust_sig = SigDescriptor {
        inputs: vec![TypeId(1)],
        output: TypeId(2),
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: true,
    };
    assert_eq!(rust_sig.spread_arity(), None);

    let call_sig = SigDescriptor {
        inputs: vec![TypeId(1), TypeId(2)],
        output: TypeId(3),
        abi: SigAbi::RustCall {
            spread_arity: Some(2),
        },
        track_caller: false,
        unwind: true,
    };
    assert_eq!(call_sig.spread_arity(), Some(2));
    let encoded = postcard::to_allocvec(&call_sig).expect("encode sig");
    let decoded: SigDescriptor = postcard::from_bytes(&encoded).expect("decode sig");
    assert_eq!(decoded, call_sig);
}

#[test]
fn type_table_truncate_restores_entries_index_overlays_and_sentinel() {
    let mut table = TypeTable::new();
    table.insert(descriptor(1, TypeKind::Bool, 1));
    table.insert(descriptor(2, TypeKind::Char, 2));
    table.set_specialized_enum_repr(TypeId(2), SpecializedEnumRepr::IntTag { fieldless: true });

    let expected = table.clone();
    let mark = table.len();

    table.insert(descriptor(3, TypeKind::Never, 3));
    table.insert(descriptor(4, TypeKind::Str, 4));
    table.set_specialized_enum_repr(
        TypeId(4),
        SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        },
    );
    table.set_sentinel_none(Some("$sn".to_owned()));
    assert_eq!(table.len(), 4);
    assert_eq!(table.sentinel_none(), Some("$sn"));

    table.truncate(mark, true);
    assert_eq!(table, expected);
    assert_eq!(table.len(), 2);
    assert_eq!(table.get(TypeId(3)), None);
    assert_eq!(table.get(TypeId(4)), None);
    assert_eq!(table.specialized_enum_repr(TypeId(4)), None);
    assert_eq!(
        table.specialized_enum_repr(TypeId(2)),
        Some(SpecializedEnumRepr::IntTag { fieldless: true })
    );
    assert_eq!(table.sentinel_none(), None);
    table.verify().expect("truncated type table verifies");

    // When sentinel_none was already set before the checkpoint, `clear_sentinel = false` preserves it.
    table.set_sentinel_none(Some("$existing".to_owned()));
    let expected_with_sentinel = table.clone();
    table.insert(descriptor(5, TypeKind::Opaque, 5));
    table.truncate(mark, false);
    assert_eq!(table, expected_with_sentinel);
    assert_eq!(table.sentinel_none(), Some("$existing"));
    table
        .verify()
        .expect("truncated type table with preserved sentinel verifies");
}

#[test]
fn type_table_cow_clone_overrides_and_delta_truncate() {
    let mut base = TypeTable::new();
    base.insert(descriptor(1, TypeKind::Bool, 1));
    base.insert(descriptor(2, TypeKind::Char, 2));
    base.insert(descriptor(3, TypeKind::Never, 3));

    // Cloning shares the same Arc<TypeTableBase> in O(1).
    let mut overlay = base.clone();
    assert!(Arc::ptr_eq(&base.base, &overlay.base));
    assert!(overlay.extra.is_empty());
    assert!(overlay.overrides.is_none());
    assert!(overlay.override_bits.is_empty());

    // Inserting into a shared clone appends to `extra` without detaching `base`.
    assert!(!overlay.insert(descriptor(2, TypeKind::Str, 2)));
    assert!(overlay.insert(descriptor(4, TypeKind::Str, 4)));
    assert!(Arc::ptr_eq(&base.base, &overlay.base));
    assert_eq!(base.len(), 3);
    assert_eq!(base.get(TypeId(4)), None);
    assert_eq!(overlay.len(), 4);
    assert_eq!(overlay.extra.len(), 1);
    assert_eq!(
        overlay.iter_from(2).map(|d| d.id).collect::<Vec<_>>(),
        vec![TypeId(3), TypeId(4)]
    );
    assert_eq!(
        overlay.iter_from(3).map(|d| d.id).collect::<Vec<_>>(),
        vec![TypeId(4)]
    );

    // Mutating a shared base entry via `get_mut` writes into `overrides` without touching `base`.
    let d2 = overlay.get_mut(TypeId(2)).expect("base entry exists");
    d2.js.is_indirect = true;
    assert!(Arc::ptr_eq(&base.base, &overlay.base));
    assert!(!base.get(TypeId(2)).unwrap().js.is_indirect);
    assert!(overlay.get(TypeId(2)).unwrap().js.is_indirect);
    assert_eq!(overlay.overrides.as_ref().map(|m| m.len()), Some(1));
    assert!(overlay.has_override(1));
    assert!(!overlay.has_override(0));

    // `iter()` and `get_at()` yield overridden descriptors at their deterministic base positions.
    let iterated: Vec<(TypeId, bool)> = overlay.iter().map(|d| (d.id, d.js.is_indirect)).collect();
    assert_eq!(
        iterated,
        vec![
            (TypeId(1), false),
            (TypeId(2), true),
            (TypeId(3), false),
            (TypeId(4), false),
        ]
    );
    let reversed_iter: Vec<(TypeId, bool)> = overlay
        .iter()
        .rev()
        .map(|d| (d.id, d.js.is_indirect))
        .collect();
    assert_eq!(
        reversed_iter,
        vec![
            (TypeId(4), false),
            (TypeId(3), false),
            (TypeId(2), true),
            (TypeId(1), false),
        ]
    );
    assert!(overlay.get_at(1).unwrap().js.is_indirect);
    assert_eq!(overlay.get_at(3).unwrap().id, TypeId(4));
    overlay
        .verify()
        .expect("overlay with overrides and extra verifies");

    // Postcard Serialize/Deserialize roundtrips identically and flattens overrides + extra.
    let wire = postcard::to_allocvec(&overlay).expect("serialize overlay TypeTable");
    let decoded: TypeTable = postcard::from_bytes(&wire).expect("deserialize overlay TypeTable");
    assert_eq!(decoded, overlay);
    assert!(decoded.get(TypeId(2)).unwrap().js.is_indirect);
    assert_eq!(decoded.len(), 4);
    assert!(decoded.overrides.is_none());
    assert!(decoded.override_bits.is_empty());
    assert!(decoded.extra.is_empty());
    decoded.verify().expect("decoded verifies");

    // Delta truncation drops only `extra` without detaching `base` or disturbing `overrides`.
    overlay.set_specialized_enum_repr(TypeId(4), SpecializedEnumRepr::IntTag { fieldless: true });
    overlay.truncate(3, false);
    assert!(Arc::ptr_eq(&base.base, &overlay.base));
    assert!(overlay.extra.is_empty());
    assert_eq!(overlay.len(), 3);
    assert_eq!(overlay.get(TypeId(4)), None);
    assert_eq!(overlay.specialized_enum_repr(TypeId(4)), None);
    assert!(overlay.get(TypeId(2)).unwrap().js.is_indirect);
    assert!(!base.get(TypeId(2)).unwrap().js.is_indirect);
    overlay
        .verify()
        .expect("overlay after delta truncate verifies");
}

#[test]
fn type_table_override_bits_multilimb_compact_base_and_o1_arc_cloning() {
    let mut base = TypeTable::new();
    // > 128 entries to exercise 3 64-bit bitset words (indices 0, 63, 64, 129).
    for i in 1u128..=135 {
        let high_entropy = (i.wrapping_mul(0x9e37_79b9_7f4a_7c15_u128) << 64) ^ i;
        assert!(base.insert(descriptor(high_entropy, TypeKind::Bool, high_entropy)));
    }
    let id_at = |idx: usize| base.get_at(idx).expect("in bounds").id;

    // Clean compact_base on shared table is a no-op (keeps Arc shared).
    let mut overlay = base.clone();
    overlay.compact_base();
    assert!(Arc::ptr_eq(&base.base, &overlay.base));

    // Override entries spanning word boundaries (0, 63, 64, 129) via get_mut & replace.
    let mutated_indices = [0usize, 63, 64, 129];
    overlay.get_mut(id_at(0)).unwrap().js.is_indirect = true;
    overlay.get_mut(id_at(63)).unwrap().js.is_indirect = true;
    let mut replaced_64 = overlay.get(id_at(64)).unwrap().clone();
    replaced_64.js.is_indirect = true;
    overlay.replace(replaced_64);
    overlay.get_mut(id_at(129)).unwrap().js.is_indirect = true;
    assert_eq!(overlay.override_bits.len(), 135usize.div_ceil(64));
    assert!(Arc::ptr_eq(&base.base, &overlay.base));

    // Also append extra entries and attach specialized enum repr + sentinel.
    let extra_id = TypeId(0xdead_beef_cafe_babe_1234_5678_9abc_def0);
    assert!(overlay.insert(descriptor(extra_id.0, TypeKind::Char, extra_id.0)));
    overlay.set_specialized_enum_repr(id_at(64), SpecializedEnumRepr::IntTag { fieldless: true });
    overlay.set_sentinel_none(Some("$sn".to_owned()));

    // Cloning shares base, overrides, and specialized_enum_reprs Arcs in O(1).
    let shared_clone = overlay.clone();
    assert!(Arc::ptr_eq(&overlay.base, &shared_clone.base));
    assert!(Arc::ptr_eq(
        overlay.overrides.as_ref().unwrap(),
        shared_clone.overrides.as_ref().unwrap()
    ));
    assert!(Arc::ptr_eq(
        overlay.specialized_enum_reprs.as_ref().unwrap(),
        shared_clone.specialized_enum_reprs.as_ref().unwrap()
    ));
    assert_eq!(overlay, shared_clone);

    // Verify override_bits hit/miss on get(), get_at(), iter(), iter().rev(), and iter_from().
    for idx in 0..135 {
        let expected = mutated_indices.contains(&idx);
        let id = id_at(idx);
        assert_eq!(overlay.get(id).unwrap().js.is_indirect, expected);
        assert_eq!(overlay.get_at(idx).unwrap().js.is_indirect, expected);
        assert!(!base.get(id).unwrap().js.is_indirect);
    }
    assert_eq!(overlay.get(extra_id).unwrap().kind, TypeKind::Char);
    assert_eq!(
        overlay.iter().map(|d| d.js.is_indirect).collect::<Vec<_>>(),
        overlay
            .iter()
            .rev()
            .map(|d| d.js.is_indirect)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
    );
    assert!(overlay.iter_from(63).next().unwrap().js.is_indirect);
    assert!(overlay.iter_from(64).next().unwrap().js.is_indirect);
    assert!(!overlay.iter_from(65).next().unwrap().js.is_indirect);
    overlay.verify().expect("multi-limb overlay verifies");

    // compact_base flattens overrides + extra into a fresh clean base while preserving
    // specialized_enum_reprs, sentinel_none, and leaving both `base` and `shared_clone` intact.
    overlay.compact_base();
    assert!(!Arc::ptr_eq(&base.base, &overlay.base));
    assert!(overlay.overrides.is_none());
    assert!(overlay.override_bits.is_empty());
    assert!(overlay.extra.is_empty());
    assert!(overlay.extra_by_id.is_empty());
    assert_eq!(overlay.len(), 136);
    assert_eq!(overlay, shared_clone);
    assert_eq!(
        overlay.specialized_enum_repr(id_at(64)),
        Some(SpecializedEnumRepr::IntTag { fieldless: true })
    );
    assert_eq!(overlay.sentinel_none(), Some("$sn"));
    for idx in 0..135 {
        let expected = mutated_indices.contains(&idx);
        assert_eq!(overlay.get(id_at(idx)).unwrap().js.is_indirect, expected);
        assert!(!base.get(id_at(idx)).unwrap().js.is_indirect);
    }
    assert_eq!(overlay.get(extra_id).unwrap().kind, TypeKind::Char);
    overlay.verify().expect("compacted table verifies");
    shared_clone.verify().expect("shared clone still verifies");
}

#[test]
fn is_primitive_enum_handles_baseline_zst_and_specialized_reprs_in_one_lookup() {
    let mut table = TypeTable::new();
    let make_enum = |id: u128, layout: LayoutFacts, repr: Option<WireEnumRepr>| {
        let mut d = descriptor(id, TypeKind::Opaque, id);
        d.layout = layout;
        if let Some(repr) = repr {
            d.js.shape = JsShape::Enum(repr);
        }
        d
    };
    let sized = LayoutFacts::sized(1, NonZeroU64::MIN);
    table.insert(make_enum(
        1,
        sized,
        Some(WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        }),
    ));
    table.insert(make_enum(
        2,
        sized,
        Some(WireEnumRepr::Tag { fieldless: true }),
    ));
    table.insert(make_enum(
        3,
        sized,
        Some(WireEnumRepr::Tag { fieldless: false }),
    ));
    table.insert(make_enum(
        4,
        LayoutFacts::zst(),
        Some(WireEnumRepr::Tag { fieldless: true }),
    ));
    table.insert(make_enum(5, sized, None));

    assert!(table.is_primitive_enum(TypeId(1)));
    assert!(table.is_primitive_enum(TypeId(2)));
    assert!(!table.is_primitive_enum(TypeId(3)));
    assert!(!table.is_primitive_enum(TypeId(4)));
    assert!(!table.is_primitive_enum(TypeId(5)));
    assert!(!table.is_primitive_enum(TypeId(999)));

    // Specializing a non-primitive enum to fieldless IntTag flips it to primitive;
    // specializing a primitive enum to NullNiche flips it to non-primitive; ZST stays false.
    table.set_specialized_enum_repr(TypeId(3), SpecializedEnumRepr::IntTag { fieldless: true });
    table.set_specialized_enum_repr(
        TypeId(2),
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    table.set_specialized_enum_repr(TypeId(4), SpecializedEnumRepr::IntTag { fieldless: true });

    assert!(table.is_primitive_enum(TypeId(1)));
    assert!(!table.is_primitive_enum(TypeId(2)));
    assert!(table.is_primitive_enum(TypeId(3)));
    assert!(!table.is_primitive_enum(TypeId(4)));
    assert!(!table.is_primitive_enum(TypeId(5)));

    // Clearing specialization restores baseline behavior and frees the overlay map when empty.
    table.clear_specialized_enum_repr(TypeId(3));
    table.clear_specialized_enum_repr(TypeId(2));
    table.clear_specialized_enum_repr(TypeId(4));
    assert!(table.specialized_enum_reprs.is_none());
    assert!(table.is_primitive_enum(TypeId(2)));
    assert!(!table.is_primitive_enum(TypeId(3)));
}

#[test]
fn verify_descriptor_rejects_duplicate_named_field_keys_in_struct_and_enum_variant() {
    let def = DefinitionId {
        crate_id: 1,
        local_hash: 42,
    };
    let make_field = |key: FieldKey, offset: u64| FieldDescriptor {
        key,
        ty: TypeId(1),
        offset,
    };

    // Struct with distinct names and transparent fields verifies.
    let mut ok_struct = TypeTable::new();
    ok_struct.insert(descriptor(1, TypeKind::Bool, 1));
    ok_struct.insert(descriptor(
        2,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![
                    make_field(FieldKey::Name(StrId(1)), 0),
                    make_field(FieldKey::Name(StrId(2)), 1),
                    make_field(FieldKey::Transparent, 2),
                    make_field(FieldKey::Transparent, 2),
                ]),
                meta: StructMeta::default(),
            },
        },
        2,
    ));
    ok_struct.verify().expect("unique struct field keys verify");

    // Struct with duplicate `FieldKey::Name` is rejected (both small <=16 and large >16 paths).
    for count in [2usize, 20usize] {
        let mut dup_struct = TypeTable::new();
        dup_struct.insert(descriptor(1, TypeKind::Bool, 1));
        let mut fields: IndexVec<FieldIdx, FieldDescriptor> = (0..count - 1)
            .map(|i| make_field(FieldKey::Name(StrId(i as u32 + 1)), i as u64))
            .collect();
        fields.push(make_field(FieldKey::Name(StrId(1)), count as u64));
        dup_struct.insert(descriptor(
            2,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields,
                    meta: StructMeta::default(),
                },
            },
            2,
        ));
        let err = dup_struct
            .verify()
            .expect_err("duplicate struct field name must fail verify");
        assert!(err.to_string().contains("duplicate field name"), "{err}");
    }

    // Enum sharing field names across DIFFERENT variants verifies; duplicate within ONE fails.
    let mut ok_enum = TypeTable::new();
    ok_enum.insert(descriptor(1, TypeKind::Bool, 1));
    ok_enum.insert(descriptor(
        2,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(10),
                        fields: IndexVec::from(vec![make_field(FieldKey::Name(StrId(1)), 0)]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(11),
                        fields: IndexVec::from(vec![make_field(FieldKey::Name(StrId(1)), 0)]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        2,
    ));
    ok_enum
        .verify()
        .expect("shared field names across distinct enum variants verify");

    let mut dup_enum = TypeTable::new();
    dup_enum.insert(descriptor(1, TypeKind::Bool, 1));
    dup_enum.insert(descriptor(
        2,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![VariantDescriptor {
                    name: StrId(10),
                    fields: IndexVec::from(vec![
                        make_field(FieldKey::Name(StrId(7)), 0),
                        make_field(FieldKey::Name(StrId(7)), 1),
                    ]),
                    logical_discr: 0,
                }]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        2,
    ));
    let err = dup_enum
        .verify()
        .expect_err("duplicate enum variant field name must fail verify");
    assert!(err.to_string().contains("duplicate field name"), "{err}");
}

#[test]
fn js_shape_and_struct_meta_invariants_are_enforced() {
    let def = DefinitionId {
        crate_id: 2,
        local_hash: 9,
    };
    let mut table = TypeTable::new();
    table.insert(descriptor(1, TypeKind::Bool, 1));

    // Struct with PositionalFields duplicated in JsShape must fail verify.
    let mut bad_dup = descriptor(
        2,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(StrId(1)),
                    ty: TypeId(1),
                    offset: 0,
                }]),
                meta: StructMeta {
                    well_known: Some(WellKnownAdt::PanicInfo),
                    ..StructMeta::default()
                },
            },
        },
        2,
    );
    assert_eq!(bad_dup.well_known(), Some(WellKnownAdt::PanicInfo));
    assert_eq!(bad_dup.aggregate_fields().len(), 1);
    bad_dup.js.shape = JsShape::PositionalFields(IndexVec::new());
    table.insert(bad_dup);
    assert!(table.verify().is_err());

    // `WellKnownAdt` is append-only in postcard wire order (`PanicInfo = 0`, `TwoWaySearcher = 1`,
    // `RawVec = 2`, `RawVecInner = 3`).
    for (idx, expected) in [
        (0u8, WellKnownAdt::PanicInfo),
        (1u8, WellKnownAdt::TwoWaySearcher),
        (2u8, WellKnownAdt::RawVec),
        (3u8, WellKnownAdt::RawVecInner),
    ] {
        let bytes = postcard::to_allocvec(&expected).expect("serialize WellKnownAdt");
        assert_eq!(bytes, vec![idx]);
        let decoded: WellKnownAdt = postcard::from_bytes(&bytes).expect("deserialize WellKnownAdt");
        assert_eq!(decoded, expected);
    }

    // Non-coroutine with JsShape::Coroutine must fail verify.
    let mut bad_coro_shape = TypeTable::new();
    bad_coro_shape.insert(descriptor(1, TypeKind::Bool, 1));
    let mut s = descriptor(
        2,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: StrId(0),
                fields: IndexVec::new(),
                opaque: true,
            },
        },
        2,
    );
    assert_eq!(s.boundary_kind(), BoundaryKind::Opaque);
    s.js.shape = JsShape::Coroutine {
        upvar_fields: IndexVec::new(),
    };
    bad_coro_shape.insert(s);
    assert!(bad_coro_shape.verify().is_err());

    // Conflicting heap allocators between StructCandidate and StructBoundaryKind must fail verify.
    let mut bad_alloc = TypeTable::new();
    bad_alloc.insert(descriptor(1, TypeKind::Bool, 1));
    bad_alloc.insert(descriptor(
        2,
        TypeKind::Adt {
            def,
            args: vec![TypeId(1)],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Custom),
                    ..StructMeta::default()
                },
            },
        },
        2,
    ));
    assert!(bad_alloc.verify().is_err());
}

#[test]
fn tagged_int_repr_and_zero_niche_u32_checked_invariants() {
    use super::{
        TaggedIntPayloadKind as K, TaggedIntRepr, TaggedIntVariant as V, MAX_TAGGED_INT_VARIANTS,
    };

    // Checked construction rejects invalid variant counts, Unit-with-payload, and all-unit enums.
    assert!(V::payload(K::Unit, FieldIdx(0)).is_none());
    assert!(V::payload(K::U32, FieldIdx(u32::from(u16::MAX) + 1)).is_none());
    assert!(TaggedIntRepr::try_new(&[]).is_none());
    assert!(TaggedIntRepr::try_new(&[V::payload(K::U32, FieldIdx(0)).unwrap()]).is_none());
    assert!(TaggedIntRepr::try_new(&[V::unit(), V::unit()]).is_none());

    let small2 = TaggedIntRepr::try_new(&[V::unit(), V::payload(K::I16, FieldIdx(0)).unwrap()])
        .expect("2-variant small TaggedInt");
    assert_eq!(small2.len(), 2);
    assert_eq!(small2.stride(), 2);
    assert_eq!(small2.shift(), 1);
    assert_eq!(small2.mask(), 1);
    assert!(!small2.is_wide32());
    assert_eq!(small2.variant(VariantIdx(0)).unwrap().field_idx(), None);
    assert_eq!(
        small2.variant(VariantIdx(1)).unwrap().field_idx(),
        Some(FieldIdx(0))
    );
    assert!(small2.variant(VariantIdx(2)).is_none());

    let wide2 = TaggedIntRepr::try_new(&[
        V::payload(K::U32, FieldIdx(0)).unwrap(),
        V::payload(K::U32, FieldIdx(0)).unwrap(),
    ])
    .expect("2-variant wide32 TaggedInt");
    assert_eq!(wide2.stride(), 2);
    assert_eq!(wide2.shift(), 1);
    assert_eq!(wide2.mask(), 1);
    assert!(wide2.is_wide32());

    let mut max_entries = [V::unit(); MAX_TAGGED_INT_VARIANTS];
    max_entries[15] = V::payload(K::Char, FieldIdx(2)).unwrap();
    let max_repr = TaggedIntRepr::try_new(&max_entries).expect("16-variant TaggedInt");
    assert_eq!(max_repr.len(), 16);
    assert_eq!(max_repr.stride(), 16);
    assert_eq!(max_repr.shift(), 4);
    assert_eq!(max_repr.mask(), 15);
    assert!(!max_repr.is_wide32());

    let too_many = [V::payload(K::U8, FieldIdx(0)).unwrap(); MAX_TAGGED_INT_VARIANTS + 1];
    assert!(TaggedIntRepr::try_new(&too_many).is_none());

    // ZeroNicheU32 integrates with niche_variants() and is_zero_niche_u32().
    let zn = SpecializedEnumRepr::ZeroNicheU32 {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
        some_field: FieldIdx(1),
    };
    assert!(zn.is_zero_niche_u32());
    assert_eq!(
        zn.niche_variants(),
        Some((VariantIdx(0), VariantIdx(1), FieldIdx(1)))
    );
    assert!(EnumRepr::from(zn).is_null_or_sentinel_niche());
    assert!(EnumRepr::from(zn).is_zero_niche_u32());
    assert!(!EnumRepr::from(zn).is_primitive());
    assert_eq!(
        EnumRepr::from(SpecializedEnumRepr::TaggedInt(wide2)).tagged_int(),
        Some(wide2)
    );
    assert!(!EnumRepr::from(SpecializedEnumRepr::TaggedInt(wide2)).is_null_or_sentinel_niche());
}
