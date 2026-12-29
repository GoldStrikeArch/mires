use std::collections::BTreeMap;

use crate::item::{JsName, LinkItem};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::types::{
    EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntRepr, IntWidth, JsFacts, LayoutFacts,
    NominalAbi, PinnedBoundary, RepresentationCandidate, TypeDescriptor, VariantDescriptor,
};

use super::clone_helpers::{
    build_clone_helper_lowering, build_large_enum_clone_lowering, nested_clone_from_mask,
    parse_large_enum_clone_helper_name,
};
use super::*;

fn mk_u32(id: TypeId) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            is_freeze: false,
        },
    }
}

fn mk_zst(id: TypeId) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

fn mk_arr(id: TypeId, elem: TypeId, len: u64) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Array {
            element: elem,
            length: len,
        },
        layout: LayoutFacts::sized(4 * len, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

fn mk_struct(
    interns: &mut Interns,
    id: TypeId,
    hash: u64,
    fields: &[(&str, TypeId)],
    candidate: RepresentationCandidate,
) -> TypeDescriptor {
    let vname = interns.intern_str("S");
    let fdescs: Vec<FieldDescriptor> = fields
        .iter()
        .enumerate()
        .map(|(i, (k, ty))| FieldDescriptor {
            key: FieldKey::Name(interns.intern_str(k)),
            ty: *ty,
            offset: (i * 4) as u64,
        })
        .collect();
    let struct_candidate = match candidate {
        RepresentationCandidate::None => mires_object::jir::types::StructCandidate::None,
        RepresentationCandidate::String => mires_object::jir::types::StructCandidate::String,
        RepresentationCandidate::Vec => mires_object::jir::types::StructCandidate::Vec(
            mires_object::jir::types::HeapAllocator::Global,
        ),
        RepresentationCandidate::Box => mires_object::jir::types::StructCandidate::Box(
            mires_object::jir::types::HeapAllocator::Global,
        ),
        other => panic!("unsupported test RepresentationCandidate: {other:?}"),
    };
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: vname,
                fields: mires_object::index_vec::IndexVec::from(fdescs),
                meta: mires_object::jir::types::StructMeta {
                    candidate: struct_candidate,
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

fn mk_int_tag_enum(
    interns: &mut Interns,
    id: TypeId,
    hash: u64,
    variants_spec: &[(&str, &[(&str, TypeId)])],
) -> TypeDescriptor {
    let variants: Vec<_> = variants_spec
        .iter()
        .enumerate()
        .map(|(vi, (vname, fields))| VariantDescriptor {
            name: interns.intern_str(vname),
            fields: mires_object::index_vec::IndexVec::from(
                fields
                    .iter()
                    .enumerate()
                    .map(|(fi, (k, ty))| FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str(k)),
                        ty: *ty,
                        offset: 4 + (fi * 4) as u64,
                    })
                    .collect::<Vec<_>>(),
            ),
            logical_discr: vi as i128,
        })
        .collect();
    interns.types.set_specialized_enum_repr(
        id,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(variants),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
            ),
            is_freeze: false,
        },
    }
}

#[test]
fn uniform_int_tag_keys_covers_2_to_12_keys_and_skips_zst() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let zst_ty = TypeId(2);
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(mk_zst(zst_ty));

    // 2-variant enum with a ZST field on variant 0 and scalar on variant 1.
    let e2 = TypeId(10);
    let d2 = mk_int_tag_enum(
        &mut interns,
        e2,
        10,
        &[("A", &[("_0", u32_ty), ("_z", zst_ty)]), ("B", &[])],
    );
    interns.intern_type(d2);
    assert_eq!(
        uniform_int_tag_keys(&interns.types, &interns, e2),
        Some(vec!["_0".to_owned()])
    );

    // Padding drops pure ZST key `_z: undefined` and pads absent `_0` with Smi `0`.
    let padded_a = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e2,
        jsast::object_of(vec![
            (TAG, jsast::num(0)),
            ("_0", jsast::id("x")),
            ("_z", jsast::undefined()),
        ]),
    );
    assert_eq!(jsast::expr_to_string(&padded_a), "{ TAG: 0, _0: x }");
    let padded_b = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e2,
        jsast::object_of(vec![(TAG, jsast::num(1))]),
    );
    assert_eq!(jsast::expr_to_string(&padded_b), "{ TAG: 1, _0: 0 }");

    // Float-only uniform key `_0$f` pads absent variants with `-0` (V8 Double repr),
    // while Smi-only sibling key `_0` pads with `0` (V8 Smi repr).
    let f64_ty = TypeId(3);
    interns.intern_type(TypeDescriptor {
        id: f64_ty,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: f64_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let e_float = TypeId(15);
    let d_float = mk_int_tag_enum(
        &mut interns,
        e_float,
        15,
        &[("F64", &[("_0$f", f64_ty)]), ("U64", &[("_0", u32_ty)])],
    );
    interns.intern_type(d_float);
    assert!(is_pure_float_enum_key(
        &interns.types,
        &interns,
        e_float,
        "_0$f"
    ));
    assert!(!is_pure_float_enum_key(
        &interns.types,
        &interns,
        e_float,
        "_0"
    ));
    let padded_f = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e_float,
        jsast::object_of(vec![(TAG, jsast::num(0)), ("_0$f", jsast::id("x"))]),
    );
    assert_eq!(
        jsast::expr_to_string(&padded_f),
        "{ TAG: 0, _0$f: x, _0: 0 }"
    );
    let padded_u = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e_float,
        jsast::object_of(vec![(TAG, jsast::num(1)), ("_0", jsast::id("b"))]),
    );
    assert_eq!(
        jsast::expr_to_string(&padded_u),
        "{ TAG: 1, _0$f: -0, _0: b }"
    );
    let fresh_f =
        fresh_container_for(&interns.types, &interns, e_float, true).expect("fresh enum container");
    assert_eq!(
        jsast::expr_to_string(&fresh_f),
        "{ TAG: 0, _0$f: -0, _0: 0 }"
    );

    // 12-key enum is accepted; 13-key enum is rejected.
    let keys12: Vec<String> = (0..12).map(|i| format!("k{i}")).collect();
    let fields12: Vec<(&str, TypeId)> = keys12.iter().map(|k| (k.as_str(), u32_ty)).collect();
    let e12 = TypeId(11);
    let d12 = mk_int_tag_enum(&mut interns, e12, 11, &[("Big", &fields12), ("Empty", &[])]);
    interns.intern_type(d12);
    assert_eq!(
        uniform_int_tag_keys(&interns.types, &interns, e12).map(|v| v.len()),
        Some(12)
    );

    let keys13: Vec<String> = (0..13).map(|i| format!("k{i}")).collect();
    let fields13: Vec<(&str, TypeId)> = keys13.iter().map(|k| (k.as_str(), u32_ty)).collect();
    let e13 = TypeId(12);
    let d13 = mk_int_tag_enum(
        &mut interns,
        e13,
        12,
        &[("TooBig", &fields13), ("Empty", &[])],
    );
    interns.intern_type(d13);
    assert_eq!(uniform_int_tag_keys(&interns.types, &interns, e13), None);

    // `__proto__` field is rejected.
    let e_proto = TypeId(13);
    let d_proto = mk_int_tag_enum(
        &mut interns,
        e_proto,
        13,
        &[("A", &[("__proto__", u32_ty)]), ("B", &[])],
    );
    interns.intern_type(d_proto);
    assert_eq!(
        uniform_int_tag_keys(&interns.types, &interns, e_proto),
        None
    );
}

#[test]
fn fresh_container_for_initializes_monomorphic_structs_and_int_tag_enums() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    interns.intern_type(mk_u32(u32_ty));

    let s_plain = TypeId(20);
    let ds_plain = mk_struct(
        &mut interns,
        s_plain,
        20,
        &[("x", u32_ty), ("y", u32_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(ds_plain);
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for(&interns.types, &interns, s_plain, true).unwrap()
        ),
        "{ x: 0, y: 0 }"
    );
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for(&interns.types, &interns, s_plain, false).unwrap()
        ),
        "{}"
    );

    // Native candidate structs (e.g. String) keep empty `{}` container.
    let s_str = TypeId(21);
    let ds_str = mk_struct(
        &mut interns,
        s_str,
        21,
        &[("vec", u32_ty)],
        RepresentationCandidate::String,
    );
    interns.intern_type(ds_str);
    assert_eq!(
        jsast::expr_to_string(&fresh_container_for(&interns.types, &interns, s_str, true).unwrap()),
        "{}"
    );

    // Uniform IntTag enum pre-populates TAG and payload keys with typed placeholders when optimized.
    let e_tok = TypeId(22);
    let de_tok = mk_int_tag_enum(
        &mut interns,
        e_tok,
        22,
        &[
            ("Num", &[("_0", u32_ty)]),
            ("Pair", &[("_0", u32_ty), ("_1", u32_ty)]),
            ("Eof", &[]),
        ],
    );
    interns.intern_type(de_tok);
    assert_eq!(
        jsast::expr_to_string(&fresh_container_for(&interns.types, &interns, e_tok, true).unwrap()),
        "{ TAG: 0, _0: 0, _1: 0 }"
    );
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for(&interns.types, &interns, e_tok, false).unwrap()
        ),
        "{}"
    );
}

#[test]
fn int_tag_dispatch_counts_distinct_stored_key_sequences() {
    let mut interns = Interns::new();
    let word = TypeId(1);
    let marker = TypeId(2);
    let other = TypeId(3);
    interns.intern_type(mk_u32(word));
    interns.intern_type(mk_zst(marker));
    interns.intern_type(mk_arr(other, word, 2));

    // Four layouts, even with extra tags, a different payload type and a ZST.
    let variants: &[(&str, &[(&str, TypeId)])] = &[
        ("Empty", &[]),
        ("Pair", &[("x", word), ("y", word)]),
        ("Span", &[("start", word), ("end", word)]),
        ("Index", &[("index", word)]),
        ("Array", &[("index", other)]),
        ("Marked", &[("x", word), ("marker", marker), ("y", word)]),
        ("Range", &[("start", word), ("end", word)]),
        ("Point", &[("x", word), ("y", word)]),
        ("EmptyAgain", &[]),
        ("Reversed", &[("y", word), ("x", word)]),
    ];
    let compact = TypeId(4);
    let uniform = TypeId(5);
    let desc = mk_int_tag_enum(&mut interns, compact, 4, &variants[..variants.len() - 1]);
    interns.intern_type(desc);
    let desc = mk_int_tag_enum(&mut interns, uniform, 5, variants);
    interns.intern_type(desc);
    assert!(matches!(
        int_tag_shape(&interns.types, &interns, compact),
        Some(IntTagShape::CompactPerVariant { .. })
    ));

    // Field order distinguishes the fifth layout. Every variant should now
    // create properties in the same order, including the empty variant.
    let keys = uniform_int_tag_keys(&interns.types, &interns, uniform).unwrap();
    assert_eq!(keys, ["x", "y", "start", "end", "index"]);
    for (tag, (_, fields)) in variants.iter().enumerate() {
        let mut entries = vec![(TAG, jsast::num(tag as f64))];
        entries.extend(fields.iter().map(|(k, _)| (*k, jsast::num(1))));
        let Expr::Object(obj) =
            pad_uniform_int_tag_expr(&interns.types, &interns, uniform, jsast::object_of(entries))
        else {
            panic!("expected an object literal");
        };
        assert!(obj
            .iter()
            .map(|(k, _)| k.as_str())
            .eq(std::iter::once(TAG).chain(keys.iter().map(String::as_str))));
    }
}

#[test]
fn int_tag_dispatch_keeps_sparse_and_wide_payloads_compact() {
    let mut interns = Interns::new();
    let word = TypeId(1);
    interns.intern_type(mk_u32(word));
    let names: Vec<_> = (0..=UNIFORM_INT_TAG_MAX_KEYS)
        .map(|i| format!("field{i}"))
        .collect();
    let fields: Vec<_> = names.iter().map(|name| [(name.as_str(), word)]).collect();
    let variants: Vec<_> = names
        .iter()
        .zip(&fields)
        .map(|(name, field)| (name.as_str(), field.as_slice()))
        .collect();
    let aliases: Vec<_> = names.iter().map(|name| format!("alias_{name}")).collect();
    for (width, hash) in [(UNIFORM_INT_TAG_MAX_KEYS, 2u64), (names.len(), 3)] {
        let id = TypeId(hash.into());
        let mut cases = variants[..width].to_vec();
        cases.extend([("Empty", &[][..]), ("OtherEmpty", &[][..])]);
        // One short of averaging two variants per layout. The extra unit
        // variant must not tip the decision in favor of padding.
        cases.extend((1..width).map(|i| (aliases[i].as_str(), fields[i].as_slice())));
        let desc = mk_int_tag_enum(&mut interns, id, hash, &cases);
        interns.intern_type(desc);
        assert!(matches!(
            int_tag_shape(&interns.types, &interns, id),
            Some(IntTagShape::CompactPerVariant { .. })
        ));
        cases.push((aliases[0].as_str(), fields[0].as_slice()));
        let shared = TypeId(id.0 + 2);
        let desc = mk_int_tag_enum(&mut interns, shared, hash + 2, &cases);
        interns.intern_type(desc);
        let shape = int_tag_shape(&interns.types, &interns, shared).unwrap();
        assert_eq!(
            matches!(shape, IntTagShape::Uniform(_)),
            width <= UNIFORM_INT_TAG_MAX_KEYS
        );
    }
}

#[test]
fn clone_int_tag_enum_avoids_object_assign_and_preserves_uniform_shape() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let arr_ty = TypeId(2);
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(mk_arr(arr_ty, u32_ty, 4));

    // 1. Shallow-clonable 3-variant IntTag enum: direct `{ TAG: v.TAG, _0: v._0, _1: v._1 }`.
    let e_shallow = TypeId(30);
    let d_shallow = mk_int_tag_enum(
        &mut interns,
        e_shallow,
        30,
        &[
            ("A", &[("_0", u32_ty)]),
            ("B", &[("_0", u32_ty), ("_1", u32_ty)]),
            ("C", &[]),
        ],
    );
    interns.intern_type(d_shallow);
    let cloned_shallow = clone_expr(&interns.types, &interns, e_shallow, jsast::id("v"));
    assert_eq!(
        jsast::expr_to_string(&cloned_shallow),
        "{ TAG: v.TAG, _0: v._0, _1: v._1 }"
    );

    // 2. Deep-cloning 3-variant IntTag enum (1 deep variant + 2 shallow variants):
    //    collapses shallow arms to `{ TAG: v.TAG, a: v.a, b: v.b }` and pads deep arm!
    let e_deep = TypeId(31);
    let d_deep = mk_int_tag_enum(
        &mut interns,
        e_deep,
        31,
        &[
            ("Arr", &[("a", arr_ty)]),
            ("Num", &[("b", u32_ty)]),
            ("Unit", &[]),
        ],
    );
    interns.intern_type(d_deep);
    let cloned_deep = clone_expr(&interns.types, &interns, e_deep, jsast::id("v"));
    let deep_js = jsast::expr_to_string(&cloned_deep);
    assert!(
        !deep_js.contains("Object.assign"),
        "uniform IntTag deep clone must not use Object.assign: {deep_js}"
    );
    assert_eq!(
        deep_js,
        "v.TAG === 0 ? { TAG: 0, a: v.a.slice(), b: 0 } : { TAG: v.TAG, a: v.a, b: v.b }"
    );

    // 3. Large (>8-variant) IntTag enum helper pads explicit case arms and replaces default
    //    `Object.assign({}, $v)` with `{ TAG: $v.TAG, a: $v.a, b: $v.b }`.
    let e_large = TypeId(32);
    let d_large = mk_int_tag_enum(
        &mut interns,
        e_large,
        32,
        &[
            ("V0", &[("a", arr_ty)]),
            ("V1", &[("b", u32_ty)]),
            ("V2", &[]),
            ("V3", &[]),
            ("V4", &[]),
            ("V5", &[]),
            ("V6", &[]),
            ("V7", &[]),
            ("V8", &[]),
        ],
    );
    interns.intern_type(d_large);
    let helper = build_large_enum_clone_lowering(
        &JsName::new("$__mires_clone_test".to_owned()),
        &interns.types,
        &interns,
        e_large,
        crate::lower::NestedClone::default(),
        ClonePolicy::Speed,
        FlatPlans::default(),
    )
    .expect("large enum helper");
    let helper_js = jsast::stmt_to_string(&helper.decl);
    assert!(
        !helper_js.contains("Object.assign"),
        "large IntTag clone helper must not emit Object.assign:\n{helper_js}"
    );
    assert!(
        helper_js.contains("{ TAG: 0, a: $v.a.slice(), b: 0 }"),
        "deep case arm must be padded to uniform hidden class:\n{helper_js}"
    );
    assert!(
        helper_js.contains("{ TAG: $v.TAG, a: $v.a, b: $v.b }"),
        "default arm must copy uniform keys directly:\n{helper_js}"
    );
}

#[test]
fn clone_expr_skips_redundant_clone_on_fresh_shallow_values_and_keeps_aliasing_or_deep() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let arr_ty = TypeId(2);
    let tree_idx_ty = TypeId(40);
    let opt_tree_idx_ty = TypeId(41);
    let deep_struct_ty = TypeId(42);
    let tup_ty = TypeId(43);

    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(mk_arr(arr_ty, u32_ty, 4));
    let d_tree = mk_struct(
        &mut interns,
        tree_idx_ty,
        40,
        &[("_0", u32_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(d_tree);
    let d_deep = mk_struct(
        &mut interns,
        deep_struct_ty,
        42,
        &[("arr", arr_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(d_deep);

    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0_name = interns.intern_str("_0");
    interns.intern_type(TypeDescriptor {
        id: opt_tree_idx_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 41,
            },
            args: vec![tree_idx_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: tree_idx_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: opt_tree_idx_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
            ),
            is_freeze: false,
        },
    });
    interns.types.set_specialized_enum_repr(
        opt_tree_idx_ty,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        },
    );
    interns.intern_type(TypeDescriptor {
        id: tup_ty,
        name: None,
        kind: TypeKind::Tuple(vec![u32_ty, u32_ty]),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: tup_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: u32_ty,
                        offset: 4,
                    },
                ]),
            ),
            is_freeze: false,
        },
    });

    // Fresh shallow values skip redundant wrapping.
    let fresh_idx = jsast::object_of(vec![("_0", jsast::id("x"))]);
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            tree_idx_ty,
            fresh_idx.clone()
        )),
        "{ _0: x }"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            opt_tree_idx_ty,
            Expr::Null
        )),
        "null"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            opt_tree_idx_ty,
            fresh_idx
        )),
        "{ _0: x }"
    );
    let fresh_opt = jsast::cond(
        jsast::binary(BinOp::StrictNe, jsast::id("c"), Expr::Null),
        jsast::object_of(vec![("_0", jsast::member(jsast::id("c"), "_0"))]),
        Expr::Null,
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            opt_tree_idx_ty,
            fresh_opt
        )),
        "c !== null ? { _0: c._0 } : null"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            tup_ty,
            jsast::array(vec![jsast::id("a"), jsast::id("b")])
        )),
        "[a, b]"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            arr_ty,
            jsast::array(vec![
                jsast::num(1),
                jsast::num(2),
                jsast::num(3),
                jsast::num(4)
            ])
        )),
        "[1, 2, 3, 4]"
    );

    // Soundness: aliased identifiers and structs with `needs_clone` fields MUST still clone!
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            tree_idx_ty,
            jsast::id("v")
        )),
        "{ _0: v._0 }"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            opt_tree_idx_ty,
            jsast::id("opt")
        )),
        "opt !== null ? { _0: opt._0 } : null"
    );
    let deep_lit = jsast::object_of(vec![("arr", jsast::id("a"))]);
    let deep_cloned = jsast::expr_to_string(&clone_expr(
        &interns.types,
        &interns,
        deep_struct_ty,
        deep_lit,
    ));
    assert!(
        deep_cloned.contains(".slice()"),
        "struct with nested needs_clone array field must still deep-clone: {deep_cloned}"
    );
}

#[test]
fn omits_zst_fields_on_internal_structs_and_preserves_host_or_exported_structs() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let zst_ty = TypeId(2);
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(mk_zst(zst_ty));

    // 1. Internal Rust struct with ZST `_marker` and `alloc` fields.
    let s_internal = TypeId(50);
    let ds_internal = mk_struct(
        &mut interns,
        s_internal,
        50,
        &[("ptr", u32_ty), ("_marker", zst_ty), ("alloc", zst_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(ds_internal);
    assert!(can_omit_zst_struct_fields(
        &interns.types,
        &interns,
        s_internal
    ));
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for(&interns.types, &interns, s_internal, true).unwrap()
        ),
        "{ ptr: 0 }"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            s_internal,
            jsast::id("v")
        )),
        "{ ptr: v.ptr }"
    );
    assert_eq!(
        jsast::expr_to_string(&zero_value(&interns.types, &interns, s_internal).unwrap()),
        "{ ptr: 0 }"
    );
    let stripped = strip_zst_struct_fields(
        &interns.types,
        &interns,
        s_internal,
        jsast::object_of(vec![
            ("ptr", jsast::id("p")),
            ("_marker", jsast::undefined()),
            ("alloc", jsast::undefined()),
        ]),
    );
    assert_eq!(jsast::expr_to_string(&stripped), "{ ptr: p }");

    // Side-effecting ZST field expression MUST NOT be dropped.
    let impure = strip_zst_struct_fields(
        &interns.types,
        &interns,
        s_internal,
        jsast::object_of(vec![
            ("ptr", jsast::id("p")),
            ("_marker", jsast::call(jsast::id("side"), vec![])),
            ("alloc", jsast::undefined()),
        ]),
    );
    assert_eq!(
        jsast::expr_to_string(&impure),
        "{ ptr: p, _marker: side() }"
    );

    // 2. Host-boundary, repr(C), and ExportSchema structs MUST keep ZST fields intact.
    let s_host = TypeId(51);
    let mut ds_host = mk_struct(
        &mut interns,
        s_host,
        51,
        &[("ptr", u32_ty), ("_marker", zst_ty)],
        RepresentationCandidate::None,
    );
    if let TypeKind::Adt { boundary, .. } = &mut ds_host.kind {
        *boundary = PinnedBoundary::Host;
    }
    interns.intern_type(ds_host);
    assert!(!can_omit_zst_struct_fields(
        &interns.types,
        &interns,
        s_host
    ));
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            s_host,
            jsast::id("v")
        )),
        "{ ptr: v.ptr, _marker: v._marker }"
    );

    let s_repr_c = TypeId(52);
    let mut ds_repr_c = mk_struct(
        &mut interns,
        s_repr_c,
        52,
        &[("ptr", u32_ty), ("_marker", zst_ty)],
        RepresentationCandidate::None,
    );
    if let TypeKind::Adt { abi, .. } = &mut ds_repr_c.kind {
        *abi = NominalAbi::C;
    }
    interns.intern_type(ds_repr_c);
    assert!(!can_omit_zst_struct_fields(
        &interns.types,
        &interns,
        s_repr_c
    ));

    let s_exported = TypeId(53);
    let ds_exported = mk_struct(
        &mut interns,
        s_exported,
        53,
        &[("ptr", u32_ty), ("_marker", zst_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(ds_exported);
    interns.export_schemas.insert(
        s_exported,
        mires_object::jir::types::ExportSchema::default(),
    );
    assert!(!can_omit_zst_struct_fields(
        &interns.types,
        &interns,
        s_exported
    ));
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for(&interns.types, &interns, s_exported, true).unwrap()
        ),
        "{ ptr: 0, _marker: undefined }"
    );
}

#[test]
fn release_size_outlines_large_structs_and_medium_enums_while_speed_stays_inline() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let arr_ty = TypeId(2);
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(mk_arr(arr_ty, u32_ty, 4));

    // 1. Large struct with 4 deep-cloned array fields.
    let s_big = TypeId(60);
    let ds_big = mk_struct(
        &mut interns,
        s_big,
        60,
        &[("a", arr_ty), ("b", arr_ty), ("c", arr_ty), ("d", arr_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(ds_big);

    // 2. Outer struct containing two nested deep structs (2 cloned fields, nested deep).
    let s_outer = TypeId(61);
    let ds_outer = mk_struct(
        &mut interns,
        s_outer,
        61,
        &[("left", s_big), ("right", s_big), ("tag", u32_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(ds_outer);

    // 3. Small struct with only 1 cloned field: stays inline even in Size mode.
    let s_small = TypeId(62);
    let ds_small = mk_struct(
        &mut interns,
        s_small,
        62,
        &[("a", arr_ty), ("n", u32_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(ds_small);

    // 4. Medium enum (4 variants, 3 payload-cloning variants): outlined in Size, inline in Speed.
    let e_med = TypeId(63);
    let de_med = mk_int_tag_enum(
        &mut interns,
        e_med,
        63,
        &[
            ("V0", &[("a", arr_ty)]),
            ("V1", &[("b", arr_ty)]),
            ("V2", &[("c", arr_ty)]),
            ("Unit", &[]),
        ],
    );
    interns.intern_type(de_med);

    let nc = crate::lower::NestedClone::default();

    // Speed keeps large struct, outer struct, and medium enum inline.
    assert!(!type_needs_clone_helper(
        &interns.types,
        &interns,
        s_big,
        ClonePolicy::Speed
    ));
    assert!(!type_needs_clone_helper(
        &interns.types,
        &interns,
        e_med,
        ClonePolicy::Speed
    ));
    let speed_big = jsast::expr_to_string(&clone_expr_with_policy(
        &interns.types,
        &interns,
        s_big,
        jsast::id("v"),
        nc,
        ClonePolicy::Speed,
    ));
    assert!(
        speed_big.contains("v.a.slice()") && !speed_big.contains(LARGE_ENUM_CLONE_PREFIX),
        "Speed mode must keep struct clone inline: {speed_big}"
    );
    let speed_med = jsast::expr_to_string(&clone_expr_with_policy(
        &interns.types,
        &interns,
        e_med,
        jsast::id("v"),
        nc,
        ClonePolicy::Speed,
    ));
    assert!(
        speed_med.contains("v.TAG === 0") && !speed_med.contains(LARGE_ENUM_CLONE_PREFIX),
        "Speed mode must keep <=8-variant enum clone inline: {speed_med}"
    );

    // Size outlines large struct, nested outer struct, and medium enum, while keeping small struct inline.
    assert!(type_needs_clone_helper(
        &interns.types,
        &interns,
        s_big,
        ClonePolicy::Size
    ));
    assert!(type_needs_clone_helper(
        &interns.types,
        &interns,
        s_outer,
        ClonePolicy::Size
    ));
    assert!(!type_needs_clone_helper(
        &interns.types,
        &interns,
        s_small,
        ClonePolicy::Size
    ));
    assert!(type_needs_clone_helper(
        &interns.types,
        &interns,
        e_med,
        ClonePolicy::Size
    ));

    let outer_helper = clone_helper_name(s_outer, nc, ClonePolicy::Size);
    let big_helper = clone_helper_name(s_big, nc, ClonePolicy::Size);
    let med_helper = clone_helper_name(e_med, nc, ClonePolicy::Size);

    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_policy(
            &interns.types,
            &interns,
            s_outer,
            jsast::id("v"),
            nc,
            ClonePolicy::Size,
        )),
        format!("{outer_helper}(v)")
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_policy(
            &interns.types,
            &interns,
            e_med,
            jsast::id("v"),
            nc,
            ClonePolicy::Size,
        )),
        format!("{med_helper}(v)")
    );
    let small_size = jsast::expr_to_string(&clone_expr_with_policy(
        &interns.types,
        &interns,
        s_small,
        jsast::id("v"),
        nc,
        ClonePolicy::Size,
    ));
    assert_eq!(small_size, "{ a: v.a.slice(), n: v.n }");

    // Synthesized helper for `s_outer` delegates nested fields to `big_helper`, and
    // `build_clone_helper_lowering` produces valid non-recursive helpers for all three!
    let outer_item = build_clone_helper_lowering(
        &JsName::new(outer_helper),
        &interns.types,
        &interns,
        s_outer,
        nc,
        ClonePolicy::Size,
        FlatPlans::default(),
    )
    .expect("outer struct clone helper");
    let outer_js = jsast::stmt_to_string(&outer_item.decl);
    assert!(
        outer_js.contains(&format!("{big_helper}($v.left)"))
            && outer_js.contains(&format!("{big_helper}($v.right)"))
            && outer_item.refs.contains(&JsName::new(big_helper.clone())),
        "outer struct helper must transitively call nested struct helper:\n{outer_js}"
    );

    let big_item = build_clone_helper_lowering(
        &JsName::new(big_helper.clone()),
        &interns.types,
        &interns,
        s_big,
        nc,
        ClonePolicy::Size,
        FlatPlans::default(),
    )
    .expect("big struct clone helper");
    let big_js = jsast::stmt_to_string(&big_item.decl);
    assert!(
        big_js.contains("$v.a.slice()") && !big_item.refs.contains(&JsName::new(big_helper)),
        "big struct helper must expand fields inline without self-recursion:\n{big_js}"
    );

    let med_item = build_clone_helper_lowering(
        &JsName::new(med_helper),
        &interns.types,
        &interns,
        e_med,
        nc,
        ClonePolicy::Size,
        FlatPlans::default(),
    )
    .expect("medium enum clone helper");
    let med_js = jsast::stmt_to_string(&med_item.decl);
    assert!(
        med_js.contains("switch ($v.TAG)") && med_js.contains("$v.a.slice()"),
        "medium enum helper must switch on TAG and clone deep variants:\n{med_js}"
    );

    // Name parsing round-trips both Speed and Size modes across masks 0..8.
    for policy in [ClonePolicy::Speed, ClonePolicy::Size] {
        for mask in 0..8u8 {
            let nc_m = nested_clone_from_mask(mask).unwrap();
            let name = clone_helper_name(s_big, nc_m, policy);
            assert_eq!(
                parse_large_enum_clone_helper_name(&name),
                Some((s_big, nc_m, policy)),
                "round-trip failed for {name}"
            );
        }
    }
}

fn build_pod_flat_value_fixture() -> (Interns, crate::plan::pod_flat::PodFlatPlan) {
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let flat_u8_ty = TypeId(10);
    let flat_i8_ty = TypeId(11);
    let mu_flat_ty = TypeId(12);
    let outer_struct_ty = TypeId(13);
    let enum_ty = TypeId(14);

    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u8_ty,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_freeze: false,
        },
    });
    interns.intern_type(mk_u32(u32_ty));

    let mut d_flat_u8 = mk_struct(
        &mut interns,
        flat_u8_ty,
        10,
        &[("a", u8_ty), ("b", u8_ty), ("c", u8_ty), ("d", u8_ty)],
        RepresentationCandidate::None,
    );
    d_flat_u8.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap());
    d_flat_u8.js.needs_clone = true;
    interns.intern_type(d_flat_u8);

    let mut d_flat_i8 = mk_struct(
        &mut interns,
        flat_i8_ty,
        11,
        &[("x", u8_ty), ("y", u8_ty)],
        RepresentationCandidate::None,
    );
    d_flat_i8.layout = LayoutFacts::sized(2, std::num::NonZeroU64::new(1).unwrap());
    d_flat_i8.js.needs_clone = true;
    interns.intern_type(d_flat_i8);

    let mu_name = interns.intern_str("MaybeUninit");
    let val_key = interns.intern_str("value");
    interns.intern_type(TypeDescriptor {
        id: mu_flat_ty,
        name: Some(mu_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: mu_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(val_key),
                    ty: flat_u8_ty,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: true,
            crosses_transparent_union: true,
            transparent: Some(mires_object::jir::types::TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: flat_u8_ty,
            }),
            peeled: flat_u8_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });

    let mut d_outer = mk_struct(
        &mut interns,
        outer_struct_ty,
        13,
        &[("id", u32_ty), ("buf", flat_u8_ty)],
        RepresentationCandidate::None,
    );
    d_outer.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap());
    d_outer.js.needs_clone = true;
    interns.intern_type(d_outer);

    let d_enum = mk_int_tag_enum(
        &mut interns,
        enum_ty,
        14,
        &[
            ("Flat", &[("buf", flat_u8_ty)]),
            ("Flat2", &[("buf2", flat_i8_ty)]),
            ("Flat3", &[("buf3", flat_u8_ty)]),
            ("Empty", &[]),
        ],
    );
    interns.intern_type(d_enum);

    let mut layouts = BTreeMap::new();
    layouts.insert(
        flat_u8_ty,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 4,
            depth: 1,
            fields: vec![
                PodFlatFieldKind::ByteLeaf { offset: 0 },
                PodFlatFieldKind::ByteLeaf { offset: 1 },
                PodFlatFieldKind::ByteLeaf { offset: 2 },
                PodFlatFieldKind::ByteLeaf { offset: 3 },
            ],
            nested_pod_flat: Vec::new(),
        },
    );
    layouts.insert(
        flat_i8_ty,
        PodFlatLayout {
            elem: PodFlatElem::I8,
            len: 2,
            depth: 1,
            fields: vec![
                PodFlatFieldKind::ByteLeaf { offset: 0 },
                PodFlatFieldKind::ByteLeaf { offset: 1 },
            ],
            nested_pod_flat: Vec::new(),
        },
    );
    (interns, PodFlatPlan::from_layouts(layouts))
}

#[test]
fn pod_flat_clone_uninit_fresh_container_and_zero_value() {
    let (interns, pf) = build_pod_flat_value_fixture();
    let flat_u8_ty = TypeId(10);
    let flat_i8_ty = TypeId(11);
    let mu_flat_ty = TypeId(12);
    let outer_struct_ty = TypeId(13);
    let enum_ty = TypeId(14);
    let nc = crate::lower::NestedClone::default();

    // Direct PodFlat clone emits `.slice()`, even in Size mode (never struct helper).
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_pod_flat(
            &interns.types,
            &interns,
            flat_u8_ty,
            jsast::id("v"),
            nc,
            ClonePolicy::Size,
            Some(&pf),
        )),
        "v.slice()"
    );
    // MaybeUninit<PodFlat> guards undefined and clones via `.slice()`.
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_pod_flat(
            &interns.types,
            &interns,
            mu_flat_ty,
            jsast::id("m"),
            nc,
            ClonePolicy::Speed,
            Some(&pf),
        )),
        "m !== undefined ? m.slice() : undefined"
    );
    // Outer struct containing PodFlat clones that field via `.slice()`.
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_pod_flat(
            &interns.types,
            &interns,
            outer_struct_ty,
            jsast::id("o"),
            nc,
            ClonePolicy::Speed,
            Some(&pf),
        )),
        "{ id: o.id, buf: o.buf.slice() }"
    );
    // Fresh PodFlat expressions skip redundant `.slice()`, while aliasing views keep it.
    let fresh_new = jsast::new(jsast::id("Uint8Array"), vec![jsast::num(4)]);
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_pod_flat(
            &interns.types,
            &interns,
            flat_u8_ty,
            fresh_new,
            nc,
            ClonePolicy::Speed,
            Some(&pf),
        )),
        "new Uint8Array(4)"
    );
    let fresh_slice = jsast::method_call(jsast::id("v"), "slice", vec![]);
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_pod_flat(
            &interns.types,
            &interns,
            flat_u8_ty,
            fresh_slice,
            nc,
            ClonePolicy::Speed,
            Some(&pf),
        )),
        "v.slice()"
    );
    let aliasing_ab = jsast::new(
        jsast::id("Uint8Array"),
        vec![jsast::id("ab"), jsast::num(0), jsast::num(4)],
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_pod_flat(
            &interns.types,
            &interns,
            flat_u8_ty,
            aliasing_ab,
            nc,
            ClonePolicy::Speed,
            Some(&pf),
        )),
        "new Uint8Array(ab, 0, 4).slice()"
    );
    let aliasing_subarray = jsast::method_call(
        jsast::id("v"),
        "subarray",
        vec![jsast::num(0), jsast::num(4)],
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_pod_flat(
            &interns.types,
            &interns,
            flat_u8_ty,
            aliasing_subarray,
            nc,
            ClonePolicy::Speed,
            Some(&pf),
        )),
        "v.subarray(0, 4).slice()"
    );

    // Synthesized enum clone helper threads `PodFlatPlan` so PodFlat variant fields use `.slice()`.
    let enum_helper = build_clone_helper_lowering(
        &JsName::new(clone_helper_name(enum_ty, nc, ClonePolicy::Size)),
        &interns.types,
        &interns,
        enum_ty,
        nc,
        ClonePolicy::Size,
        FlatPlans {
            pod_flat: Some(&pf),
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
    .expect("enum helper");
    let enum_helper_js = jsast::stmt_to_string(&enum_helper.decl);
    assert!(
        enum_helper_js.contains("$v.buf.slice()") && enum_helper_js.contains("$v.buf2.slice()"),
        "enum clone helper must clone PodFlat variant fields with .slice():\n{enum_helper_js}"
    );

    // uninit / fresh_container / zero_value_for_heap.
    assert_eq!(
        jsast::expr_to_string(&uninit_with_pod_flat(&interns.types, flat_u8_ty, Some(&pf))),
        "new Uint8Array(4)"
    );
    assert_eq!(
        jsast::expr_to_string(&uninit_with_pod_flat(&interns.types, mu_flat_ty, Some(&pf))),
        "new Uint8Array(4)"
    );
    assert_eq!(
        jsast::expr_to_string(&uninit_with_pod_flat(&interns.types, flat_i8_ty, Some(&pf))),
        "new Int8Array(2)"
    );
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for_with_pod_flat(
                &interns.types,
                &interns,
                flat_u8_ty,
                true,
                Some(&pf),
            )
            .expect("fresh container")
        ),
        "new Uint8Array(4)"
    );
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap_with_pod_flat(
                &interns.types,
                &interns,
                flat_i8_ty,
                false,
                false,
                Some(&pf),
            )
            .expect("zero value")
        ),
        "new Int8Array(2)"
    );
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap_with_pod_flat(
                &interns.types,
                &interns,
                outer_struct_ty,
                false,
                false,
                Some(&pf),
            )
            .expect("outer zero value")
        ),
        "{ id: 0, buf: new Uint8Array(4) }"
    );
}

#[test]
fn clone_expr_elides_clone_on_fresh_shallow_iifes_and_keeps_unsafe_iifes() {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let f64_ty = TypeId(2);
    let arr_u8_ty = TypeId(3);
    let complex_ty = TypeId(4);
    let deep_ty = TypeId(5);

    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u8_ty,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: f64_ty,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: f64_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: arr_u8_ty,
        name: None,
        kind: TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: arr_u8_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let mut d_complex = mk_struct(
        &mut interns,
        complex_ty,
        4,
        &[("re", f64_ty), ("im", f64_ty)],
        RepresentationCandidate::None,
    );
    d_complex.js.needs_clone = true;
    interns.intern_type(d_complex);

    let mut d_deep = mk_struct(
        &mut interns,
        deep_ty,
        5,
        &[("bytes", arr_u8_ty)],
        RepresentationCandidate::None,
    );
    d_deep.js.needs_clone = true;
    interns.intern_type(d_deep);

    // 1. Expression-body IIFE building `[u8; 4]` (like `to_le_bytes()`): must NOT emit `.slice()`.
    let bytes_iife = jsast::call(
        jsast::arrow(
            vec!["$b".to_owned()],
            jsast::array(vec![
                jsast::binary(BinOp::BitAnd, jsast::id("$b"), jsast::num(255)),
                jsast::binary(
                    BinOp::BitAnd,
                    jsast::binary(BinOp::UShr, jsast::id("$b"), jsast::num(8)),
                    jsast::num(255),
                ),
            ]),
        ),
        vec![jsast::id("x")],
    );
    let bytes_iife_str = jsast::expr_to_string(&bytes_iife);
    assert_eq!(
        jsast::expr_to_string(&clone_expr(&interns.types, &interns, arr_u8_ty, bytes_iife)),
        bytes_iife_str
    );

    // 2. Expression-body IIFE building shallow `Complex<f64>`: must NOT emit outer clone.
    let complex_iife = jsast::call(
        jsast::arrow(
            vec!["$j".to_owned()],
            jsast::object_of(vec![("re", jsast::id("$j")), ("im", jsast::num(0))]),
        ),
        vec![jsast::id("x")],
    );
    let complex_iife_str = jsast::expr_to_string(&complex_iife);
    assert_eq!(
        jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            complex_ty,
            complex_iife,
        )),
        complex_iife_str
    );

    // 3. Block-body IIFE whose every exit returns a fresh array literal: elides `.slice()`.
    let block_fresh = jsast::call(
        jsast::arrow_block(
            vec!["$j".to_owned()],
            vec![jsast::if_else(
                jsast::id("$j"),
                vec![jsast::ret(jsast::array(vec![jsast::num(1), jsast::num(2)]))],
                vec![jsast::ret(jsast::array(vec![jsast::num(3), jsast::num(4)]))],
            )],
        ),
        vec![jsast::id("c")],
    );
    assert!(!jsast::expr_to_string(&clone_expr(
        &interns.types,
        &interns,
        arr_u8_ty,
        block_fresh,
    ))
    .ends_with(".slice()"));

    // 4. Soundness: aliasing IIFE `($j => $j)(x)` MUST still emit `.slice()`.
    let alias_iife = jsast::call(
        jsast::arrow(vec!["$j".to_owned()], jsast::id("$j")),
        vec![jsast::id("x")],
    );
    assert!(
        jsast::expr_to_string(&clone_expr(&interns.types, &interns, arr_u8_ty, alias_iife))
            .ends_with(".slice()")
    );

    // 5. Soundness: block IIFE with possible undefined fallthrough MUST still emit `.slice()`.
    let fallthrough_iife = jsast::call(
        jsast::arrow_block(
            vec!["$j".to_owned()],
            vec![jsast::if_(
                jsast::id("$j"),
                vec![jsast::ret(jsast::array(vec![jsast::num(1), jsast::num(2)]))],
            )],
        ),
        vec![jsast::id("c")],
    );
    assert!(jsast::expr_to_string(&clone_expr(
        &interns.types,
        &interns,
        arr_u8_ty,
        fallthrough_iife,
    ))
    .ends_with(".slice()"));

    // 6. Soundness: throw-only block IIFE (no `return`) MUST NOT be treated as fresh shallow.
    let throw_iife = jsast::call(
        jsast::arrow_block(vec![], vec![jsast::throw_abort("boom")]),
        vec![],
    );
    assert!(
        jsast::expr_to_string(&clone_expr(&interns.types, &interns, arr_u8_ty, throw_iife))
            .ends_with(".slice()")
    );

    // 7. Soundness: IIFE returning struct with `needs_clone` field MUST still deep-clone.
    let deep_iife = jsast::call(
        jsast::arrow(
            vec!["$j".to_owned()],
            jsast::object_of(vec![("bytes", jsast::id("$j"))]),
        ),
        vec![jsast::id("arr")],
    );
    let deep_cloned =
        jsast::expr_to_string(&clone_expr(&interns.types, &interns, deep_ty, deep_iife));
    assert!(
        deep_cloned.contains(".slice()"),
        "IIFE returning deep struct must still clone nested bytes field: {deep_cloned}"
    );
}

#[test]
fn needed_enum_clone_lowerings_for_table_matches_with_pod_flat() {
    use std::sync::Arc;

    use crate::item::{ItemKind, ItemMap, LinkJir, Linkage};
    use crate::jir::summary::ItemSummary;

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let arr_ty = TypeId(2);
    let inner_enum = TypeId(40);
    let outer_enum = TypeId(41);
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(mk_arr(arr_ty, u32_ty, 4));
    let inner_desc = mk_int_tag_enum(
        &mut interns,
        inner_enum,
        40,
        &[
            ("I0", &[("a", arr_ty)]),
            ("I1", &[("b", u32_ty)]),
            ("I2", &[]),
            ("I3", &[]),
            ("I4", &[]),
            ("I5", &[]),
            ("I6", &[]),
            ("I7", &[]),
            ("I8", &[]),
        ],
    );
    interns.intern_type(inner_desc);
    let outer_desc = mk_int_tag_enum(
        &mut interns,
        outer_enum,
        41,
        &[
            ("O0", &[("inner", inner_enum)]),
            ("O1", &[("b", u32_ty)]),
            ("O2", &[]),
            ("O3", &[]),
            ("O4", &[]),
            ("O5", &[]),
            ("O6", &[]),
            ("O7", &[]),
            ("O8", &[]),
        ],
    );
    interns.intern_type(outer_desc);

    let fn_name = JsName::new("app$use_enums$h1".to_owned());
    let summary = ItemSummary::synthetic_available(fn_name.clone(), None);
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    table.insert(
        fn_name.clone(),
        LinkItem {
            name: fn_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "app::use_enums".to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary_with_interns(summary, Arc::new(interns)),
        },
    );

    let nc = crate::lower::NestedClone::default();
    let outer_helper = JsName::new(clone_helper_name(outer_enum, nc, ClonePolicy::Speed));
    let inner_helper = JsName::new(clone_helper_name(inner_enum, nc, ClonePolicy::Speed));
    let non_clone_ref = JsName::new("app$other$h2".to_owned());
    let referenced = BTreeSet::from([outer_helper.clone(), non_clone_ref]);
    let candidates = vec![fn_name];

    let existing: BTreeSet<JsName> = table.keys().cloned().collect();
    let expected = needed_enum_clone_lowerings_with_pod_flat(
        &table,
        &candidates,
        &referenced,
        &existing,
        None,
    );
    let actual = needed_enum_clone_lowerings_for_table(
        &table,
        &candidates,
        &referenced,
        FlatPlans::default(),
    );
    assert_eq!(
        actual.len(),
        2,
        "must synthesize outer and transitive inner helpers"
    );
    assert_eq!(actual.len(), expected.len());
    for ((a_name, a_item), (e_name, e_item)) in actual.iter().zip(expected.iter()) {
        assert_eq!(a_name, e_name);
        assert_eq!(a_item.refs, e_item.refs);
        assert_eq!(
            jsast::stmt_to_string(&a_item.decl),
            jsast::stmt_to_string(&e_item.decl)
        );
    }

    // When the inner helper is already present in `table`, both paths omit it identically.
    table.insert(
        inner_helper.clone(),
        LinkItem {
            name: inner_helper,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "large enum clone helper".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::Synthesized,
        },
    );
    let existing2: BTreeSet<JsName> = table.keys().cloned().collect();
    let expected2 = needed_enum_clone_lowerings_with_pod_flat(
        &table,
        &candidates,
        &referenced,
        &existing2,
        None,
    );
    let actual2 = needed_enum_clone_lowerings_for_table(
        &table,
        &candidates,
        &referenced,
        FlatPlans::default(),
    );
    assert_eq!(actual2.len(), 1);
    assert_eq!(actual2[0].0, outer_helper);
    assert_eq!(actual2[0].0, expected2[0].0);
    assert_eq!(
        jsast::stmt_to_string(&actual2[0].1.decl),
        jsast::stmt_to_string(&expected2[0].1.decl)
    );
}

#[test]
fn needed_enum_clone_lowerings_dedups_shared_interns_and_resolves_across_tables() {
    use std::sync::Arc;

    use crate::item::{ItemKind, ItemMap, LinkJir, Linkage};
    use crate::jir::summary::ItemSummary;

    let u32_ty = TypeId(1);
    let arr_ty = TypeId(2);
    let enum_a = TypeId(50);
    let enum_b = TypeId(51);

    let mut interns_a = Interns::new();
    interns_a.intern_type(mk_u32(u32_ty));
    interns_a.intern_type(mk_arr(arr_ty, u32_ty, 4));
    let desc_a = mk_int_tag_enum(
        &mut interns_a,
        enum_a,
        50,
        &[
            ("A0", &[("x", arr_ty)]),
            ("A1", &[("y", u32_ty)]),
            ("A2", &[]),
            ("A3", &[]),
            ("A4", &[]),
            ("A5", &[]),
            ("A6", &[]),
            ("A7", &[]),
            ("A8", &[]),
        ],
    );
    interns_a.intern_type(desc_a);
    let shared_a = Arc::new(interns_a);

    let mut interns_b = Interns::new();
    interns_b.intern_type(mk_u32(u32_ty));
    interns_b.intern_type(mk_arr(arr_ty, u32_ty, 4));
    let desc_b = mk_int_tag_enum(
        &mut interns_b,
        enum_b,
        51,
        &[
            ("B0", &[("a", enum_a)]),
            ("B1", &[("x", arr_ty)]),
            ("B2", &[]),
            ("B3", &[]),
            ("B4", &[]),
            ("B5", &[]),
            ("B6", &[]),
            ("B7", &[]),
            ("B8", &[]),
        ],
    );
    interns_b.intern_type(desc_b);
    let desc_a_in_b = mk_int_tag_enum(
        &mut interns_b,
        enum_a,
        50,
        &[
            ("A0", &[("x", arr_ty)]),
            ("A1", &[("y", u32_ty)]),
            ("A2", &[]),
            ("A3", &[]),
            ("A4", &[]),
            ("A5", &[]),
            ("A6", &[]),
            ("A7", &[]),
            ("A8", &[]),
        ],
    );
    interns_b.intern_type(desc_a_in_b);
    let shared_b = Arc::new(interns_b);

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut candidates: Vec<JsName> = Vec::new();
    for i in 0..16 {
        let name = JsName::new(format!("app$fn_a_{i}$h1"));
        let summary = ItemSummary::synthetic_available(name.clone(), None);
        table.insert(
            name.clone(),
            LinkItem {
                name: name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: format!("app::fn_a_{i}"),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary_with_interns(summary, Arc::clone(&shared_a)),
            },
        );
        candidates.push(name);
    }
    let fn_b = JsName::new("app$fn_b$h2".to_owned());
    table.insert(
        fn_b.clone(),
        LinkItem {
            name: fn_b.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "app::fn_b".to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(fn_b.clone(), None),
                shared_b,
            ),
        },
    );
    let extra = [fn_b];

    let nc = crate::lower::NestedClone::default();
    let helper_b = JsName::new(clone_helper_name(enum_b, nc, ClonePolicy::Speed));
    let helper_a = JsName::new(clone_helper_name(enum_a, nc, ClonePolicy::Speed));
    let referenced = BTreeSet::from([helper_b.clone()]);

    let lowered = needed_enum_clone_lowerings_for_table(
        &table,
        candidates.iter().chain(extra.iter()),
        &referenced,
        FlatPlans::default(),
    );
    let names: BTreeSet<JsName> = lowered.iter().map(|(n, _)| n.clone()).collect();
    assert_eq!(names, BTreeSet::from([helper_b, helper_a]));
}

#[test]
fn uninit_with_plans_uses_typed_arrays_for_nonzero_primitive_arrays() {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let arr_u8 = TypeId(4);
    let arr_u32 = TypeId(5);
    let arr_empty = TypeId(6);
    let arr_bool = TypeId(7);
    let plain_js = |id: TypeId, int: Option<(bool, IntWidth)>| JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: matches!(int, Some((false, IntWidth::W8))),
        shape: match int.map(|(signed, width)| mires_object::jir::types::IntFacts { signed, width })
        {
            Some(i) => mires_object::jir::types::JsShape::Int(i),
            None => mires_object::jir::types::JsShape::Plain,
        },
        is_freeze: false,
    };
    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: plain_js(u8_ty, Some((false, IntWidth::W8))),
    });
    interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(u32_ty, Some((false, IntWidth::W32))),
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: plain_js(bool_ty, None),
    });
    interns.intern_type(TypeDescriptor {
        id: arr_u8,
        name: None,
        kind: TypeKind::Array {
            element: u8_ty,
            length: 64,
        },
        layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(1).unwrap()),
        js: plain_js(arr_u8, None),
    });
    interns.intern_type(TypeDescriptor {
        id: arr_u32,
        name: None,
        kind: TypeKind::Array {
            element: u32_ty,
            length: 16,
        },
        layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(arr_u32, None),
    });
    interns.intern_type(TypeDescriptor {
        id: arr_empty,
        name: None,
        kind: TypeKind::Array {
            element: u8_ty,
            length: 0,
        },
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: plain_js(arr_empty, None),
    });
    interns.intern_type(TypeDescriptor {
        id: arr_bool,
        name: None,
        kind: TypeKind::Array {
            element: bool_ty,
            length: 4,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
        js: plain_js(arr_bool, None),
    });
    assert_eq!(
        jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_u8, None, None)),
        "new Uint8Array(64)"
    );
    assert_eq!(
        jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_u32, None, None)),
        "new Uint32Array(16)"
    );
    assert_eq!(
        jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_empty, None, None)),
        "new Array(0)"
    );
    assert_eq!(
        jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_bool, None, None)),
        "new Array(4)"
    );
}

#[test]
fn repr_u128_and_i128_discriminant_literals_and_resign_mask_preserve_high_bit() {
    let mut interns = Interns::new();
    let sym_a = interns.intern_str("A");
    let sym_b = interns.intern_str("B");
    let sym_c = interns.intern_str("C");

    let make_enum = |id: TypeId, def_hash: u64, signed: bool, discrs: [i128; 3]| {
        let variants = vec![
            VariantDescriptor {
                name: sym_a,
                fields: mires_object::index_vec::IndexVec::new(),
                logical_discr: discrs[0],
            },
            VariantDescriptor {
                name: sym_b,
                fields: mires_object::index_vec::IndexVec::new(),
                logical_discr: discrs[1],
            },
            VariantDescriptor {
                name: sym_c,
                fields: mires_object::index_vec::IndexVec::new(),
                logical_discr: discrs[2],
            },
        ];
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(variants),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W128),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Enum(
                    mires_object::jir::types::WireEnumRepr::Number {
                        width: IntWidth::W128,
                        signed,
                    },
                ),
                is_freeze: false,
            },
        }
    };

    let u128_enum = TypeId(701);
    let i128_enum = TypeId(702);
    interns.intern_type(make_enum(
        u128_enum,
        701,
        false,
        [0, (1u128 << 127) as i128, u128::MAX as i128],
    ));
    interns.intern_type(make_enum(i128_enum, 702, true, [i128::MIN, -1, i128::MAX]));

    assert_eq!(
        jsast::expr_to_string(&discriminant_literal(
            &interns.types,
            u128_enum,
            0,
            IntRepr::BigInt
        )),
        "0n"
    );
    assert_eq!(
        jsast::expr_to_string(&discriminant_literal(
            &interns.types,
            u128_enum,
            1,
            IntRepr::BigInt
        )),
        "170141183460469231731687303715884105728n"
    );
    assert_eq!(
        jsast::expr_to_string(&discriminant_literal(
            &interns.types,
            u128_enum,
            2,
            IntRepr::BigInt
        )),
        "340282366920938463463374607431768211455n"
    );
    assert_eq!(
        jsast::expr_to_string(&discriminant_literal(
            &interns.types,
            i128_enum,
            0,
            IntRepr::BigInt
        )),
        "-170141183460469231731687303715884105728n"
    );
    assert_eq!(
        jsast::expr_to_string(&discriminant_literal(
            &interns.types,
            i128_enum,
            1,
            IntRepr::BigInt
        )),
        "-1n"
    );

    // `resign` masks high sign-extended bits for narrower widths.
    assert_eq!(resign(false, 64, (-1i128) as u128), u64::MAX as i128);
    assert_eq!(resign(true, 8, (-1i128) as u128), -1);
    assert_eq!(resign(false, 8, (-1i128) as u128), 255);
}

#[test]
fn typed_placeholders_preserve_v8_shapes_and_fail_closed_on_maybe_uninit_and_mixed_keys() {
    use crate::plan::abi_flat::{LaneComponent, ProductNode, TaggedLane, TaggedShape};
    use mires_object::jir::types::{
        FloatWidth, JsShape, PointerForm, StructBoundaryKind, TransparentField, VariantIdx,
    };

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let f64_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let str_ty = TypeId(4);
    let ref_str_ty = TypeId(5);
    let i64_ty = TypeId(6);
    let arr_ty = TypeId(7);
    let pair_ty = TypeId(8);
    let maybe_uninit_pair_ty = TypeId(9);
    let zst_ty = TypeId(10);

    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(TypeDescriptor {
        id: f64_ty,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: JsFacts::plain(f64_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(bool_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(str_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(ref_str_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: i64_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W64,
            }),
            ..JsFacts::plain(i64_ty)
        },
    });
    interns.intern_type(mk_arr(arr_ty, u32_ty, 4));
    let d_pair = mk_struct(
        &mut interns,
        pair_ty,
        801,
        &[("a", u32_ty), ("b", f64_ty)],
        RepresentationCandidate::None,
    );
    interns.intern_type(d_pair);
    interns.intern_type(mk_zst(zst_ty));

    // Transparent `MaybeUninit<Pair>` wrapper (`crosses_transparent_union = true`).
    let mut mu_desc = mk_struct(
        &mut interns,
        maybe_uninit_pair_ty,
        802,
        &[("value", pair_ty)],
        RepresentationCandidate::None,
    );
    mu_desc.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: pair_ty,
    });
    mu_desc.js.peeled = pair_ty;
    mu_desc.js.crosses_transparent_union = true;
    interns.intern_type(mu_desc);

    // 1. Plain struct with mixed field types + `MaybeUninit` + `split_i64_fields`.
    let rich_ty = TypeId(20);
    let d_rich = mk_struct(
        &mut interns,
        rich_ty,
        803,
        &[
            ("i", u32_ty),
            ("f", f64_ty),
            ("b", bool_ty),
            ("s", ref_str_ty),
            ("big", i64_ty),
            ("split", i64_ty),
            ("obj", pair_ty),
            ("mu", maybe_uninit_pair_ty),
        ],
        RepresentationCandidate::None,
    );
    interns.intern_type(d_rich);
    let split = std::collections::BTreeSet::from([(rich_ty, 5u32)]);
    let fresh_rich = fresh_container_for_with_plans(
        &interns.types,
        &interns,
        rich_ty,
        true,
        None,
        None,
        Some(&split),
    )
    .expect("fresh rich struct");
    assert_eq!(
        jsast::expr_to_string(&fresh_rich),
        r#"{ i: 0, f: -0, b: false, s: "", big: null, split$lo: 0, split$hi: 0, obj: null, mu: undefined }"#
    );

    // 2. `StdHashMap` boundary struct stays empty `{}` so `v.size !== undefined || v.c !== undefined`
    //    guards never misfire.
    let hm_ty = TypeId(21);
    let mut d_hm = mk_struct(
        &mut interns,
        hm_ty,
        804,
        &[("c", u32_ty)],
        RepresentationCandidate::None,
    );
    if let Some(meta) = d_hm.struct_meta_mut() {
        meta.boundary_kind = StructBoundaryKind::StdHashMap;
    }
    interns.intern_type(d_hm);
    assert_eq!(
        jsast::expr_to_string(&fresh_container_for(&interns.types, &interns, hm_ty, true).unwrap()),
        "{}"
    );

    // 3. Uniform IntTag enum with typed joins across variants:
    //    - `k_int_float`: u32 + f64 -> `-0` (keeps Double)
    //    - `k_heap`: Pair + [u32; 4] + &str -> `null` (keeps HeapObject)
    //    - `k_bool`: bool -> `false`
    //    - `k_str`: &str -> `""`
    //    - `k_mixed`: u32 + Pair -> `undefined` (genuinely polymorphic)
    //    - `k_mu`: MaybeUninit<Pair> -> `undefined`
    let e_join = TypeId(22);
    let d_join = mk_int_tag_enum(
        &mut interns,
        e_join,
        805,
        &[
            (
                "V0",
                &[
                    ("k_int_float", u32_ty),
                    ("k_heap", pair_ty),
                    ("k_bool", bool_ty),
                    ("k_str", ref_str_ty),
                    ("k_mixed", u32_ty),
                    ("k_mu", maybe_uninit_pair_ty),
                ],
            ),
            (
                "V1",
                &[
                    ("k_int_float", f64_ty),
                    ("k_heap", arr_ty),
                    ("k_mixed", pair_ty),
                ],
            ),
            ("V2", &[("k_heap", ref_str_ty)]),
            ("Empty", &[]),
        ],
    );
    interns.intern_type(d_join);
    let padded_empty = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e_join,
        jsast::object_of(vec![(TAG, jsast::num(3))]),
    );
    assert_eq!(
        jsast::expr_to_string(&padded_empty),
        r#"{ TAG: 3, k_int_float: -0, k_heap: null, k_bool: false, k_str: "", k_mixed: undefined, k_mu: undefined }"#
    );
    let fresh_join =
        fresh_container_for(&interns.types, &interns, e_join, true).expect("fresh enum");
    assert_eq!(
        jsast::expr_to_string(&fresh_join),
        r#"{ TAG: 0, k_int_float: -0, k_heap: null, k_bool: false, k_str: "", k_mixed: undefined, k_mu: undefined }"#
    );

    // 4. `tagged_product_canonical_value` with slot reuse emits typed inactive placeholders on
    //    uniform IntTag enums when `optimized == true`.
    let e_reuse = TypeId(23);
    let d_reuse = mk_int_tag_enum(
        &mut interns,
        e_reuse,
        806,
        &[("Num", &[("n", u32_ty)]), ("Flt", &[("f", f64_ty)])],
    );
    interns.intern_type(d_reuse);
    let tagged = TaggedShape {
        ty: e_reuse,
        payload_lanes: 1,
        fields: vec![(0, 0), (1, 0)],
        lanes: vec![
            TaggedLane {
                variant: 0,
                field: 0,
                slot_offset: 0,
                present_variants: vec![0],
                node: ProductNode::Leaf {
                    ty: u32_ty,
                    components: vec![LaneComponent::Value],
                },
                may_hold_object: vec![false],
            },
            TaggedLane {
                variant: 1,
                field: 0,
                slot_offset: 0,
                present_variants: vec![1],
                node: ProductNode::Leaf {
                    ty: f64_ty,
                    components: vec![LaneComponent::Value],
                },
                may_hold_object: vec![false],
            },
        ],
    };
    let rebuilt = product::tagged_product_canonical_value(
        &interns.types,
        &interns,
        &tagged,
        jsast::id("t"),
        vec![jsast::id("p")],
        true,
    )
    .expect("canonical tagged product");
    assert_eq!(
        jsast::expr_to_string(&rebuilt),
        "{ TAG: t, n: t === 0 ? p : 0, f: t === 1 ? p : -0 }"
    );
    let _ = VariantIdx(0);
}

#[expect(
    clippy::too_many_lines,
    reason = "unit test constructs AABB/Node/BigFlat fixtures and verifies fresh_container, uninit, zero_value, and Speed/Size clones"
)]
#[test]
fn flat_fields_fresh_container_uninit_zero_and_clone_including_release_size() {
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::types::{AdtKind, FloatWidth, StructMeta};

    use crate::plan::flat_fields::{
        FlatArrayLayout, FlatFieldsEntry, FlatFieldsPlan, FlatLeaf, FlatLeafKind, FlatStep,
        FlatStructField, FlatStructLayout,
    };

    let mut interns = Interns::new();
    let f64_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let arr2_ty = TypeId(3);
    let aabb_ty = TypeId(4);
    let node_ty = TypeId(5);
    let big_flat_ty = TypeId(6);

    interns.intern_type(TypeDescriptor {
        id: f64_ty,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
        js: JsFacts::plain(f64_ty),
    });
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(TypeDescriptor {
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
    let mk_struct =
        |interns: &mut Interns, id: TypeId, hash: u64, name: &str, fs: &[(&str, TypeId)]| {
            let sname = interns.intern_str(name);
            let mut fields = IndexVec::new();
            let mut off = 0u64;
            for &(fname, fty) in fs {
                let fid = interns.intern_str(fname);
                fields.push(FieldDescriptor {
                    key: FieldKey::Name(fid),
                    ty: fty,
                    offset: off,
                });
                off += 8;
            }
            TypeDescriptor {
                id,
                name: Some(sname),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields,
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(off.max(8), NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(id)
                },
            }
        };
    let d_aabb = mk_struct(
        &mut interns,
        aabb_ty,
        10,
        "AABB",
        &[("lower", arr2_ty), ("upper", arr2_ty)],
    );
    interns.intern_type(d_aabb);
    let d_node = mk_struct(
        &mut interns,
        node_ty,
        11,
        "Node",
        &[("bbox", aabb_ty), ("id", u32_ty)],
    );
    interns.intern_type(d_node);
    // 4 deep-cloning array fields so `struct_needs_clone_helper_size` triggers in `ClonePolicy::Size`.
    let d_big = mk_struct(
        &mut interns,
        big_flat_ty,
        12,
        "BigFlat",
        &[
            ("a", arr2_ty),
            ("b", arr2_ty),
            ("c", arr2_ty),
            ("d", arr2_ty),
        ],
    );
    interns.intern_type(d_big);

    let mut entries = BTreeMap::new();
    entries.insert(
        arr2_ty,
        FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
            len: 2,
            elem_ty: f64_ty,
            elem_kind: FlatLeafKind::DirectScalar,
            keys: vec!["_0".into(), "_1".into()],
        }),
    );
    entries.insert(
        aabb_ty,
        FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
            fields: vec![
                FlatStructField::FlatArray {
                    prefix: "lower".into(),
                    array_ty: arr2_ty,
                    len: 2,
                    elem_ty: f64_ty,
                    elem_kind: FlatLeafKind::DirectScalar,
                    keys: vec!["lower$0".into(), "lower$1".into()],
                },
                FlatStructField::FlatArray {
                    prefix: "upper".into(),
                    array_ty: arr2_ty,
                    len: 2,
                    elem_ty: f64_ty,
                    elem_kind: FlatLeafKind::DirectScalar,
                    keys: vec!["upper$0".into(), "upper$1".into()],
                },
            ],
            total_js_keys: 4,
        }),
    );
    entries.insert(
        node_ty,
        FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
            fields: vec![
                FlatStructField::FlatStruct {
                    prefix: "bbox".into(),
                    child_ty: aabb_ty,
                    child_is_flattened: true,
                    leaves: vec![
                        FlatLeaf {
                            suffix: "lower$0".into(),
                            full_key: "bbox$lower$0".into(),
                            ty: f64_ty,
                            kind: FlatLeafKind::DirectScalar,
                            path: vec![FlatStep::Field(0), FlatStep::ConstIndex(0)],
                        },
                        FlatLeaf {
                            suffix: "lower$1".into(),
                            full_key: "bbox$lower$1".into(),
                            ty: f64_ty,
                            kind: FlatLeafKind::DirectScalar,
                            path: vec![FlatStep::Field(0), FlatStep::ConstIndex(1)],
                        },
                        FlatLeaf {
                            suffix: "upper$0".into(),
                            full_key: "bbox$upper$0".into(),
                            ty: f64_ty,
                            kind: FlatLeafKind::DirectScalar,
                            path: vec![FlatStep::Field(1), FlatStep::ConstIndex(0)],
                        },
                        FlatLeaf {
                            suffix: "upper$1".into(),
                            full_key: "bbox$upper$1".into(),
                            ty: f64_ty,
                            kind: FlatLeafKind::DirectScalar,
                            path: vec![FlatStep::Field(1), FlatStep::ConstIndex(1)],
                        },
                    ],
                },
                FlatStructField::Direct {
                    key: "id".into(),
                    ty: u32_ty,
                },
            ],
            total_js_keys: 5,
        }),
    );
    entries.insert(
        big_flat_ty,
        FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
            fields: ["a", "b", "c", "d"]
                .into_iter()
                .map(|p| FlatStructField::FlatArray {
                    prefix: p.into(),
                    array_ty: arr2_ty,
                    len: 2,
                    elem_ty: f64_ty,
                    elem_kind: FlatLeafKind::DirectScalar,
                    keys: vec![format!("{p}$0"), format!("{p}$1")],
                })
                .collect(),
            total_js_keys: 8,
        }),
    );
    let ff = FlatFieldsPlan::from_entries(entries);
    let plans = FlatPlans {
        flat_fields: Some(&ff),
        ..FlatPlans::default()
    };

    // 1. fresh_container uses typed_placeholder_expr (`-0` for f64, `0` for u32).
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for_with_flat_plans(&interns.types, &interns, arr2_ty, true, plans)
                .unwrap()
        ),
        "{ _0: -0, _1: -0 }"
    );
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for_with_flat_plans(&interns.types, &interns, node_ty, true, plans)
                .unwrap()
        ),
        "{ bbox$lower$0: -0, bbox$lower$1: -0, bbox$upper$0: -0, bbox$upper$1: -0, id: 0 }"
    );

    // 2. uninit and zero_value emit flat `{ _0: 0, _1: 0 }` and flat leaf zeros.
    assert_eq!(
        jsast::expr_to_string(&uninit_with_flat_plans(&interns.types, arr2_ty, plans)),
        "{ _0: 0, _1: 0 }"
    );
    assert_eq!(
        jsast::expr_to_string(&uninit_with_flat_plans(&interns.types, node_ty, plans)),
        "{ bbox$lower$0: 0, bbox$lower$1: 0, bbox$upper$0: 0, bbox$upper$1: 0, id: 0 }"
    );
    let heap = crate::analysis::heap::HeapPlan::default();
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap_plan_with_flat_plans(
                &interns.types,
                &interns,
                arr2_ty,
                &heap,
                plans,
            )
            .unwrap()
        ),
        "{ _0: 0, _1: 0 }"
    );
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap_plan_with_flat_plans(
                &interns.types,
                &interns,
                node_ty,
                &heap,
                plans,
            )
            .unwrap()
        ),
        "{ bbox$lower$0: 0, bbox$lower$1: 0, bbox$upper$0: 0, bbox$upper$1: 0, id: 0 }"
    );

    // 3. clone_expr clones StandaloneArray and FlattenedStruct by leaf keys (ZERO `.slice()`).
    let nc = crate::lower::NestedClone::default();
    let cloned_arr = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        arr2_ty,
        jsast::id("v"),
        nc,
        ClonePolicy::Speed,
        plans,
    ));
    assert_eq!(cloned_arr, "{ _0: v._0, _1: v._1 }");
    let cloned_node = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        node_ty,
        jsast::id("n"),
        nc,
        ClonePolicy::Speed,
        plans,
    ));
    assert_eq!(
        cloned_node,
        "{ bbox$lower$0: n.bbox$lower$0, bbox$lower$1: n.bbox$lower$1, bbox$upper$0: n.bbox$upper$0, bbox$upper$1: n.bbox$upper$1, id: n.id }"
    );
    // Fresh object literal elides redundant clone.
    let fresh_lit = jsast::object_of(vec![("_0", jsast::num(1)), ("_1", jsast::num(2))]);
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_flat_plans(
            &interns.types,
            &interns,
            arr2_ty,
            fresh_lit,
            nc,
            ClonePolicy::Speed,
            plans,
        )),
        "{ _0: 1, _1: 2 }"
    );
    // ReleaseSize outlined struct clone helper also uses flattened leaf keys (ZERO `.slice()`).
    let helper_name = JsName::new(clone_helper_name(big_flat_ty, nc, ClonePolicy::Size));
    let helper = build_clone_helper_lowering(
        &helper_name,
        &interns.types,
        &interns,
        big_flat_ty,
        nc,
        ClonePolicy::Size,
        plans,
    )
    .expect("ReleaseSize flat struct helper");
    let helper_js = jsast::stmt_to_string(&helper.decl);
    assert!(
        helper_js.contains("a$0: $v.a$0")
            && helper_js.contains("d$1: $v.d$1")
            && !helper_js.contains(".slice("),
        "ReleaseSize helper must clone flattened keys without .slice():\n{helper_js}"
    );
}

#[test]
fn native_string_zero_and_clone_omit_cap_when_capacity_unobserved() {
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::types::{AdtKind, StructMeta};

    let mut interns = Interns::new();
    let str_ty = TypeId(100);
    let s_string = interns.intern_str("String");
    let s_vec = interns.intern_str("vec");
    let u32_ty = TypeId(101);
    interns.intern_type(mk_u32(u32_ty));
    let mut fields = IndexVec::new();
    fields.push(FieldDescriptor {
        key: FieldKey::Name(s_vec),
        ty: u32_ty,
        offset: 0,
    });
    interns.intern_type(TypeDescriptor {
        id: str_ty,
        name: Some(s_string),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields,
                meta: StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(str_ty)
        },
    });

    // Zero value: unobserved -> `{ s: "" }`; observed or `heap == None` -> `{ s: "", cap: 0 }`.
    let heap_no_cap =
        crate::analysis::heap::HeapPlan::test_unregistered().with_string_capacity_observed(false);
    let heap_cap =
        crate::analysis::heap::HeapPlan::test_unregistered().with_string_capacity_observed(true);
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap_plan_with_flat_plans(
                &interns.types,
                &interns,
                str_ty,
                &heap_no_cap,
                FlatPlans::default(),
            )
            .unwrap()
        ),
        r#"{ s: "" }"#
    );
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap_plan_with_flat_plans(
                &interns.types,
                &interns,
                str_ty,
                &heap_cap,
                FlatPlans::default(),
            )
            .unwrap()
        ),
        r#"{ s: "", cap: 0 }"#
    );
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap(&interns.types, &interns, str_ty, true, false).unwrap()
        ),
        r#"{ s: "", cap: 0 }"#
    );

    // Clone: `Some(false)` -> `{ s: v.s }`; `Some(true)` or `None` -> `{ s: v.s, cap: v.cap }`.
    let nc = crate::lower::NestedClone {
        native_string: true,
        ..crate::lower::NestedClone::default()
    };
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_flat_plans(
            &interns.types,
            &interns,
            str_ty,
            jsast::id("v"),
            nc,
            ClonePolicy::Speed,
            FlatPlans {
                string_capacity_observed: Some(false),
                ..FlatPlans::default()
            },
        )),
        "{ s: v.s }"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_flat_plans(
            &interns.types,
            &interns,
            str_ty,
            jsast::id("v"),
            nc,
            ClonePolicy::Speed,
            FlatPlans {
                string_capacity_observed: Some(true),
                ..FlatPlans::default()
            },
        )),
        "{ s: v.s, cap: v.cap }"
    );
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_flat_plans(
            &interns.types,
            &interns,
            str_ty,
            jsast::id("v"),
            nc,
            ClonePolicy::Speed,
            FlatPlans::default(),
        )),
        "{ s: v.s, cap: v.cap }"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end compact per-variant IntTag normalization, fresh/zero/clone, and Node execution test"
)]
fn compact_per_variant_int_tag_shapes_normalize_fresh_zero_clone_and_execute_in_node() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let zst_ty = TypeId(2);
    let arr_ty = TypeId(3);
    let ptr_ty = TypeId(4);
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(mk_zst(zst_ty));
    interns.intern_type(mk_arr(arr_ty, u32_ty, 2));
    // Non-cloning heap-object-like thin reference (`needs_clone = false`, `PlaceholderKind::HeapObj`).
    interns.intern_type(TypeDescriptor {
        id: ptr_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: arr_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ptr_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(
                mires_object::jir::types::PointerForm::Thin,
            ),
            is_freeze: false,
        },
    });

    // 1. 5-variant disjoint enum (7 distinct union keys, max variant = 2 non-ZST fields + ZST):
    //    must select `CompactPerVariant`.
    let e_map = TypeId(50);
    let mut d_map = mk_int_tag_enum(
        &mut interns,
        e_map,
        500,
        &[
            ("Empty", &[]),
            (
                "Value",
                &[("key_hash", u32_ty), ("entry", ptr_ty), ("_m", zst_ty)],
            ),
            ("Collision", &[("key_hash", u32_ty), ("entries", arr_ty)]),
            ("Bitmap", &[("bitmap", u32_ty), ("nodes", arr_ty)]),
            (
                "Array",
                &[("count", u32_ty), ("nodes", arr_ty), ("index", u32_ty)],
            ),
        ],
    );
    if let TypeKind::Adt {
        kind: mires_object::jir::types::AdtKind::Enum {
            ref mut tag_layout, ..
        },
        ..
    } = d_map.kind
    {
        *tag_layout = EnumTagLayout::Direct(IntWidth::W8);
    }
    interns.intern_type(d_map);
    assert!(matches!(
        int_tag_shape(&interns.types, &interns, e_map),
        Some(IntTagShape::CompactPerVariant { ref variants, ref union_keys })
            if variants.len() == 5 && union_keys.len() == 7
    ));
    assert_eq!(uniform_int_tag_keys(&interns.types, &interns, e_map), None);

    // 2. 3-variant 6-key shallow enum (each variant has 2 fields): `CompactPerVariant`.
    let e_node = TypeId(51);
    let d_node = mk_int_tag_enum(
        &mut interns,
        e_node,
        501,
        &[
            ("Signal", &[("current", u32_ty), ("pending", ptr_ty)]),
            ("Computed", &[("value", u32_ty), ("getter", ptr_ty)]),
            ("Effect", &[("run", ptr_ty), ("cleanup", ptr_ty)]),
        ],
    );
    interns.intern_type(d_node);
    assert!(matches!(
        int_tag_shape(&interns.types, &interns, e_node),
        Some(IntTagShape::CompactPerVariant { ref variants, ref union_keys })
            if variants.len() == 3 && union_keys.len() == 6
    ));

    // 3. Fail-closed / monomorphic preservation checks:
    //    - 3-variant small <= 4 merged-key enum stays `Uniform`.
    let e_small3 = TypeId(52);
    let d_small3 = mk_int_tag_enum(
        &mut interns,
        e_small3,
        502,
        &[
            ("Unchanged", &[]),
            ("Removed", &[]),
            ("Replaced", &[("_0", ptr_ty)]),
        ],
    );
    interns.intern_type(d_small3);
    assert!(matches!(
        int_tag_shape(&interns.types, &interns, e_small3),
        Some(IntTagShape::Uniform(_))
    ));
    //    - 2-variant 6-key enum stays `Uniform`.
    let e_two6 = TypeId(53);
    let d_two6 = mk_int_tag_enum(
        &mut interns,
        e_two6,
        503,
        &[
            ("Left", &[("a", u32_ty), ("b", u32_ty), ("c", u32_ty)]),
            ("Right", &[("d", u32_ty), ("e", u32_ty), ("f", u32_ty)]),
        ],
    );
    interns.intern_type(d_two6);
    assert!(matches!(
        int_tag_shape(&interns.types, &interns, e_two6),
        Some(IntTagShape::Uniform(_))
    ));
    //    - Host-boundary enum fails closed (`None`).
    let e_host = TypeId(54);
    let mut d_host = mk_int_tag_enum(
        &mut interns,
        e_host,
        504,
        &[
            ("A", &[("k0", u32_ty), ("k1", u32_ty)]),
            ("B", &[("k2", u32_ty), ("k3", u32_ty)]),
            ("C", &[("k4", u32_ty), ("k5", u32_ty)]),
        ],
    );
    if let TypeKind::Adt {
        ref mut boundary, ..
    } = d_host.kind
    {
        *boundary = PinnedBoundary::Host;
    }
    interns.intern_type(d_host);
    assert_eq!(int_tag_shape(&interns.types, &interns, e_host), None);

    // 4. Literal normalization keeps ONLY variant's own non-ZST keys (and strips ZST `_m`).
    let lit_empty = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e_map,
        jsast::object_of(vec![(TAG, jsast::num(0))]),
    );
    assert_eq!(jsast::expr_to_string(&lit_empty), "{ TAG: 0 }");

    let lit_val = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e_map,
        jsast::object_of(vec![
            (TAG, jsast::num(1)),
            ("key_hash", jsast::id("h")),
            ("entry", jsast::id("e")),
            ("_m", jsast::undefined()),
        ]),
    );
    assert_eq!(
        jsast::expr_to_string(&lit_val),
        "{ TAG: 1, key_hash: h, entry: e }"
    );

    let lit_comp = pad_uniform_int_tag_expr(
        &interns.types,
        &interns,
        e_node,
        jsast::object_of(vec![
            (TAG, jsast::num(1)),
            ("value", jsast::id("v")),
            ("getter", jsast::id("g")),
        ]),
    );
    assert_eq!(
        jsast::expr_to_string(&lit_comp),
        "{ TAG: 1, value: v, getter: g }"
    );

    // 5. `fresh_container_for` pre-populates only `{ TAG: 0 }` (slot 0) on compact enums.
    assert_eq!(
        jsast::expr_to_string(&fresh_container_for(&interns.types, &interns, e_map, true).unwrap()),
        "{ TAG: 0 }"
    );

    // 6. `zero_value` emits only variant 0's own fields.
    assert_eq!(
        jsast::expr_to_string(&zero_value(&interns.types, &interns, e_map).unwrap()),
        "{ TAG: 0 }"
    );

    // 7. Shallow & deep clones emit compact per-variant literals (NEVER `Object.assign`, NEVER
    //    copying `$rc`), and `ClonePolicy::Size` outlines to a compact `switch ($v.TAG)` helper.
    let node_clone_js = jsast::expr_to_string(&clone_expr(
        &interns.types,
        &interns,
        e_node,
        jsast::id("v"),
    ));
    assert!(
        !node_clone_js.contains("Object.assign"),
        "compact shallow enum clone must not use Object.assign: {node_clone_js}"
    );
    assert_eq!(
        node_clone_js,
        "v.TAG === 0 ? { TAG: 0, current: v.current, pending: v.pending } : v.TAG === 1 ? { TAG: 1, value: v.value, getter: v.getter } : { TAG: 2, run: v.run, cleanup: v.cleanup }"
    );

    let map_clone_js =
        jsast::expr_to_string(&clone_expr(&interns.types, &interns, e_map, jsast::id("v")));
    assert!(
        !map_clone_js.contains("Object.assign"),
        "compact deep enum clone must not use Object.assign: {map_clone_js}"
    );
    assert!(
        map_clone_js.contains("{ TAG: 0 }")
            && map_clone_js
                .contains("{ TAG: 2, key_hash: v.key_hash, entries: v.entries.slice() }"),
        "compact deep enum clone must rebuild exact per-variant objects:\n{map_clone_js}"
    );

    assert!(type_needs_clone_helper(
        &interns.types,
        &interns,
        e_map,
        ClonePolicy::Size
    ));
    let size_helper = build_large_enum_clone_lowering(
        &JsName::new("$clone_map".to_owned()),
        &interns.types,
        &interns,
        e_map,
        crate::lower::NestedClone::default(),
        ClonePolicy::Size,
        FlatPlans::default(),
    )
    .expect("compact Size clone helper");
    let size_helper_js = jsast::stmt_to_string(&size_helper.decl);
    assert!(
        !size_helper_js.contains("Object.assign"),
        "compact Size clone helper must not use Object.assign:\n{size_helper_js}"
    );

    // 8. Execute both inline clone and outlined Size helper in Node.js verifying `$rc` is never
    //    copied and nested arrays are deep-cloned.
    let script = format!(
        r#"
        const assert = require('assert');
        const cloneNode = (v) => ({node_clone_js});
        const cloneMap = (v) => ({map_clone_js});
        {size_helper_js}

        const n0 = {{ TAG: 1, value: 42, getter: {{ fn: 1 }}, $rc: 7 }};
        const n1 = cloneNode(n0);
        assert.deepStrictEqual(Object.keys(n1), ['TAG', 'value', 'getter']);
        assert.strictEqual(n1.value, 42);
        assert.strictEqual(n1.getter, n0.getter);
        assert.strictEqual('$rc' in n1, false);

        const m0 = {{ TAG: 2, key_hash: 99, entries: [1, 2], $rc: 3 }};
        const m1 = cloneMap(m0);
        assert.deepStrictEqual(Object.keys(m1), ['TAG', 'key_hash', 'entries']);
        assert.notStrictEqual(m1.entries, m0.entries);
        assert.deepStrictEqual(m1.entries, [1, 2]);
        assert.strictEqual('$rc' in m1, false);

        const mEmpty = cloneMap({{ TAG: 0, $rc: 5 }});
        assert.deepStrictEqual(Object.keys(mEmpty), ['TAG']);
        assert.strictEqual(mEmpty.TAG, 0);

        const m2 = $clone_map(m0);
        assert.deepStrictEqual(Object.keys(m2), ['TAG', 'key_hash', 'entries']);
        assert.notStrictEqual(m2.entries, m0.entries);
        assert.strictEqual('$rc' in m2, false);
        const mEmpty2 = $clone_map({{ TAG: 0, $rc: 5 }});
        assert.deepStrictEqual(Object.keys(mEmpty2), ['TAG']);
        console.log('OK');
        "#
    );
    let out = std::process::Command::new("node")
        .args(["-e", &script])
        .output()
        .expect("run node");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn tagged_small_enum_virtual_product_helpers_handle_unit_and_shared_key_variants() {
    use crate::plan::abi_flat::{LaneComponent, ProductNode, TaggedLane, TaggedShape};

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let ptr_ty = TypeId(2);
    interns.intern_type(mk_u32(u32_ty));
    interns.intern_type(TypeDescriptor {
        id: ptr_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ptr_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(
                mires_object::jir::types::PointerForm::Thin,
            ),
            is_freeze: false,
        },
    });

    // 1. 3-variant `UpdateResult`-shaped enum: `Unchanged | Removed | Replaced(ptr)` (Uniform).
    let e_upd = TypeId(60);
    let d_upd = mk_int_tag_enum(
        &mut interns,
        e_upd,
        600,
        &[
            ("Unchanged", &[]),
            ("Removed", &[]),
            ("Replaced", &[("_0", ptr_ty)]),
        ],
    );
    interns.intern_type(d_upd);
    let shape_upd = TaggedShape {
        ty: e_upd,
        payload_lanes: 1,
        fields: vec![(2, 0)],
        lanes: vec![TaggedLane {
            variant: 2,
            field: 0,
            present_variants: vec![2],
            node: ProductNode::Leaf {
                ty: ptr_ty,
                components: vec![LaneComponent::Value],
            },
            may_hold_object: vec![true],
            slot_offset: 0,
        }],
    };
    assert!(shape_upd.is_small_virtual_enum(&interns.types));
    assert_eq!(shape_upd.active_variants_for_slot(0), vec![2]);
    assert!(shape_upd.slot_may_hold_object(0));
    assert_eq!(
        tagged_construct_slot_writes(&interns.types, &interns, &shape_upd, 0, &[]),
        Some((jsast::num(0), Vec::new()))
    );
    assert_eq!(
        tagged_construct_slot_writes(&interns.types, &interns, &shape_upd, 2, &[jsast::id("n")]),
        Some((jsast::num(2), vec![(0, jsast::id("n"))]))
    );
    assert_eq!(
        jsast::expr_to_string(
            &tagged_field_from_slots(
                &interns.types,
                &interns,
                &shape_upd,
                2,
                0,
                &[jsast::id("p")]
            )
            .expect("field read")
        ),
        "p"
    );
    assert_eq!(
        jsast::expr_to_string(
            &tagged_variant_canonical_value(
                &interns.types,
                &interns,
                &shape_upd,
                0,
                &[jsast::id("p")],
                true
            )
            .expect("canonical v0")
        ),
        "{ TAG: 0, _0: null }"
    );
    assert_eq!(
        jsast::expr_to_string(
            &tagged_variant_canonical_value(
                &interns.types,
                &interns,
                &shape_upd,
                2,
                &[jsast::id("p")],
                true
            )
            .expect("canonical v2")
        ),
        "{ TAG: 2, _0: p }"
    );

    // 2. Shared key at DIFFERENT field indices: `V0 { x: u32, y: ptr } | V1 { y: ptr } | V2`.
    let e_shared = TypeId(61);
    let d_shared = mk_int_tag_enum(
        &mut interns,
        e_shared,
        601,
        &[
            ("V0", &[("x", u32_ty), ("y", ptr_ty)]),
            ("V1", &[("y", ptr_ty)]),
            ("V2", &[]),
        ],
    );
    interns.intern_type(d_shared);
    let shape_shared = TaggedShape {
        ty: e_shared,
        payload_lanes: 2,
        fields: vec![(0, 0), (0, 1), (1, 0)],
        lanes: vec![
            TaggedLane {
                variant: 0,
                field: 0,
                present_variants: vec![0],
                node: ProductNode::Leaf {
                    ty: u32_ty,
                    components: vec![LaneComponent::Value],
                },
                may_hold_object: vec![false],
                slot_offset: 0,
            },
            TaggedLane {
                variant: 0,
                field: 1,
                present_variants: vec![0, 1],
                node: ProductNode::Leaf {
                    ty: ptr_ty,
                    components: vec![LaneComponent::Value],
                },
                may_hold_object: vec![true],
                slot_offset: 1,
            },
        ],
    };
    assert_eq!(shape_shared.active_variants_for_slot(0), vec![0]);
    assert!(!shape_shared.slot_may_hold_object(0));
    assert_eq!(shape_shared.active_variants_for_slot(1), vec![0, 1]);
    assert!(shape_shared.slot_may_hold_object(1));
    // Variant 1 field 0 (`y`) must resolve to slot 1 (shared with Variant 0 field 1)!
    assert_eq!(
        jsast::expr_to_string(
            &tagged_field_from_slots(
                &interns.types,
                &interns,
                &shape_shared,
                1,
                0,
                &[jsast::id("s0"), jsast::id("s1")]
            )
            .expect("v1.y reads slot 1")
        ),
        "s1"
    );
    assert_eq!(
        tagged_construct_slot_writes(
            &interns.types,
            &interns,
            &shape_shared,
            1,
            &[jsast::id("yv")]
        ),
        Some((jsast::num(1), vec![(1, jsast::id("yv"))]))
    );
}

#[test]
fn flat_fields_unboxed_string_fresh_uninit_zero_and_clone() {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use crate::lower::js::value::clone_helpers::{build_clone_helper_lowering, clone_helper_name};
    use crate::plan::flat_fields::{
        FlatFieldsEntry, FlatFieldsPlan, FlatStructField, FlatStructLayout,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeKind,
    };

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let string_ty = TypeId(2);
    let entry_ty = TypeId(3);
    let big_entry_ty = TypeId(4);

    let mut u32_js = JsFacts::plain(u32_ty);
    u32_js.shape = JsShape::Int(IntFacts {
        width: IntWidth::W32,
        signed: false,
    });
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });

    let mut add_struct = |id: TypeId, hash: u64, name: &str, flds: &[(&str, TypeId)], cand| {
        let s_name = interns.intern_str(name);
        let fields: IndexVec<_, _> = flds
            .iter()
            .enumerate()
            .map(|(i, (k, fty))| FieldDescriptor {
                key: FieldKey::Name(interns.intern_str(k)),
                ty: *fty,
                offset: (i * 24) as u64,
            })
            .collect();
        interns.types.insert(TypeDescriptor {
            id,
            name: Some(s_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields,
                    meta: StructMeta {
                        candidate: cand,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized((flds.len() * 24) as u64, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(id)
            },
        });
    };

    add_struct(
        string_ty,
        100,
        "String",
        &[("vec", u32_ty)],
        StructCandidate::String,
    );
    add_struct(
        entry_ty,
        101,
        "Entry",
        &[("key", string_ty), ("val", u32_ty)],
        StructCandidate::None,
    );
    // 4 `String` fields so `struct_needs_clone_helper_size` outlines a `ReleaseSize` clone helper.
    add_struct(
        big_entry_ty,
        102,
        "BigEntry",
        &[
            ("k0", string_ty),
            ("k1", string_ty),
            ("k2", string_ty),
            ("k3", string_ty),
        ],
        StructCandidate::None,
    );

    let mut entries = BTreeMap::new();
    entries.insert(
        entry_ty,
        FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
            fields: vec![
                FlatStructField::UnboxedString {
                    key: "key".into(),
                    ty: string_ty,
                },
                FlatStructField::Direct {
                    key: "val".into(),
                    ty: u32_ty,
                },
            ],
            total_js_keys: 2,
        }),
    );
    entries.insert(
        big_entry_ty,
        FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
            fields: ["k0", "k1", "k2", "k3"]
                .into_iter()
                .map(|k| FlatStructField::UnboxedString {
                    key: k.into(),
                    ty: string_ty,
                })
                .collect(),
            total_js_keys: 4,
        }),
    );
    let ff = FlatFieldsPlan::from_entries(entries);
    let plans = FlatPlans {
        flat_fields: Some(&ff),
        string_capacity_observed: Some(false),
        ..FlatPlans::default()
    };
    let heap = crate::analysis::heap::HeapPlan::default()
        .with_native_string(true)
        .with_string_capacity_observed(false);

    // 1. fresh_container, uninit, and zero_value emit bare `""` (NOT `{ s: "" }`).
    assert_eq!(
        jsast::expr_to_string(
            &fresh_container_for_with_flat_plans(&interns.types, &interns, entry_ty, true, plans)
                .unwrap()
        ),
        r#"{ key: "", val: 0 }"#
    );
    assert_eq!(
        jsast::expr_to_string(&uninit_with_flat_plans(&interns.types, entry_ty, plans)),
        r#"{ key: "", val: 0 }"#
    );
    assert_eq!(
        jsast::expr_to_string(
            &zero_value_for_heap_plan_with_flat_plans(
                &interns.types,
                &interns,
                entry_ty,
                &heap,
                plans,
            )
            .unwrap()
        ),
        r#"{ key: "", val: 0 }"#
    );

    // 2. clone_expr copies the bare string property directly (ZERO `{ s: ... }` wrapper).
    let nc = crate::lower::NestedClone {
        native_string: true,
        ..crate::lower::NestedClone::default()
    };
    let cloned = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        entry_ty,
        jsast::id("e"),
        nc,
        ClonePolicy::Speed,
        plans,
    ));
    assert_eq!(cloned, "{ key: e.key, val: e.val }");

    // 3. Fresh literal of Entry with UnboxedString elides redundant clone completely.
    let fresh = jsast::object_of(vec![("key", jsast::string("abc")), ("val", jsast::num(7))]);
    assert_eq!(
        jsast::expr_to_string(&clone_expr_with_flat_plans(
            &interns.types,
            &interns,
            entry_ty,
            fresh,
            nc,
            ClonePolicy::Speed,
            plans,
        )),
        r#"{ key: "abc", val: 7 }"#
    );

    // 4. ReleaseSize outlined clone helper copies bare string properties directly too.
    let helper_name = JsName::new(clone_helper_name(big_entry_ty, nc, ClonePolicy::Size));
    let helper = build_clone_helper_lowering(
        &helper_name,
        &interns.types,
        &interns,
        big_entry_ty,
        nc,
        ClonePolicy::Size,
        plans,
    )
    .expect("ReleaseSize UnboxedString struct clone helper");
    let helper_js = jsast::stmt_to_string(&helper.decl);
    assert!(
        helper_js.contains("k0: $v.k0")
            && helper_js.contains("k3: $v.k3")
            && !helper_js.contains("{ s:")
            && !helper_js.contains(".s"),
        "ReleaseSize clone helper for UnboxedString struct must copy bare string props:\n{helper_js}"
    );
}

#[test]
fn static_monomorphic_map_clone_eliminates_runtime_iife() {
    use crate::lower::semantic_ops::map::NativeCollectionKind;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, JsFacts, LayoutFacts, NominalAbi,
        PinnedBoundary, StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor, TypeId,
        TypeKind,
    };

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let committed_hm_ty = TypeId(2);
    let uncommitted_hm_ty = TypeId(3);
    let committed_bt_ty = TypeId(4);
    let uncommitted_bt_ty = TypeId(5);
    let holder_ty = TypeId(6);

    let s_hm = interns.intern_str("HashMap");
    let s_bt = interns.intern_str("BTreeMap");
    let s_holder = interns.intern_str("Holder");
    let s_ctrl = interns.intern_str("ctrl");
    let s_root = interns.intern_str("root");
    let s_c_hm = interns.intern_str("c_hm");
    let s_u_hm = interns.intern_str("u_hm");
    let s_c_bt = interns.intern_str("c_bt");
    let s_u_bt = interns.intern_str("u_bt");

    interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(u32_ty),
    });

    let mut mk_indirect_struct = |id: TypeId, name, field_name, meta: StructMeta| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(field_name),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta,
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        });
    };

    mk_indirect_struct(
        committed_hm_ty,
        s_hm,
        s_ctrl,
        StructMeta {
            boundary_kind: StructBoundaryKind::StdHashMap,
            ..StructMeta::default()
        },
    );
    mk_indirect_struct(
        uncommitted_hm_ty,
        s_hm,
        s_ctrl,
        StructMeta {
            boundary_kind: StructBoundaryKind::StdHashMap,
            ..StructMeta::default()
        },
    );
    mk_indirect_struct(
        committed_bt_ty,
        s_bt,
        s_root,
        StructMeta {
            candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
            ..StructMeta::default()
        },
    );
    mk_indirect_struct(
        uncommitted_bt_ty,
        s_bt,
        s_root,
        StructMeta {
            candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
            ..StructMeta::default()
        },
    );

    let mut holder_js = JsFacts::plain(holder_ty);
    holder_js.is_indirect = true;
    holder_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: holder_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 60,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_holder,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_c_hm),
                        ty: committed_hm_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_u_hm),
                        ty: uncommitted_hm_ty,
                        offset: 8,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_c_bt),
                        ty: committed_bt_ty,
                        offset: 16,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_u_bt),
                        ty: uncommitted_bt_ty,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(32, std::num::NonZeroU64::new(4).unwrap()),
        js: holder_js,
    });

    let nc = crate::lower::NestedClone {
        map: true,
        ..crate::lower::NestedClone::default()
    };

    // 1. Static committed_collections: committed maps copy by reference directly; uncommitted maps
    //    emit direct struct clones; ZERO runtime IIFE or `.size`/`.c` probes!
    let committed = BTreeMap::from([
        (committed_hm_ty, NativeCollectionKind::StdHashMap),
        (committed_bt_ty, NativeCollectionKind::BTreeMap),
    ]);
    let static_plans = FlatPlans {
        committed_collections: Some(&committed),
        ..FlatPlans::default()
    };
    let static_js = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        holder_ty,
        jsast::id("h"),
        nc,
        ClonePolicy::Speed,
        static_plans,
    ));
    assert_eq!(
        static_js,
        "{ c_hm: h.c_hm, u_hm: { ctrl: h.u_hm.ctrl }, c_bt: h.c_bt, u_bt: { root: h.u_bt.root } }",
        "committed_collections must eliminate all runtime $cm IIFEs and shape checks"
    );

    // 2. Fallback (`committed_collections: None`): preserves runtime guard for standalone callers.
    let fallback_js = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        holder_ty,
        jsast::id("h"),
        nc,
        ClonePolicy::Speed,
        FlatPlans::default(),
    ));
    assert!(
        fallback_js.contains("$cm") && fallback_js.contains(".size"),
        "committed_collections: None must preserve fail-closed runtime guard:\n{fallback_js}"
    );
}

#[test]
fn committed_bare_arr_and_boxed_native_vec_eliminate_array_is_array_iifes() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, JsFacts, LayoutFacts, NominalAbi,
        PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let bare_vec_ty = TypeId(2);
    let boxed_vec_ty = TypeId(3);
    let unknown_vec_ty = TypeId(4);
    let holder_ty = TypeId(5);

    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_holder = interns.intern_str("Line");
    let s_bare = interns.intern_str("bare");
    let s_boxed = interns.intern_str("boxed");
    let s_unk = interns.intern_str("unk");

    interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(u32_ty),
    });

    let mut mk_vec = |id: TypeId| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js,
        });
    };
    mk_vec(bare_vec_ty);
    mk_vec(boxed_vec_ty);
    mk_vec(unknown_vec_ty);

    let mut holder_js = JsFacts::plain(holder_ty);
    holder_js.is_indirect = true;
    holder_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: holder_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 50,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_holder,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_bare),
                        ty: bare_vec_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_boxed),
                        ty: boxed_vec_ty,
                        offset: 12,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_unk),
                        ty: unknown_vec_ty,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(36, std::num::NonZeroU64::new(4).unwrap()),
        js: holder_js,
    });

    let nc = crate::lower::NestedClone {
        native_vec: true,
        ..crate::lower::NestedClone::default()
    };

    // 1. Authoritative post-Phase-O `FlatPlans::heap`: `BareArr` -> direct `c.bare`; boxed
    //    native Vec -> direct `{ buf, len }` (zero IIFE, zero Array.isArray).
    let heap = crate::analysis::heap::HeapPlan::default()
        .with_native_vec(true)
        .with_packed_arr_vec_types(BTreeSet::from([bare_vec_ty]))
        .with_bare_arr_vec_types(BTreeSet::from([bare_vec_ty]));
    let plans = FlatPlans {
        heap: Some(&heap),
        ..FlatPlans::default()
    };
    let js = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        holder_ty,
        jsast::id("c"),
        nc,
        ClonePolicy::Speed,
        plans,
    ));
    assert_eq!(
        js,
        "{ bare: c.bare, boxed: { buf: c.boxed.buf, len: c.boxed.len }, unk: { buf: c.unk.buf, len: c.unk.len } }",
        "authoritative HeapPlan must eliminate Array.isArray IIFEs:\n{js}"
    );

    // 2. Complex call expression for boxed Vec keeps `$cv` single-eval IIFE (no double call!).
    let call_boxed = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        boxed_vec_ty,
        jsast::call(jsast::id("get_vec"), vec![]),
        nc,
        ClonePolicy::Speed,
        plans,
    ));
    assert_eq!(
        call_boxed, "(($cv) => ({ buf: $cv.buf, len: $cv.len }))(get_vec())",
        "impure boxed Vec expressions must evaluate once without Array.isArray:\n{call_boxed}"
    );

    // 3. Fail-closed when `FlatPlans::heap` is None (standalone callers): keeps runtime guard.
    let fallback_js = jsast::expr_to_string(&clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        holder_ty,
        jsast::id("c"),
        nc,
        ClonePolicy::Speed,
        FlatPlans::default(),
    ));
    assert_eq!(
        fallback_js,
        "{ bare: (($cv) => Array.isArray($cv) ? $cv : { buf: $cv.buf, len: $cv.len })(c.bare), boxed: (($cv) => Array.isArray($cv) ? $cv : { buf: $cv.buf, len: $cv.len })(c.boxed), unk: (($cv) => Array.isArray($cv) ? $cv : { buf: $cv.buf, len: $cv.len })(c.unk) }",
        "absent HeapPlan must fail closed to runtime Array.isArray guard:\n{fallback_js}"
    );
}
