use super::*;
use crate::jir::interns::Interns;
use crate::jir::repr::Carrier;
use crate::jir::semantic::{AbiSignature, DefinitionId, Signature};
use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::{
    AdtKind, EnumBoundaryKind, EnumMeta, EnumRepr, FieldDescriptor, FieldKey, HeapAllocator,
    IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, RepresentationCandidate,
    SpecializedEnumRepr, StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor, TypeId,
    TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
};
use mires_object::index_vec::IndexVec;

fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let tid = TypeId(id);
    let shape = match kind {
        TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
        _ => JsShape::Plain,
    };
    let mut js = JsFacts::plain(tid);
    js.is_indirect = is_indirect;
    js.needs_clone = is_indirect;
    js.shape = shape;
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js,
    }
}

fn build_map_fixture(indirect_val: bool) -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId) {
    let mut interns = Interns::new();
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let fx = interns.intern_str("x");

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let val_ty = TypeId(3);
    let map_ty = TypeId(4);
    let mut_map_ref = TypeId(5);
    let opt_val = TypeId(6);
    let _key_ref = TypeId(7);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    if indirect_val {
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: fx,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
    } else {
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
    }
    let mut map_desc = mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            args: vec![u32_ty, val_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    map_desc.struct_meta_mut().unwrap().candidate =
        StructCandidate::BTreeMap(HeapAllocator::Global);
    interns.types.insert(map_desc);

    let mut mut_ref = mk_desc(
        5,
        TypeKind::Reference {
            pointee: map_ty,
            mutable: true,
        },
        4,
        false,
    );
    mut_ref.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(mut_ref);

    let mut opt_desc = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            args: vec![val_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: val_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
        true,
    );
    opt_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_desc);

    let mut kref = mk_desc(
        7,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
    );
    kref.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(kref);

    (interns, unit, u32_ty, val_ty, mut_map_ref, opt_val)
}

fn render_stmts(stmts: Vec<Stmt>) -> String {
    jsast::stmt_to_string(&jsast::function("f", vec![], stmts))
}

#[test]
fn btree_map_clear_elides_map_clear_on_drop_only() {
    let (interns, unit, _, _, mut_map_ref, _) = build_map_fixture(false);
    let sig = Signature {
        arguments: vec![mut_map_ref],
        result: unit,
        abi: AbiSignature::default(),
    };
    for (semantic, expect_clear) in [
        (
            BodySemantic::Standard(StandardOperation::BTreeMapClear),
            true,
        ),
        (
            BodySemantic::Standard(StandardOperation::BTreeMapDrop),
            false,
        ),
        (
            BodySemantic::DropGlue {
                ty: TypeId(4),
                loop_bound: crate::jir::semantic::DropGlueLoop::General,
            },
            false,
        ),
    ] {
        let cx = LowerCx {
            semantic,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: false,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let mut helpers = BTreeSet::new();
        let mut refs = BTreeSet::new();
        let js = render_stmts(
            btree_map_clear(&cx, Some(Carrier::NativeMap), &mut helpers, &mut refs)
                .expect("lower btree_map_clear"),
        );
        assert_eq!(
            js.contains(".clear()"),
            expect_clear,
            "unexpected clear emission for {semantic:?}:\n{js}"
        );
    }
}

#[test]
fn btree_map_insert_and_remove_emit_unused_result_fast_paths() {
    for indirect_val in [false, true] {
        let (interns, _, u32_ty, val_ty, mut_map_ref, opt_val) = build_map_fixture(indirect_val);
        let insert_sig = Signature {
            arguments: vec![mut_map_ref, u32_ty, val_ty],
            result: opt_val,
            abi: AbiSignature::default(),
        };
        let insert_cx = LowerCx {
            semantic: BodySemantic::Standard(StandardOperation::BTreeMapInsert),
            sig: &insert_sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: false,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let mut helpers = BTreeSet::new();
        let mut refs = BTreeSet::new();
        let insert_js = render_stmts(
            btree_map_insert(
                &insert_cx,
                Some(Carrier::NativeMap),
                &mut helpers,
                &mut refs,
            )
            .expect("lower btree_map_insert"),
        );
        assert!(
            insert_js.contains("arguments.length > 3"),
            "expected unused-result insert guard (indirect={indirect_val}):\n{insert_js}"
        );
        let guard_pos = insert_js.find("arguments.length > 3").unwrap();
        let get_pos = insert_js.find(".get($nmk)").unwrap();
        assert!(
            guard_pos < get_pos,
            "unused-result guard must precede map.get($nmk):\n{insert_js}"
        );

        let remove_sig = Signature {
            arguments: vec![mut_map_ref, TypeId(7)],
            result: opt_val,
            abi: AbiSignature::default(),
        };
        let remove_cx = LowerCx {
            semantic: BodySemantic::Standard(StandardOperation::BTreeMapRemove),
            sig: &remove_sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: false,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let remove_js = render_stmts(
            btree_map_remove(
                &remove_cx,
                Some(Carrier::NativeMap),
                &mut helpers,
                &mut refs,
            )
            .expect("lower btree_map_remove"),
        );
        assert!(
            remove_js.contains("arguments.length > 2"),
            "expected unused-result remove guard:\n{remove_js}"
        );
        let del_pos = remove_js
            .find(".delete($nmk)")
            .or_else(|| remove_js.find("[\"delete\"]($nmk)"))
            .unwrap_or_else(|| panic!("expected delete call in:\n{remove_js}"));
        let rget_pos = remove_js
            .find(".get($nmk)")
            .unwrap_or_else(|| panic!("expected get call in:\n{remove_js}"));
        assert!(
            del_pos < rget_pos,
            "unused-result delete fast path must precede map.get($nmk):\n{remove_js}"
        );
    }
}

fn render_rewrite(name: &str, rw: CollectionRewrite) -> String {
    jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node.js test fixture covering unboxed Map, StdHashSet, HostHashMap, and unwind-safe Drop"
)]
fn unboxed_native_map_and_std_hash_set_execute_cleanly_in_node() {
    use test_node::Node;

    let (mut interns, unit, u32_ty, val_ty, mut_map_ref, opt_val) = build_map_fixture(false);
    let bool_ty = TypeId(8);
    interns.types.insert(mk_desc(8, TypeKind::Bool, 1, false));
    let mut imm_map_ref_desc = mk_desc(
        9,
        TypeKind::Reference {
            pointee: TypeId(4),
            mutable: false,
        },
        4,
        false,
    );
    imm_map_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(imm_map_ref_desc);
    let imm_val_ref = TypeId(10);
    let mut imm_val_ref_desc = mk_desc(
        10,
        TypeKind::Reference {
            pointee: val_ty,
            mutable: false,
        },
        4,
        false,
    );
    imm_val_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(imm_val_ref_desc);
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let mut opt_ref_desc = mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 78,
            },
            args: vec![imm_val_ref],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: imm_val_ref,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
        false,
    );
    opt_ref_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    let opt_ref_id = opt_ref_desc.id;
    interns.types.insert(opt_ref_desc);
    interns.types.set_specialized_enum_repr(
        opt_ref_id,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // Also define a StdHashMap<u32, u32, RandomState> (TypeId 20) and StdHashSet<u32, RandomState> (TypeId 22).
    let rs_name = interns.intern_str("RandomState");
    interns.types.insert(mk_desc(
        19,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let mut hm_desc = mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 2,
            },
            args: vec![u32_ty, val_ty, TypeId(19)],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    hm_desc.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::StdHashMap;
    interns.types.insert(hm_desc);
    let hm_mut_ref = TypeId(21);
    let mut hm_mut_ref_desc = mk_desc(
        21,
        TypeKind::Reference {
            pointee: TypeId(20),
            mutable: true,
        },
        4,
        false,
    );
    hm_mut_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(hm_mut_ref_desc);
    let hm_imm_ref = TypeId(26);
    let mut hm_imm_ref_desc = mk_desc(
        26,
        TypeKind::Reference {
            pointee: TypeId(20),
            mutable: false,
        },
        4,
        false,
    );
    hm_imm_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(hm_imm_ref_desc);

    let mut hs_desc = mk_desc(
        22,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 3,
            },
            args: vec![u32_ty, TypeId(19)],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    hs_desc.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::StdHashSet;
    interns.types.insert(hs_desc);
    let hs_mut_ref = TypeId(23);
    let mut hs_mut_ref_desc = mk_desc(
        23,
        TypeKind::Reference {
            pointee: TypeId(22),
            mutable: true,
        },
        4,
        false,
    );
    hs_mut_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(hs_mut_ref_desc);
    let hs_imm_ref = TypeId(27);
    let mut hs_imm_ref_desc = mk_desc(
        27,
        TypeKind::Reference {
            pointee: TypeId(22),
            mutable: false,
        },
        4,
        false,
    );
    hs_imm_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(hs_imm_ref_desc);

    // HostHashMap<u32, u32> (direct transparent handle -> &mut uses PointerForm::Slot).
    let mut host_hm = mk_desc(
        24,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 4,
            },
            args: vec![u32_ty, val_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    host_hm.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::HostHashMap;
    interns.types.insert(host_hm);
    let host_hm_mut_ref = TypeId(25);
    let mut host_hm_mut_ref_desc = mk_desc(
        25,
        TypeKind::Reference {
            pointee: TypeId(24),
            mutable: true,
        },
        4,
        false,
    );
    host_hm_mut_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(host_hm_mut_ref_desc);

    // Emit unboxed StdHashMap ops.
    let unboxed = MapStorage::JsMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };
    let boxed = MapStorage::JsMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    let drop_glue_name = JsName::new("drop_val".to_owned());
    let lower_op = |kind, op, args: Vec<TypeId>, result: TypeId, opts, glue: Option<&JsName>| {
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        };
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: glue,
            native_string_enabled: false,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        rewrite_collection(&cx, kind, op, opts).expect("rewrite_collection")
    };

    let hm_new = lower_op(
        NativeCollectionKind::StdHashMap,
        MapOp::New,
        vec![],
        TypeId(20),
        unboxed,
        None,
    );
    let hm_ins = lower_op(
        NativeCollectionKind::StdHashMap,
        MapOp::Insert,
        vec![hm_mut_ref, u32_ty, val_ty],
        opt_val,
        unboxed,
        None,
    );
    let hm_get = lower_op(
        NativeCollectionKind::StdHashMap,
        MapOp::Get,
        vec![hm_imm_ref, TypeId(7)],
        TypeId(11),
        unboxed,
        None,
    );
    let hm_rem = lower_op(
        NativeCollectionKind::StdHashMap,
        MapOp::Remove,
        vec![hm_mut_ref, TypeId(7)],
        opt_val,
        unboxed,
        None,
    );
    let hm_len = lower_op(
        NativeCollectionKind::StdHashMap,
        MapOp::Len,
        vec![hm_imm_ref],
        u32_ty,
        unboxed,
        None,
    );
    let hm_ins_js = render_rewrite("hm_insert", hm_ins);
    assert!(
        !hm_ins_js.contains("[$native2]"),
        "unboxed map insert must NOT allocate a 1-element box array:\n{hm_ins_js}"
    );

    // Boxed insert DOES allocate a 1-element box array for direct values so get_mut works.
    let boxed_ins_js = render_rewrite(
        "bm_insert",
        lower_op(
            NativeCollectionKind::BTreeMap,
            MapOp::Insert,
            vec![mut_map_ref, u32_ty, val_ty],
            opt_val,
            boxed,
            None,
        ),
    );
    assert!(
        boxed_ins_js.contains("[$native2]"),
        "boxed map insert must store direct values in a 1-element slot array:\n{boxed_ins_js}"
    );

    // StdHashSet ops.
    let hs_new = render_rewrite(
        "hs_new",
        lower_op(
            NativeCollectionKind::StdHashSet,
            MapOp::New,
            vec![],
            TypeId(22),
            unboxed,
            None,
        ),
    );
    let hs_ins = render_rewrite(
        "hs_insert",
        lower_op(
            NativeCollectionKind::StdHashSet,
            MapOp::Insert,
            vec![hs_mut_ref, u32_ty],
            bool_ty,
            unboxed,
            None,
        ),
    );
    let hs_has = render_rewrite(
        "hs_contains",
        lower_op(
            NativeCollectionKind::StdHashSet,
            MapOp::ContainsKey,
            vec![hs_imm_ref, TypeId(7)],
            bool_ty,
            unboxed,
            None,
        ),
    );
    let hs_rem = render_rewrite(
        "hs_remove",
        lower_op(
            NativeCollectionKind::StdHashSet,
            MapOp::Remove,
            vec![hs_mut_ref, TypeId(7)],
            bool_ty,
            unboxed,
            None,
        ),
    );

    // HostHashMap slot-receiver insert & get.
    let host_ins = render_rewrite(
        "host_insert",
        lower_op(
            NativeCollectionKind::HostHashMap,
            MapOp::Insert,
            vec![host_hm_mut_ref, u32_ty, val_ty],
            opt_val,
            unboxed,
            None,
        ),
    );
    assert!(
        host_ins.contains("$native0.$b[$native0.$o]"),
        "HostHashMap slot receiver must dereference slot:\n{host_ins}"
    );

    // StdHashMap with Drop glue: unused-result shortcut must be disabled, and Drop must
    // drain all values with unwind-safe double-panic abort.
    let hm_drop_ins = render_rewrite(
        "hm_drop_insert",
        lower_op(
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            vec![hm_mut_ref, u32_ty, val_ty],
            opt_val,
            unboxed,
            Some(&drop_glue_name),
        ),
    );
    assert!(
        !hm_drop_ins.contains("arguments.length"),
        "map with Drop values must not skip returning old value on insert:\n{hm_drop_ins}"
    );
    let hm_drop = render_rewrite(
        "hm_drop",
        lower_op(
            NativeCollectionKind::StdHashMap,
            MapOp::Drop,
            vec![hm_mut_ref],
            unit,
            unboxed,
            Some(&drop_glue_name),
        ),
    );
    assert!(
        hm_drop.contains("Array.from") && hm_drop.contains("__rt.js_abort"),
        "Drop map must emit unwind-safe value drop loop with double-panic abort:\n{hm_drop}"
    );

    let hm_new_js = render_rewrite("hm_new", hm_new);
    let hm_get_js = render_rewrite("hm_get", hm_get);
    let hm_rem_js = render_rewrite("hm_remove", hm_rem);
    let hm_len_js = render_rewrite("hm_len", hm_len);

    let script = format!(
        r#"'use strict';
const assert = require('node:assert/strict');
let aborted = null;
const __rt = {{
  js_abort(msg) {{ aborted = msg; const e = new Error('ABORT:' + msg); e._abort = true; throw e; }},
  is_abort(e) {{ return Boolean(e && e._abort); }},
}};
let dropped = [];
let panicOn = new Set();
function drop_val(slot) {{
  const v = slot.$b[slot.$o];
  dropped.push(v);
  if (panicOn.has(v)) throw new Error('boom:' + v);
}}
{hm_new_js}
{hm_ins_js}
{hm_get_js}
{hm_rem_js}
{hm_len_js}
{hs_new}
{hs_ins}
{hs_has}
{hs_rem}
{host_ins}
{hm_drop}

// 1. Unboxed StdHashMap lifecycle
const m = hm_new();
assert.deepEqual(hm_insert(m, 10, 100), {{ TAG: "None" }});
assert.equal(m.get(10), 100); // directly stored, unboxed!
assert.deepEqual(hm_insert(m, 10, 200), {{ TAG: "Some", _0: 100 }});
assert.equal(hm_get(m, {{ $b: [10], $o: 0 }}).$b[0], 200);
assert.equal(hm_get(m, {{ $b: [99], $o: 0 }}), null);
assert.equal(hm_len(m), 1);
hm_insert(m, 20, 300, 0); // unused-result fast path
assert.equal(hm_len(m), 2);
assert.deepEqual(hm_remove(m, {{ $b: [10], $o: 0 }}), {{ TAG: "Some", _0: 200 }});
assert.deepEqual(hm_remove(m, {{ $b: [10], $o: 0 }}), {{ TAG: "None" }});

// 2. StdHashSet lifecycle
const s = hs_new();
assert.equal(hs_insert(s, 7), true);
assert.equal(hs_insert(s, 7), false);
assert.equal(hs_contains(s, {{ $b: [7], $o: 0 }}), true);
assert.equal(hs_remove(s, {{ $b: [7], $o: 0 }}), true);
assert.equal(hs_contains(s, {{ $b: [7], $o: 0 }}), false);

// 3. HostHashMap slot receiver
const slot = {{ $b: [new Map()], $o: 0 }};
assert.deepEqual(host_insert(slot, 1, 42), {{ TAG: "None" }});
assert.equal(slot.$b[0].get(1), 42);

// 4. Drop-value unwind semantics: normal, single-panic cleanup, double-panic abort
const d1 = new Map([[1, 10], [2, 20], [3, 30]]);
dropped = []; panicOn = new Set();
hm_drop(d1);
assert.deepEqual(dropped, [10, 20, 30]);

const d2 = new Map([[1, 10], [2, 20], [3, 30]]);
dropped = []; panicOn = new Set([10]);
assert.throws(() => hm_drop(d2), /boom:10/);
assert.deepEqual(dropped, [10, 20, 30]); // remaining elements still dropped!

const d3 = new Map([[1, 10], [2, 20], [3, 30]]);
dropped = []; panicOn = new Set([10, 20]);
aborted = null;
assert.throws(() => hm_drop(d3), /ABORT:/);
assert.ok(aborted !== null);

console.log("NATIVE_MAP_SET_NODE_OK");
"#
    );

    let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
    assert!(
        output.status.success(),
        "node failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "NATIVE_MAP_SET_NODE_OK"
    );
}

struct OrderedFixture {
    interns: Interns,
    unit: TypeId,
    usize_ty: TypeId,
    bool_ty: TypeId,
    key_ty: TypeId,
    lookup_ref: TypeId,
    val_ty: TypeId,
    map_ty: TypeId,
    map_ref: TypeId,
    map_mut_ref: TypeId,
    iter_ty: TypeId,
    iter_ref: TypeId,
    iter_mut_ref: TypeId,
    keys_ty: TypeId,
    keys_mut_ref: TypeId,
    values_ty: TypeId,
    values_mut_ref: TypeId,
    into_iter_ty: TypeId,
    into_iter_ref: TypeId,
    into_iter_mut_ref: TypeId,
    opt_val: TypeId,
    opt_val_ref: TypeId,
    opt_val_mut_ref: TypeId,
    opt_key_ref: TypeId,
    opt_kv_ref: TypeId,
    opt_kv_val: TypeId,
    size_hint_ty: TypeId,
}

fn mk_option(interns: &mut Interns, id: u128, payload: TypeId, repr: EnumRepr) -> TypeId {
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let mut opt = mk_desc(
        id,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: id as u64,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: payload,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
        true,
    );
    let (wire_repr, spec_repr) = match repr {
        EnumRepr::Wire(wire) => (wire, None),
        EnumRepr::Specialized(spec) => {
            let fieldless = matches!(spec, SpecializedEnumRepr::IntTag { fieldless: true });
            (WireEnumRepr::Tag { fieldless }, Some(spec))
        }
    };
    opt.js.shape = JsShape::Enum(wire_repr);
    interns.types.insert(opt);
    if let Some(spec) = spec_repr {
        interns.types.set_specialized_enum_repr(TypeId(id), spec);
    }
    TypeId(id)
}

fn mk_ref_desc(interns: &mut Interns, id: u128, pointee: TypeId, mutable: bool) -> TypeId {
    let mut r = mk_desc(id, TypeKind::Reference { pointee, mutable }, 4, false);
    r.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(r);
    TypeId(id)
}

fn mk_iter_struct(
    interns: &mut Interns,
    id: u128,
    hash: u64,
    k_ty: TypeId,
    v_ty: TypeId,
) -> TypeId {
    let desc = mk_desc(
        id,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: vec![k_ty, v_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    );
    interns.types.insert(desc);
    TypeId(id)
}

fn build_ordered_fixture(key_desc: TypeDescriptor, val_desc: TypeDescriptor) -> OrderedFixture {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let str_ty = TypeId(4);
    let str_ref = TypeId(5);
    let key_ty = key_desc.id;
    let val_ty = val_desc.id;
    let is_string_key = key_desc.candidate() == RepresentationCandidate::String;

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
    let mut str_d = mk_desc(4, TypeKind::Str, 0, false);
    str_d.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(str_d);
    interns.types.insert(mk_desc(
        5,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(key_desc);
    interns.types.insert(val_desc);

    let key_ref = mk_ref_desc(&mut interns, 12, key_ty, false);
    let lookup_ref = if is_string_key { str_ref } else { key_ref };
    let val_ref = mk_ref_desc(&mut interns, 13, val_ty, false);
    let val_mut_ref = mk_ref_desc(&mut interns, 14, val_ty, true);

    let map_ty = TypeId(15);
    let mut map_desc = mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 150,
            },
            args: vec![key_ty, val_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    map_desc.struct_meta_mut().unwrap().candidate =
        StructCandidate::BTreeMap(HeapAllocator::Global);
    interns.types.insert(map_desc);
    let map_ref = mk_ref_desc(&mut interns, 16, map_ty, false);
    let map_mut_ref = mk_ref_desc(&mut interns, 17, map_ty, true);

    let iter_ty = mk_iter_struct(&mut interns, 20, 200, key_ty, val_ty);
    let iter_ref = mk_ref_desc(&mut interns, 21, iter_ty, false);
    let iter_mut_ref = mk_ref_desc(&mut interns, 22, iter_ty, true);

    let keys_ty = mk_iter_struct(&mut interns, 23, 201, key_ty, val_ty);
    let keys_mut_ref = mk_ref_desc(&mut interns, 25, keys_ty, true);

    let values_ty = mk_iter_struct(&mut interns, 26, 202, key_ty, val_ty);
    let values_mut_ref = mk_ref_desc(&mut interns, 28, values_ty, true);

    let into_iter_ty = mk_iter_struct(&mut interns, 29, 203, key_ty, val_ty);
    let into_iter_ref = mk_ref_desc(&mut interns, 30, into_iter_ty, false);
    let into_iter_mut_ref = mk_ref_desc(&mut interns, 31, into_iter_ty, true);

    let kv_ref_tuple = TypeId(32);
    interns.types.insert(mk_desc(
        32,
        TypeKind::Tuple(vec![key_ref, val_ref]),
        8,
        true,
    ));
    let kv_val_tuple = TypeId(33);
    interns
        .types
        .insert(mk_desc(33, TypeKind::Tuple(vec![key_ty, val_ty]), 16, true));

    let null_niche = EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
    });
    let opt_val = mk_option(&mut interns, 40, val_ty, null_niche);
    let opt_val_ref = mk_option(&mut interns, 41, val_ref, null_niche);
    let opt_val_mut_ref = mk_option(&mut interns, 42, val_mut_ref, null_niche);
    let opt_key_ref = mk_option(&mut interns, 43, key_ref, null_niche);
    let opt_kv_ref = mk_option(&mut interns, 44, kv_ref_tuple, null_niche);
    let opt_kv_val = mk_option(&mut interns, 45, kv_val_tuple, null_niche);
    let opt_usize = mk_option(&mut interns, 46, usize_ty, null_niche);
    let size_hint_ty = TypeId(47);
    interns.types.insert(mk_desc(
        47,
        TypeKind::Tuple(vec![usize_ty, opt_usize]),
        8,
        true,
    ));

    OrderedFixture {
        interns,
        unit,
        usize_ty,
        bool_ty,
        key_ty,
        lookup_ref,
        val_ty,
        map_ty,
        map_ref,
        map_mut_ref,
        iter_ty,
        iter_ref,
        iter_mut_ref,
        keys_ty,
        keys_mut_ref,
        values_ty,
        values_mut_ref,
        into_iter_ty,
        into_iter_ref,
        into_iter_mut_ref,
        opt_val,
        opt_val_ref,
        opt_val_mut_ref,
        opt_key_ref,
        opt_kv_ref,
        opt_kv_val,
        size_hint_ty,
    }
}

fn mk_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: u16::try_from(arguments.len()).unwrap(),
            spread: None,
            caller_location: false,
            inline: crate::jir::semantic::InlineHint::None,
        },
        arguments,
        result,
    }
}

fn emit_map_fn(
    name: &str,
    interns: &Interns,
    op: StandardOperation,
    sig: &Signature,
    native_string_enabled: bool,
    cfg: MapLowerConfig,
) -> String {
    let cx = LowerCx {
        semantic: BodySemantic::Standard(op),
        sig,
        table: &interns.types,
        interns,
        element_glue: None,
        native_string_enabled,
        native_vec_enabled: false,
        str_repr: cfg.str_repr,
        utf16_str_enabled: false,
    };
    let rw = crate::lower::semantic_ops::rewrite_map(&cx, cfg)
        .unwrap_or_else(|e| panic!("rewrite_map failed for {name} ({op:?}): {e:?}"));
    jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
}

fn run_js_in_node(fns: &[String], harness: &str) {
    let mut src = String::new();
    for f in fns {
        src.push_str(f);
        src.push('\n');
    }
    src.push_str(harness);
    let out = test_node::run(test_node::Node::StdinCommonJs(&src))
        .expect("node required for BTreeMap native lowering tests");
    assert!(
        out.status.success(),
        "Node test failed:\nstderr: {}\nsource:\n{}",
        String::from_utf8_lossy(&out.stderr),
        src
    );
}

fn emit_string_u64_ops(f: &OrderedFixture, cfg: MapLowerConfig) -> Vec<String> {
    let emit = |name: &str, op: StandardOperation, args: Vec<TypeId>, ret: TypeId| {
        let s = mk_sig(args, ret);
        emit_map_fn(name, &f.interns, op, &s, true, cfg)
    };
    vec![
        emit("m_new", StandardOperation::BTreeMapNew, vec![], f.map_ty),
        emit(
            "m_insert",
            StandardOperation::BTreeMapInsert,
            vec![f.map_mut_ref, f.key_ty, f.val_ty],
            f.opt_val,
        ),
        emit(
            "m_get",
            StandardOperation::BTreeMapGet,
            vec![f.map_ref, f.lookup_ref],
            f.opt_val_ref,
        ),
        emit(
            "m_get_mut",
            StandardOperation::BTreeMapGetMut,
            vec![f.map_mut_ref, f.lookup_ref],
            f.opt_val_mut_ref,
        ),
        emit(
            "m_remove",
            StandardOperation::BTreeMapRemove,
            vec![f.map_mut_ref, f.lookup_ref],
            f.opt_val,
        ),
        emit(
            "m_len",
            StandardOperation::BTreeMapLen,
            vec![f.map_ref],
            f.usize_ty,
        ),
        emit(
            "m_is_empty",
            StandardOperation::BTreeMapIsEmpty,
            vec![f.map_ref],
            f.bool_ty,
        ),
        emit(
            "m_clone",
            StandardOperation::BTreeMapClone,
            vec![f.map_ref],
            f.map_ty,
        ),
        emit(
            "m_iter",
            StandardOperation::BTreeMapIter,
            vec![f.map_ref],
            f.iter_ty,
        ),
        emit(
            "it_next",
            StandardOperation::BTreeMapIterNext,
            vec![f.iter_mut_ref],
            f.opt_kv_ref,
        ),
        emit(
            "it_next_back",
            StandardOperation::BTreeMapIterNextBack,
            vec![f.iter_mut_ref],
            f.opt_kv_ref,
        ),
        emit(
            "it_size_hint",
            StandardOperation::BTreeMapIterSizeHint,
            vec![f.iter_ref],
            f.size_hint_ty,
        ),
        emit(
            "it_len",
            StandardOperation::BTreeMapIterLen,
            vec![f.iter_ref],
            f.usize_ty,
        ),
        emit(
            "it_clone",
            StandardOperation::BTreeMapIterClone,
            vec![f.iter_ref],
            f.iter_ty,
        ),
        emit(
            "it_default",
            StandardOperation::BTreeMapIterDefault,
            vec![],
            f.iter_ty,
        ),
        emit(
            "m_keys",
            StandardOperation::BTreeMapKeys,
            vec![f.map_ref],
            f.keys_ty,
        ),
        emit(
            "k_next",
            StandardOperation::BTreeMapKeysNext,
            vec![f.keys_mut_ref],
            f.opt_key_ref,
        ),
        emit(
            "k_next_back",
            StandardOperation::BTreeMapKeysNextBack,
            vec![f.keys_mut_ref],
            f.opt_key_ref,
        ),
        emit(
            "m_values",
            StandardOperation::BTreeMapValues,
            vec![f.map_ref],
            f.values_ty,
        ),
        emit(
            "v_next",
            StandardOperation::BTreeMapValuesNext,
            vec![f.values_mut_ref],
            f.opt_val_ref,
        ),
        emit(
            "m_into_iter",
            StandardOperation::BTreeMapIntoIter,
            vec![f.map_ty],
            f.into_iter_ty,
        ),
        emit(
            "ii_next",
            StandardOperation::BTreeMapIntoIterNext,
            vec![f.into_iter_mut_ref],
            f.opt_kv_val,
        ),
        emit(
            "ii_next_back",
            StandardOperation::BTreeMapIntoIterNextBack,
            vec![f.into_iter_mut_ref],
            f.opt_kv_val,
        ),
        emit(
            "ii_len",
            StandardOperation::BTreeMapIntoIterLen,
            vec![f.into_iter_ref],
            f.usize_ty,
        ),
        emit(
            "ii_drop",
            StandardOperation::BTreeMapIntoIterDrop,
            vec![f.into_iter_mut_ref],
            f.unit,
        ),
    ]
}

#[test]
fn ordered_btree_map_string_u64_end_to_end_in_node() {
    let mut str_desc = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    str_desc.layout.drop = mires_object::jir::types::DropKind::Structural;

    let u64_desc = mk_desc(
        11,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        false,
    );
    let f = build_ordered_fixture(str_desc, u64_desc);
    let cfg = MapLowerConfig {
        str_repr: crate::lower::StrWireRepr::Bytes,
        preserve_key: true,
    };
    let fns = emit_string_u64_ops(&f, cfg);

    run_js_in_node(
        &fns,
        r#"
const assert = require('assert');
const m = m_new();
assert.strictEqual(m_is_empty(m), true);

// Insert keys out of order, including UTF-8 byte-string encodings of U+E000 (\xEE\x80\x80)
// and U+10000 (\xF0\x90\x80\x80). In UTF-8, U+E000 < U+10000 (0xEE < 0xF0).
const s_cpu = { s: "cpu_m", cap: 64 };
const s_mem = { s: "mem_mb", cap: 32 };
const s_astral = { s: "\xF0\x90\x80\x80", cap: 4 };
const s_e000 = { s: "\xEE\x80\x80", cap: 3 };

assert.strictEqual(m_insert(m, s_astral, 400n), null);
assert.strictEqual(m_insert(m, s_mem, 4096n), null);
assert.strictEqual(m_insert(m, s_cpu, 2000n), null);
assert.strictEqual(m_insert(m, s_e000, 300n), null);
assert.strictEqual(m_len(m), 4);

// Overwrite existing key: Rust BTreeMap::insert MUST keep original key object (cap 64)!
const s_cpu_dup1 = { s: "cpu_m", cap: 5 };
assert.strictEqual(m_insert(m, s_cpu_dup1, 2500n), 2000n);
// Unused-result fast path (4th arg sentinel) MUST ALSO preserve original key!
const s_cpu_dup2 = { s: "cpu_m", cap: 7 };
m_insert(m, s_cpu_dup2, 3000n, 1);

// Mutate via get_mut in place
const slot = m_get_mut(m, "cpu_m");
assert.strictEqual(slot.$b[slot.$o], 3000n);
slot.$b[slot.$o] = 3500n;
assert.strictEqual(m_get(m, "cpu_m").$b[0], 3500n);

// Iterate in exact UTF-8 Ord order: "cpu_m" < "mem_mb" < "\xEE\x80\x80" < "\xF0\x90\x80\x80"
const it = m_iter(m);
assert.deepStrictEqual(it_size_hint(it), [4, 4]);
assert.strictEqual(it_len(it), 4);
const it2 = it_clone(it);

const e0 = it_next(it);
assert.strictEqual(e0[0], s_cpu);
assert.strictEqual(e0[0].cap, 64);
assert.strictEqual(e0[1].$b[e0[1].$o], 3500n);

const e3 = it_next_back(it);
assert.strictEqual(e3[0].s, "\xF0\x90\x80\x80");
assert.strictEqual(e3[1].$b[e3[1].$o], 400n);
assert.strictEqual(it_len(it), 2);
assert.deepStrictEqual(it_size_hint(it), [2, 2]);

const e1 = it_next(it);
assert.strictEqual(e1[0].s, "mem_mb");
assert.strictEqual(e1[1].$b[e1[1].$o], 4096n);

const e2 = it_next(it);
assert.strictEqual(e2[0].s, "\xEE\x80\x80");
assert.strictEqual(e2[1].$b[e2[1].$o], 300n);

assert.strictEqual(it_next(it), null);
assert.strictEqual(it_next_back(it), null);
assert.strictEqual(it_len(it), 0);

// Cloned iterator is independent and still sees all 4 entries!
assert.strictEqual(it_len(it2), 4);
const empty_it = it_default();
assert.strictEqual(it_len(empty_it), 0);
assert.strictEqual(it_next(empty_it), null);

// Keys & Values iterators
const ki = m_keys(m);
assert.strictEqual(k_next(ki), s_cpu);
assert.strictEqual(k_next_back(ki).s, "\xF0\x90\x80\x80");
const vi = m_values(m);
assert.strictEqual(v_next(vi).$b[0], 3500n);

// Clone map: independent entries and normalized String capacity
const cloned = m_clone(m);
const c_slot = m_get_mut(cloned, "cpu_m");
c_slot.$b[c_slot.$o] = 9999n;
assert.strictEqual(m_get(m, "cpu_m").$b[0], 3500n);
assert.strictEqual(m_get(cloned, "cpu_m").$b[0], 9999n);
const ci = m_iter(cloned);
const ce0 = it_next(ci);
assert.strictEqual(ce0[0].s, "cpu_m");
assert.strictEqual(ce0[0].cap, 5); // String::clone resets cap to s.length!

// IntoIter yields owned (String, u64) in exact ascending order
const ii = m_into_iter(cloned);
assert.strictEqual(ii_len(ii), 4);
const p0 = ii_next(ii);
assert.strictEqual(p0[0].s, "cpu_m");
assert.strictEqual(p0[1], 9999n);
const p3 = ii_next_back(ii);
assert.strictEqual(p3[0].s, "\xF0\x90\x80\x80");
assert.strictEqual(p3[1], 400n);
ii_drop(ii);

// Remove preserves value
assert.strictEqual(m_remove(m, "mem_mb"), 4096n);
assert.strictEqual(m_len(m), 3);
"#,
    );
}

#[test]
fn ordered_btree_map_i32_and_i64_end_to_end_in_node() {
    for (width, is_bigint) in [
        (mires_object::jir::types::IntWidth::W32, false),
        (mires_object::jir::types::IntWidth::W64, true),
    ] {
        let k_desc = mk_desc(
            10,
            TypeKind::Integer {
                signed: true,
                width,
            },
            u64::from(width.bytes()),
            false,
        );
        let v_desc = mk_desc(
            11,
            TypeKind::Integer {
                signed: true,
                width,
            },
            u64::from(width.bytes()),
            false,
        );
        let f = build_ordered_fixture(k_desc, v_desc);
        // Primitive keys work even with HostUtf16, preserve_key=false!
        let cfg = MapLowerConfig {
            str_repr: crate::lower::StrWireRepr::HostUtf16,
            preserve_key: false,
        };
        let emit = |name: &str, op: StandardOperation, args: Vec<TypeId>, ret: TypeId| {
            let s = mk_sig(args, ret);
            emit_map_fn(name, &f.interns, op, &s, false, cfg)
        };
        let fns = vec![
            emit("m_new", StandardOperation::BTreeMapNew, vec![], f.map_ty),
            emit(
                "m_insert",
                StandardOperation::BTreeMapInsert,
                vec![f.map_mut_ref, f.key_ty, f.val_ty],
                f.opt_val,
            ),
            emit(
                "m_clone",
                StandardOperation::BTreeMapClone,
                vec![f.map_ref],
                f.map_ty,
            ),
            emit(
                "m_iter",
                StandardOperation::BTreeMapIter,
                vec![f.map_ref],
                f.iter_ty,
            ),
            emit(
                "it_next",
                StandardOperation::BTreeMapIterNext,
                vec![f.iter_mut_ref],
                f.opt_kv_ref,
            ),
            emit(
                "it_next_back",
                StandardOperation::BTreeMapIterNextBack,
                vec![f.iter_mut_ref],
                f.opt_kv_ref,
            ),
            emit(
                "m_keys",
                StandardOperation::BTreeMapKeys,
                vec![f.map_ref],
                f.keys_ty,
            ),
            emit(
                "k_next",
                StandardOperation::BTreeMapKeysNext,
                vec![f.keys_mut_ref],
                f.opt_key_ref,
            ),
            emit(
                "k_next_back",
                StandardOperation::BTreeMapKeysNextBack,
                vec![f.keys_mut_ref],
                f.opt_key_ref,
            ),
            emit(
                "m_values",
                StandardOperation::BTreeMapValues,
                vec![f.map_ref],
                f.values_ty,
            ),
            emit(
                "v_next",
                StandardOperation::BTreeMapValuesNext,
                vec![f.values_mut_ref],
                f.opt_val_ref,
            ),
            emit(
                "m_into_iter",
                StandardOperation::BTreeMapIntoIter,
                vec![f.map_ty],
                f.into_iter_ty,
            ),
            emit(
                "ii_next",
                StandardOperation::BTreeMapIntoIterNext,
                vec![f.into_iter_mut_ref],
                f.opt_kv_val,
            ),
        ];
        let harness = if is_bigint {
            r#"
const assert = require('assert');
const m = m_new();
m_insert(m, 9223372036854775807n, 3n);
m_insert(m, -9223372036854775808n, 1n);
m_insert(m, 0n, 2n);
const it = m_iter(m);
const a = it_next(it); assert.strictEqual(a[0].$b[a[0].$o], -9223372036854775808n); assert.strictEqual(a[1].$b[a[1].$o], 1n);
const c = it_next_back(it); assert.strictEqual(c[0].$b[c[0].$o], 9223372036854775807n); assert.strictEqual(c[1].$b[c[1].$o], 3n);
const b = it_next(it); assert.strictEqual(b[0].$b[b[0].$o], 0n); assert.strictEqual(b[1].$b[b[1].$o], 2n);
assert.strictEqual(it_next(it), null);
const ki = m_keys(m);
const k0 = k_next(ki); assert.strictEqual(k0.$b[k0.$o], -9223372036854775808n);
const k2 = k_next_back(ki); assert.strictEqual(k2.$b[k2.$o], 9223372036854775807n);
const vi = m_values(m);
const v0 = v_next(vi); assert.strictEqual(v0.$b[v0.$o], 1n);
const cloned = m_clone(m);
const ii = m_into_iter(cloned);
assert.deepStrictEqual(ii_next(ii), [-9223372036854775808n, 1n]);
assert.deepStrictEqual(ii_next(ii), [0n, 2n]);
assert.deepStrictEqual(ii_next(ii), [9223372036854775807n, 3n]);
assert.strictEqual(ii_next(ii), null);
"#
        } else {
            r#"
const assert = require('assert');
const m = m_new();
m_insert(m, 100, 30);
m_insert(m, -50, 10);
m_insert(m, 0, 20);
const it = m_iter(m);
const a = it_next(it); assert.strictEqual(a[0].$b[a[0].$o], -50); assert.strictEqual(a[1].$b[a[1].$o], 10);
const b = it_next(it); assert.strictEqual(b[0].$b[b[0].$o], 0); assert.strictEqual(b[1].$b[b[1].$o], 20);
const c = it_next(it); assert.strictEqual(c[0].$b[c[0].$o], 100); assert.strictEqual(c[1].$b[c[1].$o], 30);
assert.strictEqual(it_next(it), null);
const ki = m_keys(m);
const k0 = k_next(ki); assert.strictEqual(k0.$b[k0.$o], -50);
const k2 = k_next_back(ki); assert.strictEqual(k2.$b[k2.$o], 100);
"#
        };
        run_js_in_node(&fns, harness);
    }
}

#[test]
fn ordered_string_btree_map_declines_without_bstr_or_with_fat_str() {
    let mut str_desc = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    let u64_desc = mk_desc(
        11,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        false,
    );
    let f = build_ordered_fixture(str_desc, u64_desc);
    let iter_sig = mk_sig(vec![f.map_ref], f.iter_ty);

    // UTF-16 mode (HostUtf16): MUST decline ordered String BTreeMap!
    let cx_utf16 = LowerCx {
        semantic: BodySemantic::Standard(StandardOperation::BTreeMapIter),
        sig: &iter_sig,
        table: &f.interns.types,
        interns: &f.interns,
        element_glue: None,
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::HostUtf16,
        utf16_str_enabled: false,
    };
    assert!(
        crate::lower::semantic_ops::rewrite_map(
            &cx_utf16,
            MapLowerConfig {
                str_repr: crate::lower::StrWireRepr::HostUtf16,
                preserve_key: true,
            },
        )
        .is_err(),
        "UTF-16 mode must decline ordered String BTreeMap"
    );

    // FatSlice mode: MUST decline ordered String BTreeMap even when cfg requests Bytes!
    let cx_fat = LowerCx {
        semantic: BodySemantic::Standard(StandardOperation::BTreeMapIter),
        sig: &iter_sig,
        table: &f.interns.types,
        interns: &f.interns,
        element_glue: None,
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::FatSlice,
        utf16_str_enabled: false,
    };
    assert!(
        crate::lower::semantic_ops::rewrite_map(
            &cx_fat,
            MapLowerConfig {
                str_repr: crate::lower::StrWireRepr::Bytes,
                preserve_key: true,
            },
        )
        .is_err(),
        "fat_str mode must decline ordered String BTreeMap"
    );

    // Bytes mode: ADMITTED!
    let cx_ok = LowerCx {
        semantic: BodySemantic::Standard(StandardOperation::BTreeMapIter),
        sig: &iter_sig,
        table: &f.interns.types,
        interns: &f.interns,
        element_glue: None,
        native_string_enabled: true,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    assert!(
        crate::lower::semantic_ops::rewrite_map(
            &cx_ok,
            MapLowerConfig {
                str_repr: crate::lower::StrWireRepr::Bytes,
                preserve_key: true,
            },
        )
        .is_ok(),
        "byte strings without fat_str must admit ordered String BTreeMap"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Tier-1 packed-tuple entry and transparent HostHashMap lowering regression test"
)]
fn tier1_packed_tuple_entry_and_transparent_host_map_lower_cleanly() {
    use crate::jir::types::{
        AdtKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, VariantDescriptor,
        WireEnumRepr,
    };
    let mut interns = Interns::new();
    let rs_name = interns.intern_str("RandomState");
    let occ_name = interns.intern_str("Occupied");
    let vac_name = interns.intern_str("Vacant");
    let f0_name = interns.intern_str("_0");
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");

    let u32_ty = TypeId(1);
    let u16_ty = TypeId(2);
    let pair_ty = TypeId(3);
    let rs_ty = TypeId(4);
    let map_ty = TypeId(5);
    let map_mut_ref = TypeId(6);
    let val_mut_ref = TypeId(7);
    let opt_val = TypeId(8);
    let occ_ty = TypeId(9);
    let vac_ty = TypeId(10);
    let entry_ty = TypeId(11);
    let host_map_ty = TypeId(12);
    let host_map_ref = TypeId(13);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        false,
    ));
    interns
        .types
        .insert(mk_desc(3, TypeKind::Tuple(vec![u32_ty, u16_ty]), 8, true));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let mut hm = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: vec![pair_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    hm.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::StdHashMap;
    interns.types.insert(hm);

    let mut hm_mut = mk_desc(
        6,
        TypeKind::Reference {
            pointee: map_ty,
            mutable: true,
        },
        4,
        false,
    );
    hm_mut.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(hm_mut);

    let mut v_mut = mk_desc(
        7,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: true,
        },
        4,
        false,
    );
    v_mut.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(v_mut);

    let mut opt = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 8,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
        true,
    );
    opt.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt);

    interns.types.insert(mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 9,
            },
            args: vec![pair_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: occ_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            args: vec![pair_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vac_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    let mut entry = mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            args: vec![pair_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: occ_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: occ_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: vac_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: vac_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    entry.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(entry);

    // `HostHashMap<u32, u32>` with `NominalAbi::Transparent` (must NOT be rejected).
    let mut host_hm = mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 12,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    host_hm.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::HostHashMap;
    interns.types.insert(host_hm);
    let mut host_hm_ref_desc = mk_desc(
        13,
        TypeKind::Reference {
            pointee: host_map_ty,
            mutable: false,
        },
        4,
        false,
    );
    host_hm_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(host_hm_ref_desc);

    let layout = classify_tier1_layout(
        &interns.types,
        &interns,
        NativeCollectionKind::StdHashMap,
        map_ty,
        false,
    )
    .expect("(u32, u16) -> u32 StdHashMap must qualify for Tier-1");
    assert_eq!(layout.key, Tier1KeyKind::F64);
    assert_eq!(layout.val, Tier1ValKind::Typed(TypedArrayKind::U32));

    let storage = MapStorage::Tier1(layout);
    let ins_sig = Signature {
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
        arguments: vec![map_mut_ref, pair_ty, u32_ty],
        result: opt_val,
    };
    let ins_cx = LowerCx {
        semantic: BodySemantic::Ordinary,
        sig: &ins_sig,
        table: &interns.types,
        interns: &interns,
        element_glue: None,
        native_string_enabled: true,
        native_vec_enabled: true,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    let ins_js = render_rewrite(
        "t1_ins",
        rewrite_collection_with_config(
            &ins_cx,
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            storage,
            MapLowerConfig::default(),
        )
        .expect("Tier-1 insert"),
    );
    assert!(
        ins_js.contains("t1_put_f64"),
        "expected t1_put_f64:\n{ins_js}"
    );
    assert!(
        ins_js.contains("65536"),
        "expected 48-bit tuple packing:\n{ins_js}"
    );

    let entry_sig = Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![map_mut_ref, pair_ty],
        result: entry_ty,
    };
    let entry_cx = LowerCx {
        sig: &entry_sig,
        ..ins_cx
    };
    let entry_js = render_rewrite(
        "t1_entry",
        rewrite_collection_with_config(
            &entry_cx,
            NativeCollectionKind::StdHashMap,
            MapOp::Entry,
            storage,
            MapLowerConfig::default(),
        )
        .expect("Tier-1 entry"),
    );
    assert!(
        entry_js.contains("t1_find_f64"),
        "expected t1_find_f64:\n{entry_js}"
    );
    assert!(
        classify_entry_meta(
            &entry_cx,
            NativeCollectionKind::StdHashMap,
            map_ty,
            storage,
            MapLowerConfig::default(),
        )
        .is_some(),
        "Tier-1 packed tuple entry must qualify for Phase C scalarization"
    );

    let vac_sig = Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![vac_ty, u32_ty],
        result: val_mut_ref,
    };
    let vac_cx = LowerCx {
        sig: &vac_sig,
        ..ins_cx
    };
    let vac_js = render_rewrite(
        "t1_vac_ins",
        rewrite_hash_aux(
            &vac_cx,
            NativeCollectionKind::StdHashMap,
            map_ty,
            HashAuxOp::VacantInsert,
            storage,
            MapLowerConfig::default(),
        )
        .expect("Tier-1 VacantInsert"),
    );
    assert!(
        vac_js.contains("t1_put_f64"),
        "expected t1_put_f64:\n{vac_js}"
    );
    assert!(
        vac_js.contains("$b: $nm.v"),
        "expected direct TypedArray slot ref:\n{vac_js}"
    );

    let host_len_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![host_map_ref],
        result: u32_ty,
    };
    let host_len_cx = LowerCx {
        sig: &host_len_sig,
        ..ins_cx
    };
    assert!(
        rewrite_collection_with_config(
            &host_len_cx,
            NativeCollectionKind::HostHashMap,
            MapOp::Len,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .is_ok(),
        "NominalAbi::Transparent HostHashMap must be admitted"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds synthetic Droppable and &str HashMap type tables to verify key-peeling decline and &&str slot boxing"
)]
fn newtype_drop_key_is_declined_and_str_ref_entry_keys_return_slots() {
    use crate::jir::types::{AdtKind, DropKind, EnumTagLayout, IntWidth, WireEnumRepr};

    let mut interns = Interns::new();
    let rs_name = interns.intern_str("RandomState");
    let drop_name = interns.intern_str("Droppable");
    let k_field = interns.intern_str("k");
    let occ_name = interns.intern_str("Occupied");
    let vac_name = interns.intern_str("Vacant");
    let f0_name = interns.intern_str("_0");

    let u32_ty = TypeId(1);
    let droppable_ty = TypeId(2);
    let rs_ty = TypeId(3);
    let drop_map_ty = TypeId(4);
    let drop_map_ref = TypeId(5);
    let str_ty = TypeId(6);
    let str_ref_ty = TypeId(7);
    let str_ref_ref_ty = TypeId(8);
    let str_map_ty = TypeId(9);
    let str_map_mut_ref = TypeId(10);
    let occ_ty = TypeId(11);
    let vac_ty = TypeId(12);
    let entry_ty = TypeId(13);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    // Single-field newtype `struct Droppable { k: u32 }` with `impl Drop`:
    // `js.peeled` points to `u32_ty`, mirroring real backend output.
    let mut droppable = mk_desc(
        2,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: drop_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(k_field),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    droppable.layout = droppable.layout.with_drop(DropKind::Own);
    droppable.js.peeled = u32_ty;
    interns.types.insert(droppable);

    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    let mut drop_hm = mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 4,
            },
            args: vec![droppable_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    drop_hm.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::StdHashMap;
    interns.types.insert(drop_hm);

    let mut drop_hm_ref = mk_desc(
        5,
        TypeKind::Reference {
            pointee: drop_map_ty,
            mutable: false,
        },
        4,
        false,
    );
    drop_hm_ref.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(drop_hm_ref);

    let drop_len_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![drop_map_ref],
        result: u32_ty,
    };
    let drop_len_cx = LowerCx {
        semantic: BodySemantic::Ordinary,
        sig: &drop_len_sig,
        table: &interns.types,
        interns: &interns,
        element_glue: None,
        native_string_enabled: true,
        native_vec_enabled: true,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    assert!(
        rewrite_collection_with_config(
            &drop_len_cx,
            NativeCollectionKind::StdHashMap,
            MapOp::Len,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .is_err(),
        "HashMap<Droppable, u32> must decline native map promotion instead of peeling Droppable to u32"
    );
    assert!(
        classify_tier1_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            drop_map_ty,
            false,
        )
        .is_none(),
        "Tier-1 must also decline newtype keys without peeling"
    );

    // `HashMap<&str, u32>` under `!fat_str`: `&str` is direct (`!is_indirect`), so `&&str`
    // returned by `OccupiedEntry::key` / `VacantEntry::key` must be a boxed slot `{$b:[k],$o:0}`.
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(str_ty),
    });
    let mut str_ref = mk_desc(
        7,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    str_ref.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(str_ref);

    let mut str_ref_ref = mk_desc(
        8,
        TypeKind::Reference {
            pointee: str_ref_ty,
            mutable: false,
        },
        4,
        false,
    );
    str_ref_ref.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(str_ref_ref);

    let mut str_hm = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 9,
            },
            args: vec![str_ref_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    str_hm.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::StdHashMap;
    interns.types.insert(str_hm);

    let mut str_hm_mut = mk_desc(
        10,
        TypeKind::Reference {
            pointee: str_map_ty,
            mutable: true,
        },
        4,
        false,
    );
    str_hm_mut.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Thin);
    interns.types.insert(str_hm_mut);

    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            args: vec![str_ref_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: occ_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 12,
            },
            args: vec![str_ref_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vac_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let mut entry = mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 13,
            },
            args: vec![str_ref_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: occ_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: occ_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: vac_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: vac_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    entry.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(entry);

    let entry_sig = Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![str_map_mut_ref, str_ref_ty],
        result: entry_ty,
    };
    let entry_cx = LowerCx {
        semantic: BodySemantic::Ordinary,
        sig: &entry_sig,
        table: &interns.types,
        interns: &interns,
        element_glue: None,
        native_string_enabled: true,
        native_vec_enabled: true,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    let meta = classify_entry_meta(
        &entry_cx,
        NativeCollectionKind::StdHashMap,
        str_map_ty,
        MapStorage::default(),
        MapLowerConfig::default(),
    )
    .expect("HashMap<&str, u32> entry should qualify for scalarization");
    assert!(
        !meta.key_is_indirect,
        "&str is direct under !fat_str so &&str must be boxed as a slot"
    );

    let occ_key_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![occ_ty],
        result: str_ref_ref_ty,
    };
    let occ_key_cx = LowerCx {
        sig: &occ_key_sig,
        ..entry_cx
    };
    let occ_key_js = render_rewrite(
        "occ_key_str",
        rewrite_hash_aux(
            &occ_key_cx,
            NativeCollectionKind::StdHashMap,
            str_map_ty,
            HashAuxOp::OccupiedKey,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("OccupiedKey for &str"),
    );
    assert!(
        occ_key_js.contains("$b:"),
        "OccupiedEntry::key for &str under !fat_str must return a slot:\n{occ_key_js}"
    );

    let vac_key_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![vac_ty],
        result: str_ref_ref_ty,
    };
    let vac_key_cx = LowerCx {
        sig: &vac_key_sig,
        ..entry_cx
    };
    let vac_key_js = render_rewrite(
        "vac_key_str",
        rewrite_hash_aux(
            &vac_key_cx,
            NativeCollectionKind::StdHashMap,
            str_map_ty,
            HashAuxOp::VacantKey,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("VacantKey for &str"),
    );
    assert!(
        vac_key_js.contains("$b:"),
        "VacantEntry::key for &str under !fat_str must return a slot:\n{vac_key_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds HostHashMap String and u32 fixtures and verifies emitted JS and node execution"
)]
fn host_hashmap_keys_values_iter_mut_unboxed_next_and_preserve_key_soundness() {
    use crate::jir::types::{
        AdtKind, DropKind, EnumTagLayout, IntWidth, PointerForm, WireEnumRepr,
    };

    let mut interns = Interns::new();
    let s_host_map = interns.intern_str("HostHashMap");
    let s_string = interns.intern_str("String");
    let s_val = interns.intern_str("Val");
    let s_keys = interns.intern_str("Keys");
    let s_iter = interns.intern_str("Iter");
    let s_iter_mut = interns.intern_str("IterMut");
    let s_values = interns.intern_str("Values");
    let s_values_mut = interns.intern_str("ValuesMut");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let u32_ty = TypeId(1);
    let str_owned_ty = TypeId(2);
    let val_indirect_ty = TypeId(3);
    let host_str_map_ty = TypeId(4);
    let ref_host_str_map = TypeId(5);
    let mut_host_str_map = TypeId(6);
    let host_u32_map_ty = TypeId(7);
    let ref_host_u32_map = TypeId(8);
    let _mut_host_u32_map = TypeId(9);
    let ref_str_owned = TypeId(10);
    let ref_u32 = TypeId(11);
    let ref_val = TypeId(12);
    let mut_ref_val = TypeId(13);
    let pair_str_val = TypeId(14);
    let pair_str_mut_val = TypeId(15);
    let pair_u32_val = TypeId(16);
    let keys_str_iter = TypeId(17);
    let mut_keys_str_iter = TypeId(18);
    let keys_u32_iter = TypeId(19);
    let mut_keys_u32_iter = TypeId(20);
    let host_str_iter = TypeId(21);
    let mut_host_str_iter = TypeId(22);
    let host_str_iter_mut = TypeId(23);
    let mut_host_str_iter_mut = TypeId(24);
    let host_u32_iter = TypeId(25);
    let mut_host_u32_iter = TypeId(26);
    let values_iter = TypeId(27);
    let values_mut_iter = TypeId(28);
    let opt_ref_str = TypeId(29);
    let opt_ref_u32 = TypeId(30);
    let opt_pair_str_val = TypeId(31);
    let opt_pair_str_mut_val = TypeId(32);
    let opt_pair_u32_val = TypeId(33);
    let opt_val_drop = TypeId(34);
    let drop_val_ty = TypeId(35);
    let host_drop_map_ty = TypeId(36);
    let mut_host_drop_map = TypeId(37);
    let str_prim_ty = TypeId(38);
    let rs_ty = TypeId(39);

    let mk_opt = |id: u128, inner: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![inner],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: inner,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            8,
            true,
        );
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        d
    };
    let mk_ref = |id: u128, pointee: TypeId, mutable: bool| {
        let mut d = mk_desc(id, TypeKind::Reference { pointee, mutable }, 4, false);
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        d
    };

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut str_desc = mk_desc(
        2,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    );
    str_desc.layout = str_desc.layout.with_drop(DropKind::Structural);
    interns.types.insert(str_desc);
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_val,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let mk_host_map = |id: u128, k: TypeId, v: TypeId| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 4,
                },
                args: vec![k, v],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_host_map,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        )
    };
    interns
        .types
        .insert(mk_host_map(4, str_owned_ty, val_indirect_ty));
    interns.types.insert(mk_ref(5, host_str_map_ty, false));
    interns.types.insert(mk_ref(6, host_str_map_ty, true));
    interns.types.insert(mk_host_map(7, u32_ty, u32_ty));
    interns.types.insert(mk_ref(8, host_u32_map_ty, false));
    interns.types.insert(mk_ref(9, host_u32_map_ty, true));
    interns.types.insert(mk_desc(38, TypeKind::Str, 0, false));
    interns.types.insert(mk_ref(10, str_prim_ty, false));
    interns.types.insert(mk_ref(11, u32_ty, false));
    interns.types.insert(mk_ref(12, val_indirect_ty, false));
    interns.types.insert(mk_ref(13, val_indirect_ty, true));
    interns.types.insert(mk_desc(
        14,
        TypeKind::Tuple(vec![ref_str_owned, ref_val]),
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Tuple(vec![ref_str_owned, mut_ref_val]),
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Tuple(vec![ref_u32, ref_u32]),
        8,
        true,
    ));

    let mk_iter_ty = |id: u128, name: mires_object::jir::StrId, args: Vec<TypeId>| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: id as u64,
                },
                args,
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        )
    };
    interns
        .types
        .insert(mk_iter_ty(17, s_keys, vec![str_owned_ty, val_indirect_ty]));
    interns.types.insert(mk_ref(18, keys_str_iter, true));
    interns
        .types
        .insert(mk_iter_ty(19, s_keys, vec![u32_ty, u32_ty]));
    interns.types.insert(mk_ref(20, keys_u32_iter, true));
    interns
        .types
        .insert(mk_iter_ty(21, s_iter, vec![str_owned_ty, val_indirect_ty]));
    interns.types.insert(mk_ref(22, host_str_iter, true));
    interns.types.insert(mk_iter_ty(
        23,
        s_iter_mut,
        vec![str_owned_ty, val_indirect_ty],
    ));
    interns.types.insert(mk_ref(24, host_str_iter_mut, true));
    interns
        .types
        .insert(mk_iter_ty(25, s_iter, vec![u32_ty, u32_ty]));
    interns.types.insert(mk_ref(26, host_u32_iter, true));
    interns.types.insert(mk_iter_ty(
        27,
        s_values,
        vec![str_owned_ty, val_indirect_ty],
    ));
    interns.types.insert(mk_iter_ty(
        28,
        s_values_mut,
        vec![str_owned_ty, val_indirect_ty],
    ));
    interns.types.insert(mk_opt(29, ref_str_owned));
    interns.types.insert(mk_opt(30, ref_u32));
    interns.types.insert(mk_opt(31, pair_str_val));
    interns.types.insert(mk_opt(32, pair_str_mut_val));
    interns.types.insert(mk_opt(33, pair_u32_val));

    let mut drop_val = mk_desc(
        35,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 35,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_val,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    drop_val.layout = drop_val.layout.with_drop(DropKind::Own);
    interns.types.insert(drop_val);
    interns.types.insert(mk_opt(34, drop_val_ty));
    let s_rs = interns.intern_str("RandomState");
    interns.types.insert(mk_desc(
        39,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 39,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));
    let mut std_drop_map = mk_desc(
        36,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 36,
            },
            args: vec![str_owned_ty, drop_val_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_host_map,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    std_drop_map.js.is_indirect = true;
    interns.types.insert(std_drop_map);
    interns.types.insert(mk_ref(37, host_drop_map_ty, true));

    fn mk_cx<'a>(interns: &'a Interns, sig: &'a Signature) -> LowerCx<'a> {
        LowerCx {
            semantic: BodySemantic::Ordinary,
            sig,
            table: &interns.types,
            interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        }
    }

    // 1. HostHashMap<String, Val>::keys() + HostKeys::next() -> direct `map.keys()` with ZERO
    //    slot or entry-tuple allocation per key.
    let keys_ctor_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_host_str_map],
        result: keys_str_iter,
    };
    let keys_ctor_js = render_rewrite(
        "host_keys_str",
        rewrite_collection_with_config(
            &mk_cx(&interns, &keys_ctor_sig),
            NativeCollectionKind::HostHashMap,
            MapOp::Keys,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("HostHashMap::keys must lower"),
    );
    assert!(
        keys_ctor_js.contains(".keys()"),
        "HostHashMap::keys must construct native map.keys() iterator:\n{keys_ctor_js}"
    );
    let keys_next_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_keys_str_iter],
        result: opt_ref_str,
    };
    let keys_next_js = render_rewrite(
        "host_keys_str_next",
        rewrite_hash_aux(
            &mk_cx(&interns, &keys_next_sig),
            NativeCollectionKind::HostHashMap,
            host_str_map_ty,
            HashAuxOp::IterNext(HashIterFamily::HostKeys),
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("HostKeys::next must lower"),
    );
    assert!(
        !keys_next_js.contains("$b:") && !keys_next_js.contains("[0]"),
        "HostKeys::next for String key under !fat_str must return key directly without boxing:\n{keys_next_js}"
    );

    // 2. HostHashMap<String, Val>::iter().next() without snapshot returns `$ne` directly (0 extra
    //    allocations!), whereas WITH `iter_snapshot: true` it MUST allocate a fresh pair.
    let iter_next_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_host_str_iter],
        result: opt_pair_str_val,
    };
    let iter_next_live_js = render_rewrite(
        "host_iter_str_next",
        rewrite_hash_aux(
            &mk_cx(&interns, &iter_next_sig),
            NativeCollectionKind::HostHashMap,
            host_str_map_ty,
            HashAuxOp::IterNext(HashIterFamily::HostIter),
            MapStorage::JsMap {
                values: JsMapValueMode::BoxedSlot,
                iter: JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
        )
        .expect("HostIter::next live must lower"),
    );
    assert!(
        !iter_next_live_js.contains("$b:") && !iter_next_live_js.contains("[$ne[0]"),
        "HostIter::next for String+IndirectV without snapshot must return $ne directly:\n{iter_next_live_js}"
    );
    let iter_next_snap_js = render_rewrite(
        "host_iter_str_next_snap",
        rewrite_hash_aux(
            &mk_cx(&interns, &iter_next_sig),
            NativeCollectionKind::HostHashMap,
            host_str_map_ty,
            HashAuxOp::IterNext(HashIterFamily::HostIter),
            MapStorage::JsMap {
                values: JsMapValueMode::BoxedSlot,
                iter: JsMapIterMode::Snapshot,
            },
            MapLowerConfig::default(),
        )
        .expect("HostIter::next snapshot must lower"),
    );
    assert!(
        iter_next_snap_js.contains("[$ne[0], $ne[1]]"),
        "HostIter::next with iter_snapshot MUST allocate a fresh pair rather than exposing shared snapshot array:\n{iter_next_snap_js}"
    );

    // 3. HostHashMap<u32, u32>::iter().next() reuses `$ne` as `{ $b: $ne, $o: 0 }` instead of
    //    allocating `[$ne[0]]`.
    let iter_u32_next_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_host_u32_iter],
        result: opt_pair_u32_val,
    };
    let iter_u32_next_js = render_rewrite(
        "host_iter_u32_next",
        rewrite_hash_aux(
            &mk_cx(&interns, &iter_u32_next_sig),
            NativeCollectionKind::HostHashMap,
            host_u32_map_ty,
            HashAuxOp::IterNext(HashIterFamily::HostIter),
            MapStorage::JsMap {
                values: JsMapValueMode::UnboxedDirect,
                iter: JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
        )
        .expect("HostIter<u32, u32>::next must lower"),
    );
    assert!(
        iter_u32_next_js.contains("$b: $ne") && !iter_u32_next_js.contains("[$ne[0]]"),
        "HostIter<u32, u32>::next must reuse $ne as slot buffer instead of allocating [$ne[0]]:\n{iter_u32_next_js}"
    );

    // 4. HostHashMap::values(), values_mut(), and iter_mut() (+ HostIterMut::next) lower cleanly.
    let values_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_host_str_map],
        result: values_iter,
    };
    let values_js = render_rewrite(
        "host_values",
        rewrite_collection_with_config(
            &mk_cx(&interns, &values_sig),
            NativeCollectionKind::HostHashMap,
            MapOp::Values,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("HostHashMap::values must lower"),
    );
    assert!(values_js.contains(".values()"), "{values_js}");

    let values_mut_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_host_str_map],
        result: values_mut_iter,
    };
    let values_mut_js = render_rewrite(
        "host_values_mut",
        rewrite_collection_with_config(
            &mk_cx(&interns, &values_mut_sig),
            NativeCollectionKind::HostHashMap,
            MapOp::ValuesMut,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("HostHashMap::values_mut must lower"),
    );
    assert!(values_mut_js.contains(".values()"), "{values_mut_js}");

    let iter_mut_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_host_str_map],
        result: host_str_iter_mut,
    };
    let iter_mut_js = render_rewrite(
        "host_iter_mut",
        rewrite_collection_with_config(
            &mk_cx(&interns, &iter_mut_sig),
            NativeCollectionKind::HostHashMap,
            MapOp::IterMut,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("HostHashMap::iter_mut must lower"),
    );
    assert!(iter_mut_js.contains(".entries()"), "{iter_mut_js}");

    let iter_mut_next_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_host_str_iter_mut],
        result: opt_pair_str_mut_val,
    };
    let iter_mut_next_js = render_rewrite(
        "host_iter_mut_next",
        rewrite_hash_aux(
            &mk_cx(&interns, &iter_mut_next_sig),
            NativeCollectionKind::HostHashMap,
            host_str_map_ty,
            HashAuxOp::IterNext(HashIterFamily::HostIterMut),
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("HostIterMut::next must lower"),
    );
    assert!(
        !iter_mut_next_js.contains("$b:"),
        "HostIterMut::next for String+IndirectV should avoid boxing key:\n{iter_mut_next_js}"
    );

    // 5. Soundness: `preserve_key` Insert with non-trivial Drop MUST NOT emit `arguments.length`
    //    unused-result shortcut (which would skip returning/dropping the overwritten value).
    let drop_ins_sig = Signature {
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
        arguments: vec![mut_host_drop_map, str_owned_ty, drop_val_ty],
        result: opt_val_drop,
    };
    let drop_ins_js = render_rewrite(
        "drop_ins_preserve_key",
        rewrite_collection_with_config(
            &mk_cx(&interns, &drop_ins_sig),
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            MapStorage::default(),
            MapLowerConfig {
                str_repr: crate::lower::StrWireRepr::Bytes,
                preserve_key: true,
            },
        )
        .expect("preserve_key Insert with Drop val must lower"),
    );
    assert!(
        !drop_ins_js.contains("arguments.length"),
        "preserve_key Insert on Drop value MUST fail closed and NOT emit unused-result shortcut:\n{drop_ins_js}"
    );

    // 6. Execute emitted HostHashMap::keys + HostHashMap::iter in Node and verify exact order.
    let iter_ctor_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_host_str_map],
        result: host_str_iter,
    };
    let iter_ctor_js = render_rewrite(
        "host_iter_str",
        rewrite_collection_with_config(
            &mk_cx(&interns, &iter_ctor_sig),
            NativeCollectionKind::HostHashMap,
            MapOp::Iter,
            MapStorage::default(),
            MapLowerConfig::default(),
        )
        .expect("HostHashMap::iter must lower"),
    );
    let keys_u32_ctor_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_host_u32_map],
        result: keys_u32_iter,
    };
    let keys_u32_ctor_js = render_rewrite(
        "host_keys_u32",
        rewrite_collection_with_config(
            &mk_cx(&interns, &keys_u32_ctor_sig),
            NativeCollectionKind::HostHashMap,
            MapOp::Keys,
            MapStorage::JsMap {
                values: JsMapValueMode::BoxedSlot,
                iter: JsMapIterMode::Snapshot,
            },
            MapLowerConfig::default(),
        )
        .expect("HostHashMap<u32, u32>::keys must lower"),
    );
    let keys_u32_next_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_keys_u32_iter],
        result: opt_ref_u32,
    };
    let keys_u32_next_js = render_rewrite(
        "host_keys_u32_next",
        rewrite_hash_aux(
            &mk_cx(&interns, &keys_u32_next_sig),
            NativeCollectionKind::HostHashMap,
            host_u32_map_ty,
            HashAuxOp::IterNext(HashIterFamily::HostKeys),
            MapStorage::JsMap {
                values: JsMapValueMode::BoxedSlot,
                iter: JsMapIterMode::Snapshot,
            },
            MapLowerConfig::default(),
        )
        .expect("HostKeys<u32>::next snapshot must lower"),
    );
    let program = format!(
        "{keys_ctor_js}\n{keys_next_js}\n{iter_ctor_js}\n{iter_next_live_js}\n\
         {keys_u32_ctor_js}\n{keys_u32_next_js}\n\
         const m = new Map([['alpha', {{ _0: 1 }}], ['beta', {{ _0: 2 }}]]);\n\
         const ki = host_keys_str(m);\n\
         const gotK = [];\n\
         for (;;) {{ const x = host_keys_str_next(ki); if (x.TAG === 'None') break; gotK.push(x._0); }}\n\
         if (gotK.join(',') !== 'alpha,beta') throw new Error('bad keys: ' + gotK);\n\
         const ii = host_iter_str(m);\n\
         const gotI = [];\n\
         for (;;) {{ const x = host_iter_str_next(ii); if (x.TAG === 'None') break; gotI.push(x._0[0] + '=' + x._0[1]._0); }}\n\
         if (gotI.join(',') !== 'alpha=1,beta=2') throw new Error('bad iter: ' + gotI);\n\
         const mu = new Map([[10, 100], [20, 200]]);\n\
         const ku = host_keys_u32(mu);\n\
         const gotU = [];\n\
         for (;;) {{ const x = host_keys_u32_next(ku); if (x.TAG === 'None') break; gotU.push(x._0.$b[x._0.$o]); }}\n\
         if (gotU.join(',') !== '10,20') throw new Error('bad u32 keys: ' + gotU);\n\
         console.log('HOST_MAP_ITER_OK');\n"
    );
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("run node");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("HOST_MAP_ITER_OK"),
        "node execution failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        program
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node.js test exercising Tier1I64 u64/i64 maps, sets, entries, and iterators"
)]
fn tier1_split_u32x2_u64_and_i64_execute_in_node() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let u64_ty = TypeId(5);
    let i64_ty = TypeId(6);
    let std_crate = 1u64;
    let rs_name = interns.intern_str("RandomState");
    let hm_name = interns.intern_str("HashMap");
    let hs_name = interns.intern_str("HashSet");
    let vac_name = interns.intern_str("VacantEntry");
    let occ_name = interns.intern_str("OccupiedEntry");
    let v_occ = interns.intern_str("Occupied");
    let v_vac = interns.intern_str("Vacant");
    let iter_name = interns.intern_str("Iter");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        false,
    ));

    let rs_ty = TypeId(10);
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    let mk_std_map = |interns: &mut Interns, id: u128, k: TypeId, v: TypeId| -> TypeId {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: id as u64,
                },
                args: vec![k, v, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: hm_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        );
        d.js.needs_clone = true;
        interns.types.insert(d);
        TypeId(id)
    };

    let map_u64 = mk_std_map(&mut interns, 20, u64_ty, u32_ty);
    let map_u64_ref = mk_ref_desc(&mut interns, 21, map_u64, false);
    let map_u64_mut = mk_ref_desc(&mut interns, 22, map_u64, true);
    let u64_ref = mk_ref_desc(&mut interns, 23, u64_ty, false);
    let u32_ref = mk_ref_desc(&mut interns, 24, u32_ty, false);
    let u32_mut = mk_ref_desc(&mut interns, 25, u32_ty, true);

    let map_i64 = mk_std_map(&mut interns, 30, i64_ty, u64_ty);
    let map_i64_ref = mk_ref_desc(&mut interns, 31, map_i64, false);
    let map_i64_mut = mk_ref_desc(&mut interns, 32, map_i64, true);
    let i64_ref = mk_ref_desc(&mut interns, 33, i64_ty, false);
    let u64_val_ref = mk_ref_desc(&mut interns, 34, u64_ty, false);

    let mut set_u64_d = mk_desc(
        35,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 35,
            },
            args: vec![u64_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: hs_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashSet,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    set_u64_d.js.needs_clone = true;
    interns.types.insert(set_u64_d);
    let set_u64 = TypeId(35);
    let set_u64_ref = mk_ref_desc(&mut interns, 36, set_u64, false);
    let set_u64_mut = mk_ref_desc(&mut interns, 37, set_u64, true);

    let tag_repr = EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false });
    let opt_u32 = mk_option(&mut interns, 40, u32_ty, tag_repr);
    let opt_u32_ref = mk_option(&mut interns, 41, u32_ref, tag_repr);
    let opt_u32_mut = mk_option(&mut interns, 42, u32_mut, tag_repr);
    let opt_u64 = mk_option(&mut interns, 43, u64_ty, tag_repr);
    let opt_u64_ref = mk_option(&mut interns, 44, u64_val_ref, tag_repr);
    let kv_u64_ref_tuple = TypeId(45);
    interns.types.insert(mk_desc(
        45,
        TypeKind::Tuple(vec![u64_ref, u32_ref]),
        8,
        true,
    ));
    let opt_kv_u64_ref = mk_option(&mut interns, 46, kv_u64_ref_tuple, tag_repr);
    let opt_usize = mk_option(&mut interns, 47, usize_ty, tag_repr);
    let size_hint_ty = TypeId(48);
    interns.types.insert(mk_desc(
        48,
        TypeKind::Tuple(vec![usize_ty, opt_usize]),
        8,
        true,
    ));

    let iter_u64 = mk_iter_struct(&mut interns, 50, 50, u64_ty, u32_ty);
    let iter_u64_ref = mk_ref_desc(&mut interns, 51, iter_u64, false);
    let iter_u64_mut = mk_ref_desc(&mut interns, 52, iter_u64, true);

    let occ_ty = TypeId(55);
    let vac_ty = TypeId(56);
    for (tid, name) in [(occ_ty, occ_name), (vac_ty, vac_name)] {
        interns.types.insert(mk_desc(
            tid.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: tid.0 as u64,
                },
                args: vec![u64_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
    }
    let occ_mut = mk_ref_desc(&mut interns, 57, occ_ty, true);
    let entry_ty = TypeId(58);
    let mut entry_d = mk_desc(
        58,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 58,
            },
            args: vec![u64_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_occ,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: occ_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v_vac,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: vac_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        24,
        true,
    );
    entry_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(entry_d);
    let _ = iter_name;

    assert_eq!(
        classify_tier1_i64_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            map_u64,
            false,
            &MapProofs::default(),
        ),
        Some((Tier1ValKind::Typed(TypedArrayKind::U32), false))
    );
    assert_eq!(
        classify_tier1_i64_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            map_i64,
            false,
            &MapProofs::default(),
        ),
        Some((Tier1ValKind::JsArray, true))
    );
    assert_eq!(
        classify_tier1_i64_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashSet,
            set_u64,
            false,
            &MapProofs::default(),
        ),
        Some((Tier1ValKind::None, false))
    );

    let storage_u64 = MapStorage::Tier1I64 {
        val: Tier1ValKind::Typed(TypedArrayKind::U32),
        signed: false,
    };
    let storage_i64 = MapStorage::Tier1I64 {
        val: Tier1ValKind::JsArray,
        signed: true,
    };
    let storage_set = MapStorage::Tier1I64 {
        val: Tier1ValKind::None,
        signed: false,
    };

    let emit_col = |name: &str,
                    kind: NativeCollectionKind,
                    op: MapOp,
                    storage: MapStorage,
                    args: Vec<TypeId>,
                    ret: TypeId|
     -> String {
        let sig = mk_sig(args, ret);
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let rw = rewrite_collection_with_config(&cx, kind, op, storage, MapLowerConfig::default())
            .unwrap_or_else(|e| panic!("{name} ({op:?}) failed: {e:?}"));
        let js = jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements));
        assert!(
            !js.contains("BigUint64Array") && !js.contains("BigInt64Array"),
            "Tier1I64 must NEVER emit BigUint64Array/BigInt64Array:\n{js}"
        );
        js
    };
    let emit_aux = |name: &str,
                    map_ty: TypeId,
                    aux_op: HashAuxOp,
                    storage: MapStorage,
                    args: Vec<TypeId>,
                    ret: TypeId|
     -> String {
        let sig = mk_sig(args, ret);
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let rw = rewrite_hash_aux(
            &cx,
            NativeCollectionKind::StdHashMap,
            map_ty,
            aux_op,
            storage,
            MapLowerConfig::default(),
        )
        .unwrap_or_else(|e| panic!("{name} ({aux_op:?}) failed: {e:?}"));
        let js = jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements));
        assert!(
            !js.contains("BigUint64Array") && !js.contains("BigInt64Array"),
            "Tier1I64 aux must NEVER emit BigUint64Array/BigInt64Array:\n{js}"
        );
        js
    };

    let fns = vec![
        emit_col(
            "u64_new",
            NativeCollectionKind::StdHashMap,
            MapOp::New,
            storage_u64,
            vec![],
            map_u64,
        ),
        emit_col(
            "u64_len",
            NativeCollectionKind::StdHashMap,
            MapOp::Len,
            storage_u64,
            vec![map_u64_ref],
            usize_ty,
        ),
        emit_col(
            "u64_empty",
            NativeCollectionKind::StdHashMap,
            MapOp::IsEmpty,
            storage_u64,
            vec![map_u64_ref],
            bool_ty,
        ),
        emit_col(
            "u64_ins",
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            storage_u64,
            vec![map_u64_mut, u64_ty, u32_ty],
            opt_u32,
        ),
        emit_col(
            "u64_get",
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            storage_u64,
            vec![map_u64_ref, u64_ref],
            opt_u32_ref,
        ),
        emit_col(
            "u64_get_mut",
            NativeCollectionKind::StdHashMap,
            MapOp::GetMut,
            storage_u64,
            vec![map_u64_mut, u64_ref],
            opt_u32_mut,
        ),
        emit_col(
            "u64_has",
            NativeCollectionKind::StdHashMap,
            MapOp::ContainsKey,
            storage_u64,
            vec![map_u64_ref, u64_ref],
            bool_ty,
        ),
        emit_col(
            "u64_rem",
            NativeCollectionKind::StdHashMap,
            MapOp::Remove,
            storage_u64,
            vec![map_u64_mut, u64_ref],
            opt_u32,
        ),
        emit_col(
            "u64_clear",
            NativeCollectionKind::StdHashMap,
            MapOp::Clear,
            storage_u64,
            vec![map_u64_mut],
            unit,
        ),
        emit_col(
            "u64_clone",
            NativeCollectionKind::StdHashMap,
            MapOp::Clone,
            storage_u64,
            vec![map_u64_ref],
            map_u64,
        ),
        emit_col(
            "u64_entry",
            NativeCollectionKind::StdHashMap,
            MapOp::Entry,
            storage_u64,
            vec![map_u64_mut, u64_ty],
            entry_ty,
        ),
        emit_aux(
            "u64_vac_ins",
            map_u64,
            HashAuxOp::VacantInsert,
            storage_u64,
            vec![vac_ty, u32_ty],
            u32_mut,
        ),
        emit_aux(
            "u64_occ_gm",
            map_u64,
            HashAuxOp::OccupiedGetMut,
            storage_u64,
            vec![occ_mut],
            u32_mut,
        ),
        emit_col(
            "u64_iter",
            NativeCollectionKind::StdHashMap,
            MapOp::Iter,
            storage_u64,
            vec![map_u64_ref],
            iter_u64,
        ),
        emit_aux(
            "u64_iter_next",
            map_u64,
            HashAuxOp::IterNext(HashIterFamily::MapIter),
            storage_u64,
            vec![iter_u64_mut],
            opt_kv_u64_ref,
        ),
        emit_aux(
            "u64_iter_len",
            map_u64,
            HashAuxOp::IterLen(HashIterFamily::MapIter),
            storage_u64,
            vec![iter_u64_ref],
            usize_ty,
        ),
        emit_aux(
            "u64_iter_sh",
            map_u64,
            HashAuxOp::IterSizeHint(HashIterFamily::MapIter),
            storage_u64,
            vec![iter_u64_ref],
            size_hint_ty,
        ),
        emit_col(
            "i64_new",
            NativeCollectionKind::StdHashMap,
            MapOp::New,
            storage_i64,
            vec![],
            map_i64,
        ),
        emit_col(
            "i64_ins",
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            storage_i64,
            vec![map_i64_mut, i64_ty, u64_ty],
            opt_u64,
        ),
        emit_col(
            "i64_get",
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            storage_i64,
            vec![map_i64_ref, i64_ref],
            opt_u64_ref,
        ),
        emit_col(
            "i64_rem",
            NativeCollectionKind::StdHashMap,
            MapOp::Remove,
            storage_i64,
            vec![map_i64_mut, i64_ref],
            opt_u64,
        ),
        emit_col(
            "set_new",
            NativeCollectionKind::StdHashSet,
            MapOp::New,
            storage_set,
            vec![],
            set_u64,
        ),
        emit_col(
            "set_ins",
            NativeCollectionKind::StdHashSet,
            MapOp::Insert,
            storage_set,
            vec![set_u64_mut, u64_ty],
            bool_ty,
        ),
        emit_col(
            "set_has",
            NativeCollectionKind::StdHashSet,
            MapOp::ContainsKey,
            storage_set,
            vec![set_u64_ref, u64_ref],
            bool_ty,
        ),
        emit_col(
            "set_rem",
            NativeCollectionKind::StdHashSet,
            MapOp::Remove,
            storage_set,
            vec![set_u64_mut, u64_ref],
            bool_ty,
        ),
    ];

    assert!(
        fns[0].contains("Uint32Array"),
        "u64 Tier1I64 new must allocate split Uint32Array lanes:\n{}",
        fns[0]
    );

    let harness = r#"
const assert = require("assert");
const slot = (v) => ({ $b: [v], $o: 0 });
const rd = (s) => s.$b[s.$o];

const m = u64_new();
assert.equal(u64_empty(m), true);
assert.equal(u64_len(m), 0);

// Edge u64 keys: 0, 1, 2^32-1, 2^32, >2^53, u64::MAX
const edgeKeys = [
  0n,
  1n,
  0xffffffffn,
  0x100000000n,
  (1n << 53n) + 7n,
  0xffffffffffffffffn,
  0xdeadbeefcafebaben,
];
for (let i = 0; i < edgeKeys.length; i++) {
  assert.deepEqual(u64_ins(m, edgeKeys[i], 100 + i), { TAG: "None" });
}
assert.equal(u64_len(m), edgeKeys.length);
for (let i = 0; i < edgeKeys.length; i++) {
  const g = u64_get(m, slot(edgeKeys[i]));
  assert.equal(g.TAG, "Some");
  assert.equal(rd(g._0), 100 + i);
  assert.equal(u64_has(m, slot(edgeKeys[i])), true);
}
assert.equal(u64_has(m, slot(0x100000001n)), false);

// Overwrite returns previous value.
const prev = u64_ins(m, 0xffffffffffffffffn, 999);
assert.deepEqual(prev, { TAG: "Some", _0: 105 });
assert.equal(rd(u64_get(m, slot(0xffffffffffffffffn))._0), 999);

// get_mut in-place update.
const gm = u64_get_mut(m, slot(0n));
assert.equal(gm.TAG, "Some");
gm._0.$b[gm._0.$o] = 777;
assert.equal(rd(u64_get(m, slot(0n))._0), 777);

// Heavy insert + grow/rehash + delete tombstones + re-insert across 300 keys.
for (let i = 10; i < 310; i++) {
  const k = (BigInt(i) << 33n) | BigInt(i * 2654435761 >>> 0);
  assert.deepEqual(u64_ins(m, k, i), { TAG: "None" });
}
assert.equal(u64_len(m), edgeKeys.length + 300);
for (let i = 10; i < 160; i++) {
  const k = (BigInt(i) << 33n) | BigInt(i * 2654435761 >>> 0);
  assert.deepEqual(u64_rem(m, slot(k)), { TAG: "Some", _0: i });
  assert.equal(u64_has(m, slot(k)), false);
}
assert.equal(u64_len(m), edgeKeys.length + 150);
// Re-insert into tombstones.
for (let i = 10; i < 60; i++) {
  const k = (BigInt(i) << 33n) | BigInt(i * 2654435761 >>> 0);
  assert.deepEqual(u64_ins(m, k, i + 1000), { TAG: "None" });
}
assert.equal(u64_len(m), edgeKeys.length + 200);

// Clone independence.
const c = u64_clone(m);
assert.equal(u64_len(c), u64_len(m));
u64_ins(c, 0n, 12345);
assert.equal(rd(u64_get(m, slot(0n))._0), 777);
assert.equal(rd(u64_get(c, slot(0n))._0), 12345);

// Entry Vacant + Occupied.
const eVac = u64_entry(m, 0xabcdef0123456789n);
assert.equal(eVac.TAG, "Vacant");
const vSlot = u64_vac_ins(eVac._0, 55);
assert.equal(rd(vSlot), 55);
const eOcc = u64_entry(m, 0xabcdef0123456789n);
assert.equal(eOcc.TAG, "Occupied");
const oSlot = u64_occ_gm(eOcc._0);
oSlot.$b[oSlot.$o] = 88;
assert.equal(rd(u64_get(m, slot(0xabcdef0123456789n))._0), 88);

// Iter + exact len/size_hint + full 64-bit key reconstruction.
const it = u64_iter(m);
const expectedLen = u64_len(m);
assert.equal(u64_iter_len(it), expectedLen);
let count = 0;
let sawMax = false;
for (;;) {
  const rem = u64_iter_len(it);
  const sh = u64_iter_sh(it);
  assert.equal(sh[0], rem);
  assert.deepEqual(sh[1], { TAG: "Some", _0: rem });
  const nxt = u64_iter_next(it);
  if (nxt.TAG === "None") break;
  const k = rd(nxt._0[0]);
  const v = rd(nxt._0[1]);
  if (k === 0xffffffffffffffffn) {
    assert.equal(v, 999);
    sawMax = true;
  }
  count++;
}
assert.equal(count, expectedLen);
assert.equal(sawMax, true);
assert.equal(u64_iter_len(it), 0);

u64_clear(m);
assert.equal(u64_len(m), 0);
assert.equal(u64_empty(m), true);

// Signed i64 keys with negative values, i64::MIN, i64::MAX and u64 values > 2^53.
const sm = i64_new();
const i64Min = -0x8000000000000000n;
const i64Max = 0x7fffffffffffffffn;
assert.deepEqual(i64_ins(sm, i64Min, 0xfedcba9876543210n), { TAG: "None" });
assert.deepEqual(i64_ins(sm, -1n, 42n), { TAG: "None" });
assert.deepEqual(i64_ins(sm, 0n, 0n), { TAG: "None" });
assert.deepEqual(i64_ins(sm, i64Max, 0x123456789abcdef0n), { TAG: "None" });
assert.equal(rd(i64_get(sm, slot(i64Min))._0), 0xfedcba9876543210n);
assert.equal(rd(i64_get(sm, slot(-1n))._0), 42n);
assert.equal(rd(i64_get(sm, slot(i64Max))._0), 0x123456789abcdef0n);
assert.deepEqual(i64_rem(sm, slot(-1n)), { TAG: "Some", _0: 42n });
assert.equal(i64_get(sm, slot(-1n)).TAG, "None");

// StdHashSet<u64>.
const s = set_new();
assert.equal(set_ins(s, 0xffffffffffffffffn), true);
assert.equal(set_ins(s, 0xffffffffffffffffn), false);
assert.equal(set_has(s, slot(0xffffffffffffffffn)), true);
assert.equal(set_rem(s, slot(0xffffffffffffffffn)), true);
assert.equal(set_has(s, slot(0xffffffffffffffffn)), false);
"#;
    run_js_in_node(&fns, harness);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node.js test exercising NestedStrMap map/set and live JS MapIterator cursors"
)]
fn nested_str_pair_map_and_set_and_live_iter_execute_in_node() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let std_crate = 1u64;
    let rs_name = interns.intern_str("RandomState");
    let hm_name = interns.intern_str("HashMap");
    let hs_name = interns.intern_str("HashSet");
    let str_struct_name = interns.intern_str("String");
    let vac_name = interns.intern_str("VacantEntry");
    let occ_name = interns.intern_str("OccupiedEntry");
    let v_occ = interns.intern_str("Occupied");
    let v_vac = interns.intern_str("Vacant");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));

    let string_ty = TypeId(8);
    let mut str_d = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 8,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: str_struct_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    );
    str_d.js.needs_clone = true;
    interns.types.insert(str_d);

    let pair_ty = TypeId(9);
    let mut pair_d = mk_desc(9, TypeKind::Tuple(vec![string_ty, string_ty]), 24, true);
    pair_d.js.needs_clone = true;
    interns.types.insert(pair_d);
    let pair_ref = mk_ref_desc(&mut interns, 11, pair_ty, false);

    let rs_ty = TypeId(10);
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    let map_ty = TypeId(20);
    let mut map_d = mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 20,
            },
            args: vec![pair_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    map_d.js.needs_clone = true;
    interns.types.insert(map_d);
    let map_ref = mk_ref_desc(&mut interns, 21, map_ty, false);
    let map_mut = mk_ref_desc(&mut interns, 22, map_ty, true);

    let set_ty = TypeId(25);
    let mut set_d = mk_desc(
        25,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 25,
            },
            args: vec![pair_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: hs_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashSet,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    set_d.js.needs_clone = true;
    interns.types.insert(set_d);
    let set_ref = mk_ref_desc(&mut interns, 26, set_ty, false);
    let set_mut = mk_ref_desc(&mut interns, 27, set_ty, true);

    let flat_str_map_ty = TypeId(28);
    let mut flat_d = mk_desc(
        28,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 28,
            },
            args: vec![string_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    flat_d.js.needs_clone = true;
    interns.types.insert(flat_d);
    let flat_map_ref = mk_ref_desc(&mut interns, 29, flat_str_map_ty, false);
    let string_ref = mk_ref_desc(&mut interns, 30, string_ty, false);

    let u32_ref = mk_ref_desc(&mut interns, 31, u32_ty, false);
    let u32_mut = mk_ref_desc(&mut interns, 32, u32_ty, true);
    let tag_repr = EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false });
    let opt_u32 = mk_option(&mut interns, 40, u32_ty, tag_repr);
    let opt_u32_ref = mk_option(&mut interns, 41, u32_ref, tag_repr);
    let opt_u32_mut = mk_option(&mut interns, 42, u32_mut, tag_repr);
    let kv_pair_ref = TypeId(43);
    interns.types.insert(mk_desc(
        43,
        TypeKind::Tuple(vec![pair_ref, u32_ref]),
        8,
        true,
    ));
    let opt_kv_pair_ref = mk_option(&mut interns, 44, kv_pair_ref, tag_repr);
    let flat_kv_ref = TypeId(45);
    interns.types.insert(mk_desc(
        45,
        TypeKind::Tuple(vec![string_ref, u32_ref]),
        8,
        true,
    ));
    let opt_flat_kv_ref = mk_option(&mut interns, 46, flat_kv_ref, tag_repr);
    let opt_usize = mk_option(&mut interns, 47, usize_ty, tag_repr);
    let size_hint_ty = TypeId(48);
    interns.types.insert(mk_desc(
        48,
        TypeKind::Tuple(vec![usize_ty, opt_usize]),
        8,
        true,
    ));

    let iter_ty = mk_iter_struct(&mut interns, 50, 50, pair_ty, u32_ty);
    let iter_ref = mk_ref_desc(&mut interns, 51, iter_ty, false);
    let iter_mut = mk_ref_desc(&mut interns, 52, iter_ty, true);
    let flat_iter_ty = mk_iter_struct(&mut interns, 53, 53, string_ty, u32_ty);
    let flat_iter_ref = mk_ref_desc(&mut interns, 54, flat_iter_ty, false);
    let flat_iter_mut = mk_ref_desc(&mut interns, 55, flat_iter_ty, true);

    let occ_ty = TypeId(56);
    let vac_ty = TypeId(57);
    for (tid, name) in [(occ_ty, occ_name), (vac_ty, vac_name)] {
        interns.types.insert(mk_desc(
            tid.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: tid.0 as u64,
                },
                args: vec![pair_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
    }
    let occ_mut = mk_ref_desc(&mut interns, 58, occ_ty, true);
    let entry_ty = TypeId(59);
    let mut entry_d = mk_desc(
        59,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 59,
            },
            args: vec![pair_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_occ,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: occ_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v_vac,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: vac_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        24,
        true,
    );
    entry_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(entry_d);

    assert!(is_str_pair_key_map(
        &interns.types,
        NativeCollectionKind::StdHashMap,
        map_ty
    ));
    assert!(is_str_pair_key_map(
        &interns.types,
        NativeCollectionKind::StdHashSet,
        set_ty
    ));

    let nested_storage = MapStorage::NestedStrMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    let live_js_storage = MapStorage::JsMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    let preserve_cfg = MapLowerConfig {
        str_repr: crate::lower::StrWireRepr::Bytes,
        preserve_key: true,
    };

    let emit_col = |name: &str,
                    kind: NativeCollectionKind,
                    op: MapOp,
                    storage: MapStorage,
                    cfg: MapLowerConfig,
                    args: Vec<TypeId>,
                    ret: TypeId|
     -> String {
        let sig = mk_sig(args, ret);
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: cfg.str_repr,
            utf16_str_enabled: false,
        };
        let rw = rewrite_collection_with_config(&cx, kind, op, storage, cfg)
            .unwrap_or_else(|e| panic!("{name} ({op:?}) failed: {e:?}"));
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };
    let emit_aux = |name: &str,
                    map_ty: TypeId,
                    aux_op: HashAuxOp,
                    storage: MapStorage,
                    cfg: MapLowerConfig,
                    args: Vec<TypeId>,
                    ret: TypeId|
     -> String {
        let sig = mk_sig(args, ret);
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: cfg.str_repr,
            utf16_str_enabled: false,
        };
        let rw = rewrite_hash_aux(
            &cx,
            NativeCollectionKind::StdHashMap,
            map_ty,
            aux_op,
            storage,
            cfg,
        )
        .unwrap_or_else(|e| panic!("{name} ({aux_op:?}) failed: {e:?}"));
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };

    let nm_iter_js = emit_col(
        "nm_iter",
        NativeCollectionKind::StdHashMap,
        MapOp::Iter,
        nested_storage,
        preserve_cfg,
        vec![map_ref],
        iter_ty,
    );
    let flat_iter_js = emit_col(
        "flat_iter",
        NativeCollectionKind::StdHashMap,
        MapOp::Iter,
        live_js_storage,
        preserve_cfg,
        vec![flat_map_ref],
        flat_iter_ty,
    );
    assert!(
        !nm_iter_js.contains("Array.from"),
        "Live NestedStrMap::iter must NOT use Array.from:\n{nm_iter_js}"
    );
    assert!(
        !flat_iter_js.contains("Array.from")
            && (flat_iter_js.contains(".entries()") || flat_iter_js.contains(".values()")),
        "Live JsMap::iter must use zero-Array.from native MapIterator cursor:\n{flat_iter_js}"
    );

    let fns = vec![
        emit_col(
            "nm_new",
            NativeCollectionKind::StdHashMap,
            MapOp::New,
            nested_storage,
            preserve_cfg,
            vec![],
            map_ty,
        ),
        emit_col(
            "nm_len",
            NativeCollectionKind::StdHashMap,
            MapOp::Len,
            nested_storage,
            preserve_cfg,
            vec![map_ref],
            usize_ty,
        ),
        emit_col(
            "nm_empty",
            NativeCollectionKind::StdHashMap,
            MapOp::IsEmpty,
            nested_storage,
            preserve_cfg,
            vec![map_ref],
            bool_ty,
        ),
        emit_col(
            "nm_ins",
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            nested_storage,
            preserve_cfg,
            vec![map_mut, pair_ty, u32_ty],
            opt_u32,
        ),
        emit_col(
            "nm_get",
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            nested_storage,
            preserve_cfg,
            vec![map_ref, pair_ref],
            opt_u32_ref,
        ),
        emit_col(
            "nm_get_mut",
            NativeCollectionKind::StdHashMap,
            MapOp::GetMut,
            nested_storage,
            preserve_cfg,
            vec![map_mut, pair_ref],
            opt_u32_mut,
        ),
        emit_col(
            "nm_has",
            NativeCollectionKind::StdHashMap,
            MapOp::ContainsKey,
            nested_storage,
            preserve_cfg,
            vec![map_ref, pair_ref],
            bool_ty,
        ),
        emit_col(
            "nm_rem",
            NativeCollectionKind::StdHashMap,
            MapOp::Remove,
            nested_storage,
            preserve_cfg,
            vec![map_mut, pair_ref],
            opt_u32,
        ),
        emit_col(
            "nm_clear",
            NativeCollectionKind::StdHashMap,
            MapOp::Clear,
            nested_storage,
            preserve_cfg,
            vec![map_mut],
            unit,
        ),
        emit_col(
            "nm_clone",
            NativeCollectionKind::StdHashMap,
            MapOp::Clone,
            nested_storage,
            preserve_cfg,
            vec![map_ref],
            map_ty,
        ),
        emit_col(
            "nm_entry",
            NativeCollectionKind::StdHashMap,
            MapOp::Entry,
            nested_storage,
            preserve_cfg,
            vec![map_mut, pair_ty],
            entry_ty,
        ),
        emit_aux(
            "nm_vac_ins",
            map_ty,
            HashAuxOp::VacantInsert,
            nested_storage,
            preserve_cfg,
            vec![vac_ty, u32_ty],
            u32_mut,
        ),
        emit_aux(
            "nm_occ_gm",
            map_ty,
            HashAuxOp::OccupiedGetMut,
            nested_storage,
            preserve_cfg,
            vec![occ_mut],
            u32_mut,
        ),
        nm_iter_js,
        emit_aux(
            "nm_iter_next",
            map_ty,
            HashAuxOp::IterNext(HashIterFamily::MapIter),
            nested_storage,
            preserve_cfg,
            vec![iter_mut],
            opt_kv_pair_ref,
        ),
        emit_aux(
            "nm_iter_len",
            map_ty,
            HashAuxOp::IterLen(HashIterFamily::MapIter),
            nested_storage,
            preserve_cfg,
            vec![iter_ref],
            usize_ty,
        ),
        emit_aux(
            "nm_iter_sh",
            map_ty,
            HashAuxOp::IterSizeHint(HashIterFamily::MapIter),
            nested_storage,
            preserve_cfg,
            vec![iter_ref],
            size_hint_ty,
        ),
        emit_col(
            "ns_new",
            NativeCollectionKind::StdHashSet,
            MapOp::New,
            nested_storage,
            MapLowerConfig::default(),
            vec![],
            set_ty,
        ),
        emit_col(
            "ns_ins",
            NativeCollectionKind::StdHashSet,
            MapOp::Insert,
            nested_storage,
            MapLowerConfig::default(),
            vec![set_mut, pair_ty],
            bool_ty,
        ),
        emit_col(
            "ns_has",
            NativeCollectionKind::StdHashSet,
            MapOp::ContainsKey,
            nested_storage,
            MapLowerConfig::default(),
            vec![set_ref, pair_ref],
            bool_ty,
        ),
        emit_col(
            "ns_rem",
            NativeCollectionKind::StdHashSet,
            MapOp::Remove,
            nested_storage,
            MapLowerConfig::default(),
            vec![set_mut, pair_ref],
            bool_ty,
        ),
        emit_col(
            "ns_len",
            NativeCollectionKind::StdHashSet,
            MapOp::Len,
            nested_storage,
            MapLowerConfig::default(),
            vec![set_ref],
            usize_ty,
        ),
        flat_iter_js,
        emit_aux(
            "flat_iter_next",
            flat_str_map_ty,
            HashAuxOp::IterNext(HashIterFamily::MapIter),
            live_js_storage,
            preserve_cfg,
            vec![flat_iter_mut],
            opt_flat_kv_ref,
        ),
        emit_aux(
            "flat_iter_len",
            flat_str_map_ty,
            HashAuxOp::IterLen(HashIterFamily::MapIter),
            live_js_storage,
            preserve_cfg,
            vec![flat_iter_ref],
            usize_ty,
        ),
        emit_aux(
            "flat_iter_sh",
            flat_str_map_ty,
            HashAuxOp::IterSizeHint(HashIterFamily::MapIter),
            live_js_storage,
            preserve_cfg,
            vec![flat_iter_ref],
            size_hint_ty,
        ),
    ];

    let harness = r#"
const assert = require("assert");
const mkS = (s, cap = s.length) => ({ s, cap });
const mkP = (a, b, capA = a.length) => [mkS(a, capA), mkS(b)];
const rd = (s) => s.$b[s.$o];

// 1. NestedStrMap<(String, String), u32> with preserve_key=true + prototype keys.
const m = nm_new();
assert.equal(nm_empty(m), true);
assert.equal(nm_len(m), 0);

assert.deepEqual(nm_ins(m, mkP("ns", "a", 99), 1), { TAG: "None" });
assert.deepEqual(nm_ins(m, mkP("ns", "b"), 2), { TAG: "None" });
assert.deepEqual(nm_ins(m, mkP("__proto__", "constructor"), 3), { TAG: "None" });
assert.equal(nm_len(m), 3);

// Overwrite preserves original String key capacity (99) when preserve_key=true.
assert.deepEqual(nm_ins(m, mkP("ns", "a", 2), 10), { TAG: "Some", _0: 1 });
assert.equal(rd(nm_get(m, mkP("ns", "a"))._0), 10);

// get_mut updates value in place.
const gm = nm_get_mut(m, mkP("ns", "b"));
assert.equal(gm.TAG, "Some");
gm._0.$b[gm._0.$o] = 20;
assert.equal(rd(nm_get(m, mkP("ns", "b"))._0), 20);

// Entry Vacant + Occupied.
const ev = nm_entry(m, mkP("other", "x"));
assert.equal(ev.TAG, "Vacant");
const evSlot = nm_vac_ins(ev._0, 40);
assert.equal(rd(evSlot), 40);
assert.equal(nm_len(m), 4);
const eo = nm_entry(m, mkP("other", "x"));
assert.equal(eo.TAG, "Occupied");
const eoSlot = nm_occ_gm(eo._0);
eoSlot.$b[eoSlot.$o] = 44;
assert.equal(rd(nm_get(m, mkP("other", "x"))._0), 44);

// Live zero-Array.from 2-level iterator + exact len/size_hint + preserved key cap.
const it = nm_iter(m);
assert.equal(nm_iter_len(it), 4);
const seen = [];
for (let step = 4; step >= 0; step--) {
  assert.equal(nm_iter_len(it), step);
  const sh = nm_iter_sh(it);
  assert.equal(sh[0], step);
  assert.deepEqual(sh[1], { TAG: "Some", _0: step });
  const nxt = nm_iter_next(it);
  if (step === 0) {
    assert.equal(nxt.TAG, "None");
    assert.equal(nm_iter_len(it), 0);
  } else {
    assert.equal(nxt.TAG, "Some");
    const kp = nxt._0[0];
    const v = rd(nxt._0[1]);
    if (kp[0].s === "ns" && kp[1].s === "a") assert.equal(kp[0].cap, 99);
    seen.push(kp[0].s + ":" + kp[1].s + "=" + v);
  }
}
assert.deepEqual(seen.sort(), ["__proto__:constructor=3", "ns:a=10", "ns:b=20", "other:x=44"]);

// Clone independence.
const c = nm_clone(m);
nm_ins(c, mkP("ns", "a"), 999);
assert.equal(rd(nm_get(m, mkP("ns", "a"))._0), 10);

// Remove cleans up empty inner maps so m.m.size drops to 0.
assert.deepEqual(nm_rem(m, mkP("ns", "a")), { TAG: "Some", _0: 10 });
assert.equal(m.m.has("ns"), true);
assert.deepEqual(nm_rem(m, mkP("ns", "b")), { TAG: "Some", _0: 20 });
assert.equal(m.m.has("ns"), false);
assert.deepEqual(nm_rem(m, mkP("__proto__", "constructor")), { TAG: "Some", _0: 3 });
assert.deepEqual(nm_rem(m, mkP("other", "x")), { TAG: "Some", _0: 44 });
assert.equal(nm_len(m), 0);
assert.equal(m.m.size, 0);

// Clear resets both outer map and size.
assert.equal(nm_len(c), 4);
nm_clear(c);
assert.equal(nm_len(c), 0);
assert.equal(c.m.size, 0);

// 2. NestedStrMap Set<(String, String)>.
const s = ns_new();
assert.equal(ns_ins(s, mkP("k0", "k1")), true);
assert.equal(ns_ins(s, mkP("k0", "k1")), false);
assert.equal(ns_has(s, mkP("k0", "k1")), true);
assert.equal(ns_len(s), 1);
assert.equal(ns_rem(s, mkP("k0", "k1")), true);
assert.equal(ns_len(s), 0);
assert.equal(s.m.size, 0);

// 3. Direct Live JS MapIterator `{ it, n }` exact len/size_hint (preserve_key=true stores [v, orig_k]).
const fm = new Map([
  ["a", [[1], mkS("a", 11)]],
  ["b", [[2], mkS("b", 22)]],
  ["c", [[3], mkS("c", 33)]],
]);
const fit = flat_iter(fm);
const gotFlat = [];
for (let rem = 3; rem >= 0; rem--) {
  assert.equal(flat_iter_len(fit), rem);
  const sh = flat_iter_sh(fit);
  assert.equal(sh[0], rem);
  assert.deepEqual(sh[1], { TAG: "Some", _0: rem });
  const nxt = flat_iter_next(fit);
  if (rem === 0) {
    assert.equal(nxt.TAG, "None");
    assert.equal(flat_iter_len(fit), 0);
  } else {
    assert.equal(nxt.TAG, "Some");
    gotFlat.push(nxt._0[0].s + ":" + nxt._0[0].cap + "=" + rd(nxt._0[1]));
  }
}
assert.deepEqual(gotFlat, ["a:11=1", "b:22=2", "c:33=3"]);
"#;
    run_js_in_node(&fns, harness);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers positive UnsafeCell<HashMap> / UnsafeCell<HostHashMap> DropGlue lowering and negative ManuallyDrop/CustomGuard/ZstDrop/MaybeUninit checks"
)]
fn unsafe_cell_drop_glue_peels_transparent_wrapper_and_fails_closed_on_custom_or_manually_drop() {
    use mires_object::jir::semantic::DropGlueLoop;
    use mires_object::jir::types::{AdtKind, DropKind, FieldIdx, FloatWidth, TransparentField};

    let mut interns = Interns::new();
    let std_crate = 1u64;
    let mires_crate = 2u64;
    let user_crate = 3u64;

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_md = interns.intern_str("ManuallyDrop");
    let s_guard = interns.intern_str("CustomGuard");
    let s_zst_drop = interns.intern_str("ZstDrop");
    let s_zst_guard = interns.intern_str("ZstDropGuard");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_drop_val = interns.intern_str("DropVal");
    let s_host_hm = interns.intern_str("HostHashMap");
    let s_inner = interns.intern_str("RawInner");
    let s_val = interns.intern_str("value");

    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let f64_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let rs_ty = TypeId(5);
    let hm_ty = TypeId(6);
    let uc_hm_ty = TypeId(7);
    let mut_uc_hm_ty = TypeId(8);
    let drop_val_ty = TypeId(9);
    let hm_drop_val_ty = TypeId(10);
    let uc_hm_drop_val_ty = TypeId(11);
    let mut_uc_hm_drop_val_ty = TypeId(12);
    let md_hm_ty = TypeId(13);
    let mut_md_hm_ty = TypeId(14);
    let custom_guard_ty = TypeId(15);
    let mut_custom_guard_ty = TypeId(16);
    let zst_drop_ty = TypeId(17);
    let zst_guard_ty = TypeId(18);
    let mut_zst_guard_ty = TypeId(19);
    let mu_hm_ty = TypeId(20);
    let mut_mu_hm_ty = TypeId(21);
    let raw_inner_ty = TypeId(22);
    let host_hm_ty = TypeId(23);
    let uc_host_hm_ty = TypeId(24);
    let mut_uc_host_hm_ty = TypeId(25);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_desc(3, TypeKind::Float(FloatWidth::F64), 8, false));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 1,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    let mk_std_hm = |id: u128, v_ty: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 2,
                },
                args: vec![usize_ty, v_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        );
        d.layout.drop = DropKind::Own;
        d
    };
    interns.types.insert(mk_std_hm(6, f64_ty));

    let mk_transparent_wrap = |id: u128,
                               name: mires_object::jir::interns::StrId,
                               crate_id: u64,
                               local_hash: u64,
                               inner_ty: TypeId,
                               peeled_ty: TypeId,
                               drop: DropKind,
                               extra_fields: Vec<FieldDescriptor>| {
        let mut fields = vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: inner_ty,
            offset: 0,
        }];
        fields.extend(extra_fields);
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash,
                },
                args: vec![inner_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            24,
            true,
        );
        d.layout.drop = drop;
        d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: inner_ty,
        });
        d.js.peeled = peeled_ty;
        d
    };

    // UnsafeCell<HashMap<usize, f64>> (drop-transparent: Structural drop, no own Drop).
    interns.types.insert(mk_transparent_wrap(
        7,
        s_uc,
        0,
        10,
        hm_ty,
        hm_ty,
        DropKind::Structural,
        vec![],
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: uc_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));

    // DropVal + HashMap<usize, DropVal> + UnsafeCell<HashMap<usize, DropVal>>.
    let mut dv = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 20,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_drop_val,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    dv.layout.drop = DropKind::Own;
    interns.types.insert(dv);
    interns.types.insert(mk_std_hm(10, drop_val_ty));
    interns.types.insert(mk_transparent_wrap(
        11,
        s_uc,
        0,
        10,
        hm_drop_val_ty,
        hm_drop_val_ty,
        DropKind::Structural,
        vec![],
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: uc_hm_drop_val_ty,
            mutable: true,
        },
        4,
        false,
    ));

    // ManuallyDrop<HashMap<usize, DropVal>> (DropKind::None — suppresses inner Drop!).
    interns.types.insert(mk_transparent_wrap(
        13,
        s_md,
        0,
        11,
        hm_drop_val_ty,
        hm_drop_val_ty,
        DropKind::None,
        vec![],
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::Reference {
            pointee: md_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));

    // #[repr(transparent)] struct CustomGuard(HashMap<usize, f64>) with DropKind::Own.
    interns.types.insert(mk_transparent_wrap(
        15,
        s_guard,
        user_crate,
        21,
        hm_ty,
        hm_ty,
        DropKind::Own,
        vec![],
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: custom_guard_ty,
            mutable: true,
        },
        4,
        false,
    ));

    // #[repr(transparent)] struct ZstDropGuard(HashMap<usize, f64>, ZstDrop) where ZstDrop has Drop.
    let mut zst_d = mk_desc(
        17,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 22,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_zst_drop,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
        false,
    );
    zst_d.layout = LayoutFacts::zst();
    zst_d.layout.drop = DropKind::Own;
    interns.types.insert(zst_d);
    interns.types.insert(mk_transparent_wrap(
        18,
        s_zst_guard,
        user_crate,
        23,
        hm_ty,
        hm_ty,
        DropKind::Structural,
        vec![FieldDescriptor {
            key: FieldKey::Index(1),
            ty: zst_drop_ty,
            offset: 0,
        }],
    ));
    interns.types.insert(mk_desc(
        19,
        TypeKind::Reference {
            pointee: zst_guard_ty,
            mutable: true,
        },
        4,
        false,
    ));

    // MaybeUninit<HashMap<usize, f64>> (transparent union — must NOT drop inner).
    let mut mu_d = mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 12,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_mu,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: unit,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: hm_ty,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        24,
        false,
    );
    mu_d.layout.drop = DropKind::None;
    mu_d.js.transparent = Some(TransparentField {
        field: FieldIdx(1),
        ty: hm_ty,
    });
    mu_d.js.peeled = hm_ty;
    mu_d.js.crosses_transparent_union = true;
    interns.types.insert(mu_d);
    interns.types.insert(mk_desc(
        21,
        TypeKind::Reference {
            pointee: mu_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));

    // UnsafeCell<HostHashMap<u32, u32>> (transparent wrapper over transparent HostHashMap).
    interns.types.insert(mk_desc(
        22,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 1,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let mut host_hm = mk_desc(
        23,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 2,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_host_hm,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: raw_inner_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        4,
        true,
    );
    host_hm.layout.drop = DropKind::Own;
    host_hm.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_inner_ty,
    });
    host_hm.js.peeled = raw_inner_ty;
    interns.types.insert(host_hm);
    interns.types.insert(mk_transparent_wrap(
        24,
        s_uc,
        0,
        10,
        host_hm_ty,
        raw_inner_ty,
        DropKind::Structural,
        vec![],
    ));
    interns.types.insert(mk_desc(
        25,
        TypeKind::Reference {
            pointee: uc_host_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));

    let tier1_f64 = MapStorage::Tier1(
        classify_tier1_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            hm_ty,
            false,
        )
        .expect("HashMap<usize, f64> must classify as Tier1"),
    );

    let mk_drop_sig = |arg_ty: TypeId| Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![arg_ty],
        result: unit,
    };

    // 1. Positive: UnsafeCell<HashMap<usize, f64>> DropGlue lowers cleanly under Tier1 and SSA.
    assert_eq!(
        collection_kind_of(&interns.types, uc_hm_ty),
        Some((NativeCollectionKind::StdHashMap, hm_ty))
    );
    let uc_sig = mk_drop_sig(mut_uc_hm_ty);
    let uc_cx = LowerCx {
        semantic: BodySemantic::DropGlue {
            ty: uc_hm_ty,
            loop_bound: DropGlueLoop::General,
        },
        sig: &uc_sig,
        table: &interns.types,
        interns: &interns,
        element_glue: None,
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::default(),
        utf16_str_enabled: false,
    };
    let uc_rewrite = rewrite_collection_with_config(
        &uc_cx,
        NativeCollectionKind::StdHashMap,
        MapOp::Drop,
        tier1_f64,
        MapLowerConfig::default(),
    )
    .expect("UnsafeCell<HashMap<usize, f64>> DropGlue must lower under Tier1");
    assert_eq!(
        uc_rewrite.statements.len(),
        1,
        "trivial f64 value DropGlue must lower to a no-op return"
    );
    let ssa_drop = try_build_ssa_op(
        mires_object::jir::semantic::ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 99,
            },
            instantiation: 99,
        },
        &uc_cx,
        NativeCollectionKind::StdHashMap,
        MapOp::Drop,
        tier1_f64,
        MapLowerConfig::default(),
    );
    assert!(
        ssa_drop.is_some(),
        "UnsafeCell<HashMap<usize, f64>> DropGlue must also lower to SSA no-op"
    );

    // 2. Positive: UnsafeCell<HashMap<usize, DropVal>> DropGlue lowers to element drop loop.
    let elem_glue = crate::item::JsName::new("drop_val_glue".to_owned());
    let uc_dv_sig = mk_drop_sig(mut_uc_hm_drop_val_ty);
    let uc_dv_cx = LowerCx {
        semantic: BodySemantic::DropGlue {
            ty: uc_hm_drop_val_ty,
            loop_bound: DropGlueLoop::General,
        },
        sig: &uc_dv_sig,
        table: &interns.types,
        interns: &interns,
        element_glue: Some(&elem_glue),
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::default(),
        utf16_str_enabled: false,
    };
    let uc_dv_rewrite = rewrite_collection_with_config(
        &uc_dv_cx,
        NativeCollectionKind::StdHashMap,
        MapOp::Drop,
        MapStorage::default(),
        MapLowerConfig::default(),
    )
    .expect("UnsafeCell<HashMap<usize, DropVal>> DropGlue must lower with element drop loop");
    assert!(
        uc_dv_rewrite.item_references.contains(&elem_glue),
        "UnsafeCell<HashMap<usize, DropVal>> DropGlue must invoke element drop glue"
    );

    // 3. Positive: UnsafeCell<HostHashMap<u32, u32>> preserves HostHashMap identity and lowers.
    assert_eq!(
        collection_kind_of(&interns.types, uc_host_hm_ty),
        Some((NativeCollectionKind::HostHashMap, host_hm_ty))
    );
    let uc_host_sig = mk_drop_sig(mut_uc_host_hm_ty);
    let uc_host_cx = LowerCx {
        semantic: BodySemantic::DropGlue {
            ty: uc_host_hm_ty,
            loop_bound: DropGlueLoop::General,
        },
        sig: &uc_host_sig,
        table: &interns.types,
        interns: &interns,
        element_glue: None,
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::default(),
        utf16_str_enabled: false,
    };
    rewrite_collection_with_config(
        &uc_host_cx,
        NativeCollectionKind::HostHashMap,
        MapOp::Drop,
        MapStorage::default(),
        MapLowerConfig::default(),
    )
    .expect("UnsafeCell<HostHashMap<u32, u32>> DropGlue must lower cleanly");

    // 4. Negative (fail-closed): ManuallyDrop, CustomGuard (DropKind::Own), ZstDropGuard, and
    //    MaybeUninit MUST NOT be peeled as MapOp::Drop!
    for (label, dropped, arg_ty, glue) in [
        (
            "ManuallyDrop<HashMap>",
            md_hm_ty,
            mut_md_hm_ty,
            Some(&elem_glue),
        ),
        (
            "CustomGuard(HashMap)",
            custom_guard_ty,
            mut_custom_guard_ty,
            None,
        ),
        (
            "ZstDropGuard(HashMap, ZstDrop)",
            zst_guard_ty,
            mut_zst_guard_ty,
            None,
        ),
        ("MaybeUninit<HashMap>", mu_hm_ty, mut_mu_hm_ty, None),
    ] {
        let sig = mk_drop_sig(arg_ty);
        let cx = LowerCx {
            semantic: BodySemantic::DropGlue {
                ty: dropped,
                loop_bound: DropGlueLoop::General,
            },
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: glue,
            native_string_enabled: false,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::default(),
            utf16_str_enabled: false,
        };
        let res = rewrite_collection_with_config(
            &cx,
            NativeCollectionKind::StdHashMap,
            MapOp::Drop,
            MapStorage::default(),
            MapLowerConfig::default(),
        );
        assert!(
            res.is_err(),
            "{label} DropGlue MUST decline rather than skipping/forging drop semantics"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Tier1I64 lowering checks for unsigned and signed 64-bit integer pairs"
)]
fn tier1_i64_lowers_64bit_u32_and_i32_pairs_without_bigint() {
    use mires_object::jir::types::IntWidth;

    let mut interns = Interns::new();
    let s_hm = interns.intern_str("HashMap");
    let s_rs = interns.intern_str("RandomState");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_iter = interns.intern_str("Iter");

    let u32_ty = TypeId(1);
    let i32_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let pair_u32_ty = TypeId(4);
    let pair_i32_ty = TypeId(5);
    let rs_ty = TypeId(6);
    let hm_u32_ty = TypeId(7);
    let hm_i32_ty = TypeId(8);
    let ref_hm_u32 = TypeId(9);
    let mut_hm_u32 = TypeId(10);
    let ref_pair_u32 = TypeId(11);
    let ref_u32 = TypeId(12);
    let opt_u32 = TypeId(13);
    let opt_ref_u32 = TypeId(14);
    let pair_ref_i32_u32 = TypeId(15);
    let ref_pair_i32 = TypeId(16);
    let opt_iter_i32 = TypeId(17);
    let iter_i32_ty = TypeId(18);
    let mut_iter_i32 = TypeId(19);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
    interns
        .types
        .insert(mk_desc(4, TypeKind::Tuple(vec![u32_ty, u32_ty]), 8, true));
    interns
        .types
        .insert(mk_desc(5, TypeKind::Tuple(vec![i32_ty, i32_ty]), 8, true));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 6,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    for (id, k_ty) in [(7u128, pair_u32_ty), (8, pair_i32_ty)] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![k_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
    }
    for (id, pointee, mutable) in [
        (9u128, hm_u32_ty, false),
        (10, hm_u32_ty, true),
        (11, pair_u32_ty, false),
        (12, u32_ty, false),
        (16, pair_i32_ty, false),
        (19, iter_i32_ty, true),
    ] {
        let mut r = mk_desc(id, TypeKind::Reference { pointee, mutable }, 4, false);
        r.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
        interns.types.insert(r);
    }
    interns.types.insert(mk_desc(
        15,
        TypeKind::Tuple(vec![ref_pair_i32, ref_u32]),
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        18,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 18,
            },
            args: vec![pair_i32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_iter,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    for (id, payload) in [(13u128, u32_ty), (14, ref_u32), (17, pair_ref_i32_u32)] {
        let mut opt = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
            true,
        );
        opt.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt);
    }

    // Both `(u32, u32)` and `(i32, i32)` classify into the 2-column `Tier1I64` flat SoA layout.
    let expected_layout = Some((Tier1ValKind::Typed(TypedArrayKind::U32), false));
    assert_eq!(
        classify_tier1_i64_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            hm_u32_ty,
            false,
            &MapProofs::default(),
        ),
        expected_layout,
        "HashMap<(u32, u32), u32> must select 2-column Tier1I64 flat SoA"
    );
    assert_eq!(
        classify_tier1_i64_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            hm_i32_ty,
            false,
            &MapProofs::default(),
        ),
        expected_layout,
        "HashMap<(i32, i32), u32> must select 2-column Tier1I64 flat SoA"
    );
    assert_eq!(
        classify_tier1_layout(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            hm_u32_ty,
            false,
        ),
        None,
        "64-bit (u32, u32) MUST NOT pack into single-column f64 Tier1"
    );

    let storage = MapStorage::Tier1I64 {
        val: Tier1ValKind::Typed(TypedArrayKind::U32),
        signed: false,
    };
    let sig_insert = Signature {
        arguments: vec![mut_hm_u32, pair_u32_ty, u32_ty],
        result: opt_u32,
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
    };
    let cx_insert = LowerCx {
        semantic: BodySemantic::Ordinary,
        sig: &sig_insert,
        table: &interns.types,
        interns: &interns,
        element_glue: None,
        native_string_enabled: true,
        native_vec_enabled: true,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    let insert_rw = rewrite_collection_with_config(
        &cx_insert,
        NativeCollectionKind::StdHashMap,
        MapOp::Insert,
        storage,
        MapLowerConfig::default(),
    )
    .expect("HashMap<(u32, u32), u32>::insert must lower on Tier1I64");
    let insert_js = crate::jsast::program_to_string(&insert_rw.statements);
    assert!(
        !insert_js.contains("BigInt"),
        "IntPair64 insert must emit ZERO BigInt ops:\n{insert_js}"
    );
    assert!(
        insert_js.contains(".kl") && insert_js.contains(".kh") && insert_js.contains("Math.imul"),
        "IntPair64 insert must use Uint32Array kl/kh columns and Math.imul hash:\n{insert_js}"
    );

    let sig_get = Signature {
        arguments: vec![ref_hm_u32, ref_pair_u32],
        result: opt_ref_u32,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    let cx_get = LowerCx {
        sig: &sig_get,
        ..cx_insert
    };
    let get_rw = rewrite_collection_with_config(
        &cx_get,
        NativeCollectionKind::StdHashMap,
        MapOp::Get,
        storage,
        MapLowerConfig::default(),
    )
    .expect("HashMap<(u32, u32), u32>::get must lower on Tier1I64");
    let get_js = crate::jsast::program_to_string(&get_rw.statements);
    assert!(
        !get_js.contains("BigInt") && get_js.contains(".kl") && get_js.contains(".kh"),
        "IntPair64 get must probe kl/kh without BigInt:\n{get_js}"
    );

    // `(i32, i32)` iterator reconstruction must restore signed 32-bit values via `| 0` with no BigInt.
    let sig_iter_next = Signature {
        arguments: vec![mut_iter_i32],
        result: opt_iter_i32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let cx_iter = LowerCx {
        sig: &sig_iter_next,
        ..cx_insert
    };
    let iter_rw = rewrite_hash_aux(
        &cx_iter,
        NativeCollectionKind::StdHashMap,
        hm_i32_ty,
        HashAuxOp::IterNext(HashIterFamily::MapIter),
        storage,
        MapLowerConfig::default(),
    )
    .expect("HashMap<(i32, i32), u32>::Iter::next must lower on Tier1I64");
    let iter_js = crate::jsast::program_to_string(&iter_rw.statements);
    assert!(
        !iter_js.contains("BigInt") && iter_js.contains("| 0"),
        "IntPair64 (i32, i32) Iter::next must reconstruct signed i32 elements without BigInt:\n{iter_js}"
    );

    // Ensure `bool_ty` stays used (for completeness in `ContainsKey` signature).
    let sig_has = Signature {
        arguments: vec![ref_hm_u32, ref_pair_u32],
        result: bool_ty,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    let cx_has = LowerCx {
        sig: &sig_has,
        ..cx_insert
    };
    assert!(rewrite_collection_with_config(
        &cx_has,
        NativeCollectionKind::StdHashMap,
        MapOp::ContainsKey,
        storage,
        MapLowerConfig::default(),
    )
    .is_ok());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end native map key lowering coverage for JsString, Rc<str>, Cow<str>, and raw pointers"
)]
fn native_map_supports_js_string_rc_str_cow_str_and_thin_raw_ptr_keys_and_rejects_fat_ptr() {
    use mires_object::jir::types::{IntWidth, PointerForm};

    let mut interns = Interns::new();
    let s_hm = interns.intern_str("HashMap");
    let s_rs = interns.intern_str("RandomState");
    let s_js_str = interns.intern_str("JsString");
    let s_rc = interns.intern_str("Rc");
    let s_ptr = interns.intern_str("ptr");
    let s_str_struct = interns.intern_str("String");
    let s_borrowed = interns.intern_str("Borrowed");
    let s_owned = interns.intern_str("Owned");
    let s_f0 = interns.intern_str("_0");

    let u32_ty = TypeId(1);
    let bool_ty = TypeId(2);
    let str_ty = TypeId(3);
    let ref_str = TypeId(4);
    let string_ty = TypeId(5);
    let js_str_ty = TypeId(6);
    let rc_str_ty = TypeId(7);
    let cow_str_ty = TypeId(8);
    let thin_ptr_ty = TypeId(9);
    let slice_u8_ty = TypeId(10);
    let fat_ptr_ty = TypeId(11);
    let rs_ty = TypeId(12);
    let u8_ty = TypeId(13);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    let mut str_desc = mk_desc(3, TypeKind::Str, 0, true);
    str_desc.layout = LayoutFacts::unknown(false);
    interns.types.insert(str_desc);
    let mut ref_str_desc = mk_desc(
        4,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_str_desc.js.shape = JsShape::Pointer(PointerForm::Str);
    interns.types.insert(ref_str_desc);
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 5,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_str_struct,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 6,
            },
            args: Vec::new(),
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_js_str,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::JsString,
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            args: vec![str_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: ref_str,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
    ));
    let mut cow_desc = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 8,
            },
            args: vec![str_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_borrowed,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: ref_str,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_owned,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: string_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    cow_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(cow_desc);
    let mut thin_desc = mk_desc(
        9,
        TypeKind::RawPointer {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
    );
    thin_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(thin_desc);
    let mut sl_u8 = mk_desc(10, TypeKind::Slice(u8_ty), 0, true);
    sl_u8.layout = LayoutFacts::unknown(false);
    interns.types.insert(sl_u8);
    let mut fat_desc = mk_desc(
        11,
        TypeKind::RawPointer {
            pointee: slice_u8_ty,
            mutable: false,
        },
        8,
        false,
    );
    fat_desc.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(fat_desc);
    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));

    let mut mk_hm = |id: u128, k_ty: TypeId| -> (TypeId, TypeId, TypeId) {
        let hm_id = TypeId(id);
        let ref_hm_id = TypeId(id + 1);
        let ref_k_id = TypeId(id + 2);
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![k_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        for (rid, pointee) in [(id + 1, hm_id), (id + 2, k_ty)] {
            let mut r = mk_desc(
                rid,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                4,
                false,
            );
            r.js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(r);
        }
        (hm_id, ref_hm_id, ref_k_id)
    };

    let (hm_js_str, ref_hm_js_str, ref_js_str) = mk_hm(20, js_str_ty);
    let (hm_rc_str, ref_hm_rc_str, ref_rc_str) = mk_hm(30, rc_str_ty);
    let (hm_cow_str, ref_hm_cow_str, ref_cow_str) = mk_hm(40, cow_str_ty);
    let (hm_thin_ptr, ref_hm_thin_ptr, ref_thin_ptr) = mk_hm(50, thin_ptr_ty);
    let (_hm_fat_ptr, ref_hm_fat_ptr, ref_fat_ptr) = mk_hm(60, fat_ptr_ty);

    let run_contains = |ref_hm: TypeId, q_ref: TypeId, storage: MapStorage, preserve_key: bool| {
        let sig = Signature {
            arguments: vec![ref_hm, q_ref],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        rewrite_collection_with_config(
            &cx,
            NativeCollectionKind::StdHashMap,
            MapOp::ContainsKey,
            storage,
            MapLowerConfig {
                str_repr: crate::lower::StrWireRepr::Bytes,
                preserve_key,
            },
        )
    };

    let js_map_boxed = MapStorage::JsMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };

    // 1. `JsString`: bare JS string key + SSA builder works.
    let js_str_rw = run_contains(ref_hm_js_str, ref_js_str, js_map_boxed, false)
        .expect("HashMap<JsString, u32>::contains_key must lower");
    let js_str_js = crate::jsast::program_to_string(&js_str_rw.statements);
    assert!(
        js_str_js.contains(".has("),
        "JsString map must query JS Map directly:\n{js_str_js}"
    );
    let _ = hm_js_str;

    // 2. `Rc<str>`: both `Borrow<str>` (`&str`) and `&Rc<str>` lookups lower cleanly.
    let rc_borrow = run_contains(ref_hm_rc_str, ref_str, js_map_boxed, true)
        .expect("HashMap<Rc<str>, u32>::contains_key(&str) must lower");
    assert!(
        crate::jsast::program_to_string(&rc_borrow.statements).contains(".has($native1)"),
        "Rc<str> Borrow<str> lookup must pass &str directly"
    );
    let rc_ref = run_contains(ref_hm_rc_str, ref_rc_str, js_map_boxed, true)
        .expect("HashMap<Rc<str>, u32>::contains_key(&Rc<str>) must lower");
    let rc_ref_js = crate::jsast::program_to_string(&rc_ref.statements);
    assert!(
        rc_ref_js.contains("typeof") && rc_ref_js.contains(".$p.$v"),
        "Rc<str> lookup must handle both rcfree string and native_rc .$p.$v:\n{rc_ref_js}"
    );
    let _ = hm_rc_str;

    // 3. `Cow<'_, str>`: both `Borrow<str>` and `&Cow<'_, str>` lookups lower cleanly.
    let cow_borrow = run_contains(ref_hm_cow_str, ref_str, js_map_boxed, true)
        .expect("HashMap<Cow<str>, u32>::contains_key(&str) must lower");
    assert!(
        crate::jsast::program_to_string(&cow_borrow.statements).contains(".has($native1)"),
        "Cow<str> Borrow<str> lookup must pass &str directly"
    );
    let cow_ref = run_contains(ref_hm_cow_str, ref_cow_str, js_map_boxed, true)
        .expect("HashMap<Cow<str>, u32>::contains_key(&Cow<str>) must lower");
    let cow_ref_js = crate::jsast::program_to_string(&cow_ref.statements);
    assert!(
        cow_ref_js.contains("\"Borrowed\"") && cow_ref_js.contains(".s"),
        "Cow<str> lookup must branch on Borrowed vs Owned .s:\n{cow_ref_js}"
    );
    let _ = hm_cow_str;

    // 4. Thin `*const u32`: qualifies for Tier-1 U32 and hashes via canonical `__rt.addr(p, 4, 0)`.
    let thin_t1 = classify_tier1_layout(
        &interns.types,
        &interns,
        NativeCollectionKind::StdHashMap,
        hm_thin_ptr,
        false,
    )
    .expect("HashMap<*const u32, u32> without preserve_key must qualify for Tier-1 U32");
    assert_eq!(thin_t1.key, Tier1KeyKind::U32);
    let thin_rw = run_contains(
        ref_hm_thin_ptr,
        ref_thin_ptr,
        MapStorage::Tier1(thin_t1),
        false,
    )
    .expect("HashMap<*const u32, u32>::contains_key must lower on Tier-1 U32");
    let thin_js = crate::jsast::program_to_string(&thin_rw.statements);
    assert!(
        thin_js.contains("__rt.addr(") && thin_js.contains(", 4, 0)"),
        "thin *const u32 key must lower via __rt.addr(ptr, 4, 0):\n{thin_js}"
    );

    // 5. Fat `*const [u8]` MUST fail closed!
    assert!(
        run_contains(ref_hm_fat_ptr, ref_fat_ptr, js_map_boxed, false).is_err(),
        "fat *const [u8] pointer key MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node.js test for AdaptiveStrMap promotion, FromIter, and Object.prototype pollution safety"
)]
fn adaptive_str_map_set_and_from_iter_execute_in_node() {
    let mut interns = Interns::new();
    let s_std_hm = interns.intern_str("HashMap");
    let s_std_hs = interns.intern_str("HashSet");
    let s_rs = interns.intern_str("RandomState");
    let s_str_struct = interns.intern_str("String");
    let s_vec = interns.intern_str("Vec");
    let s_entry = interns.intern_str("Entry");
    let s_occ = interns.intern_str("Occupied");
    let s_vac = interns.intern_str("Vacant");
    let s_occ_st = interns.intern_str("OccupiedEntry");
    let s_vac_st = interns.intern_str("VacantEntry");
    let s_iter_st = interns.intern_str("Iter");
    let s_keys_st = interns.intern_str("Keys");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let std_crate = 10u64;

    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let str_ty = TypeId(4);
    let ref_str = TypeId(5);
    let ref_ref_str = TypeId(6);
    let string_ty = TypeId(7);
    let ref_u32 = TypeId(8);
    let mut_u32 = TypeId(9);
    let rs_ty = TypeId(10);
    let hm_ty = TypeId(11);
    let ref_hm = TypeId(12);
    let mut_hm = TypeId(13);
    let hs_ty = TypeId(14);
    let ref_hs = TypeId(15);
    let mut_hs = TypeId(16);
    let opt_u32 = TypeId(17);
    let opt_ref_u32 = TypeId(18);
    let opt_mut_u32 = TypeId(19);
    let occ_ty = TypeId(20);
    let vac_ty = TypeId(21);
    let mut_occ = TypeId(22);
    let entry_ty = TypeId(23);
    let iter_ty = TypeId(24);
    let mut_iter = TypeId(25);
    let pair_str_u32 = TypeId(26);
    let opt_pair = TypeId(27);
    let keys_ty = TypeId(28);
    let mut_keys = TypeId(29);
    let opt_ref_str = TypeId(30);
    let arr4_str = TypeId(31);
    let arr70_str = TypeId(32);
    let vec_str = TypeId(33);

    let mk_opt = |interns: &mut Interns, id: u128, payload: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: crate::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
            true,
        );
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(d);
    };

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: crate::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let mut str_desc = mk_desc(4, TypeKind::Str, 0, false);
    str_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
    interns.types.insert(str_desc);
    interns.types.insert(mk_desc(
        5,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Reference {
            pointee: ref_str,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 7,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_str_struct,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        9,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 11,
            },
            args: vec![string_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_std_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: hm_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Reference {
            pointee: hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 14,
            },
            args: vec![ref_str, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_std_hs,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashSet,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Reference {
            pointee: hs_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: hs_ty,
            mutable: true,
        },
        4,
        false,
    ));
    mk_opt(&mut interns, 17, u32_ty);
    mk_opt(&mut interns, 18, ref_u32);
    mk_opt(&mut interns, 19, mut_u32);
    interns.types.insert(mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 20,
            },
            args: vec![string_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_occ_st,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        21,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 21,
            },
            args: vec![string_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vac_st,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        22,
        TypeKind::Reference {
            pointee: occ_ty,
            mutable: true,
        },
        4,
        false,
    ));
    let mut entry_d = mk_desc(
        23,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 23,
            },
            args: vec![string_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_occ,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: occ_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_vac,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: vac_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: crate::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        20,
        true,
    );
    entry_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(entry_d);
    let _ = s_entry;
    interns.types.insert(mk_desc(
        24,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 24,
            },
            args: vec![string_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_iter_st,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        25,
        TypeKind::Reference {
            pointee: iter_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        26,
        TypeKind::Tuple(vec![ref_str, ref_u32]),
        12,
        true,
    ));
    mk_opt(&mut interns, 27, pair_str_u32);
    interns.types.insert(mk_desc(
        28,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 28,
            },
            args: vec![ref_str],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_keys_st,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        29,
        TypeKind::Reference {
            pointee: keys_ty,
            mutable: true,
        },
        4,
        false,
    ));
    mk_opt(&mut interns, 30, ref_ref_str);
    interns.types.insert(mk_desc(
        31,
        TypeKind::Array {
            element: ref_str,
            length: 4,
        },
        32,
        true,
    ));
    interns.types.insert(mk_desc(
        32,
        TypeKind::Array {
            element: ref_str,
            length: 70,
        },
        560,
        true,
    ));
    interns.types.insert(mk_desc(
        33,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 33,
            },
            args: vec![ref_str],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    ));

    let adaptive_storage = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    let cfg = MapLowerConfig {
        str_repr: crate::lower::StrWireRepr::Bytes,
        preserve_key: false,
    };
    let proofs = MapProofs::default();
    let lower_fn =
        |name: &str, kind: NativeCollectionKind, op: MapOp, args: Vec<TypeId>, result: TypeId| {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..AbiSignature::default()
                },
                arguments: args,
                result,
            };
            let cx = LowerCx {
                semantic: BodySemantic::Ordinary,
                sig: &sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: true,
                native_vec_enabled: true,
                str_repr: crate::lower::StrWireRepr::Bytes,
                utf16_str_enabled: false,
            };
            let rw = rewrite_collection_with_proofs(
                &cx,
                kind,
                op,
                adaptive_storage,
                cfg,
                &BTreeSet::new(),
                &proofs,
            )
            .unwrap_or_else(|e| panic!("{name} failed to lower: {e:?}"));
            jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
        };
    let lower_aux = |name: &str,
                     kind: NativeCollectionKind,
                     map_ty: TypeId,
                     aux_op: HashAuxOp,
                     args: Vec<TypeId>,
                     result: TypeId| {
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        };
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let rw = rewrite_hash_aux_with_proofs(
            &cx,
            kind,
            map_ty,
            aux_op,
            adaptive_storage,
            cfg,
            &BTreeSet::new(),
            &proofs,
        )
        .unwrap_or_else(|e| panic!("{name} failed to lower: {e:?}"));
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };

    let fns = [
        lower_fn(
            "hm_new",
            NativeCollectionKind::StdHashMap,
            MapOp::New,
            vec![],
            hm_ty,
        ),
        lower_fn(
            "hm_cap",
            NativeCollectionKind::StdHashMap,
            MapOp::WithCapacity,
            vec![u32_ty],
            hm_ty,
        ),
        lower_fn(
            "hm_ins",
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            vec![mut_hm, string_ty, u32_ty],
            opt_u32,
        ),
        lower_fn(
            "hm_get",
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            vec![ref_hm, ref_str],
            opt_ref_u32,
        ),
        lower_fn(
            "hm_get_mut",
            NativeCollectionKind::StdHashMap,
            MapOp::GetMut,
            vec![mut_hm, ref_str],
            opt_mut_u32,
        ),
        lower_fn(
            "hm_has",
            NativeCollectionKind::StdHashMap,
            MapOp::ContainsKey,
            vec![ref_hm, ref_str],
            bool_ty,
        ),
        lower_fn(
            "hm_rem",
            NativeCollectionKind::StdHashMap,
            MapOp::Remove,
            vec![mut_hm, ref_str],
            opt_u32,
        ),
        lower_fn(
            "hm_len",
            NativeCollectionKind::StdHashMap,
            MapOp::Len,
            vec![ref_hm],
            u32_ty,
        ),
        lower_fn(
            "hm_clear",
            NativeCollectionKind::StdHashMap,
            MapOp::Clear,
            vec![mut_hm],
            unit,
        ),
        lower_fn(
            "hm_reserve",
            NativeCollectionKind::StdHashMap,
            MapOp::Reserve,
            vec![mut_hm, u32_ty],
            unit,
        ),
        lower_fn(
            "hm_clone",
            NativeCollectionKind::StdHashMap,
            MapOp::Clone,
            vec![ref_hm],
            hm_ty,
        ),
        lower_fn(
            "hm_entry",
            NativeCollectionKind::StdHashMap,
            MapOp::Entry,
            vec![mut_hm, string_ty],
            entry_ty,
        ),
        lower_aux(
            "occ_ins",
            NativeCollectionKind::StdHashMap,
            hm_ty,
            HashAuxOp::OccupiedInsert,
            vec![mut_occ, u32_ty],
            u32_ty,
        ),
        lower_aux(
            "occ_rem",
            NativeCollectionKind::StdHashMap,
            hm_ty,
            HashAuxOp::OccupiedRemove,
            vec![occ_ty],
            u32_ty,
        ),
        lower_aux(
            "vac_ins",
            NativeCollectionKind::StdHashMap,
            hm_ty,
            HashAuxOp::VacantInsert,
            vec![vac_ty, u32_ty],
            mut_u32,
        ),
        lower_fn(
            "hs_new",
            NativeCollectionKind::StdHashSet,
            MapOp::New,
            vec![],
            hs_ty,
        ),
        lower_fn(
            "hs_ins",
            NativeCollectionKind::StdHashSet,
            MapOp::Insert,
            vec![mut_hs, ref_str],
            bool_ty,
        ),
        lower_fn(
            "hs_has",
            NativeCollectionKind::StdHashSet,
            MapOp::ContainsKey,
            vec![ref_hs, ref_ref_str],
            bool_ty,
        ),
        lower_fn(
            "hs_rem",
            NativeCollectionKind::StdHashSet,
            MapOp::Remove,
            vec![mut_hs, ref_ref_str],
            bool_ty,
        ),
        lower_fn(
            "hs_len",
            NativeCollectionKind::StdHashSet,
            MapOp::Len,
            vec![ref_hs],
            u32_ty,
        ),
        lower_fn(
            "hs_clone",
            NativeCollectionKind::StdHashSet,
            MapOp::Clone,
            vec![ref_hs],
            hs_ty,
        ),
        lower_fn(
            "hs_iter",
            NativeCollectionKind::StdHashSet,
            MapOp::Iter,
            vec![ref_hs],
            keys_ty,
        ),
        lower_aux(
            "hs_iter_next",
            NativeCollectionKind::StdHashSet,
            hs_ty,
            HashAuxOp::IterNext(HashIterFamily::SetIter),
            vec![mut_keys],
            opt_ref_str,
        ),
        lower_fn(
            "hs_from_arr4",
            NativeCollectionKind::StdHashSet,
            MapOp::FromIter,
            vec![arr4_str],
            hs_ty,
        ),
        lower_fn(
            "hs_from_arr70",
            NativeCollectionKind::StdHashSet,
            MapOp::FromIter,
            vec![arr70_str],
            hs_ty,
        ),
        lower_fn(
            "hs_from_vec",
            NativeCollectionKind::StdHashSet,
            MapOp::FromIter,
            vec![vec_str],
            hs_ty,
        ),
    ];
    let _ = (opt_pair, mut_iter);

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         const __rt = {{ trap(m) {{ throw new Error(m); }} }};\n\
         Object.prototype.$d = 'polluted';\n\
         Object.prototype.m = 'polluted';\n\
         Object.prototype.d = 'polluted';\n\
         Object.prototype.__mires_polluted = 123;\n\
         {}\n\
         const S = (s) => ({{ s, cap: s.length }});\n\
         const slot = (v) => ({{ $b: [v], $o: 0 }});\n\
         // 1. Small map starts directly in null-prototype dictionary mode; special prototype keys work.\n\
         const m = hm_new();\n\
         assert.equal(m.m, null);\n\
         assert.equal(Object.getPrototypeOf(m.d), null);\n\
         const specials = ['__proto__', 'constructor', 'toString', 'hasOwnProperty', 'valueOf'];\n\
         for (let i = 0; i < specials.length; i++) {{\n\
           assert.equal(hm_ins(m, S(specials[i]), i + 1).TAG, 'None');\n\
         }}\n\
         assert.equal(hm_len(m), 5);\n\
         for (let i = 0; i < specials.length; i++) {{\n\
           const g = hm_get(m, specials[i]);\n\
           assert.equal(g.TAG, 'Some');\n\
           assert.equal(g._0.$b[g._0.$o], i + 1);\n\
         }}\n\
         // 2. Promote at size >= 64 to Object.create(null).\n\
         for (let i = 0; i < 65; i++) {{\n\
           assert.equal(hm_ins(m, S('k' + i), 100 + i).TAG, 'None');\n\
         }}\n\
         assert.equal(m.m, null);\n\
         assert.equal(Object.getPrototypeOf(m.d), null);\n\
         assert.equal(hm_len(m), 70);\n\
         for (let i = 0; i < specials.length; i++) {{\n\
           assert.equal(hm_has(m, specials[i]), true);\n\
           const g = hm_get(m, specials[i]);\n\
           assert.equal(g._0.$b[g._0.$o], i + 1);\n\
         }}\n\
         assert.equal(hm_has(m, '__mires_polluted'), false);\n\
         // Overwrite, get_mut, remove, entry, clone, clear after promotion.\n\
         assert.equal(hm_ins(m, S('k10'), 999)._0, 110);\n\
         assert.equal(hm_len(m), 70);\n\
         const gm = hm_get_mut(m, 'k10');\n\
         gm._0.$b[gm._0.$o] = 777;\n\
         assert.equal(hm_get(m, 'k10')._0.$b[0], 777);\n\
         const e_occ = hm_entry(m, S('k10'));\n\
         assert.equal(e_occ.TAG, 'Occupied');\n\
         assert.equal(occ_ins(e_occ._0, 888), 777);\n\
         assert.equal(occ_rem(e_occ._0), 888);\n\
         assert.equal(hm_len(m), 69);\n\
         const e_vac = hm_entry(m, S('brand_new'));\n\
         assert.equal(e_vac.TAG, 'Vacant');\n\
         const vr = vac_ins(e_vac._0, 42);\n\
         assert.equal(vr.$b[vr.$o], 42);\n\
         assert.equal(hm_len(m), 70);\n\
         const mc = hm_clone(m);\n\
         assert.equal(hm_len(mc), 70);\n\
         assert.equal(hm_rem(mc, 'brand_new')._0, 42);\n\
         assert.equal(hm_len(mc), 69);\n\
         assert.equal(hm_len(m), 70);\n\
         hm_clear(m);\n\
         assert.equal(hm_len(m), 0);\n\
         assert.equal(hm_has(m, 'k10'), false);\n\
         assert.equal(Object.getPrototypeOf(m.d), null);\n\
         const m_clear_small = hm_new();\n\
         hm_ins(m_clear_small, S('a'), 1);\n\
         hm_clear(m_clear_small);\n\
         assert.equal(hm_len(m_clear_small), 0);\n\
         assert.equal(m_clear_small.m, null);\n\
         assert.equal(Object.getPrototypeOf(m_clear_small.d), null);\n\
         // 3. WithCapacity & Reserve direct null-proto dict mode.\n\
         const m_small = hm_cap(10);\n\
         assert.equal(m_small.m, null);\n\
         assert.equal(Object.getPrototypeOf(m_small.d), null);\n\
         const m_big = hm_cap(100);\n\
         assert.equal(m_big.m, null);\n\
         assert.equal(Object.getPrototypeOf(m_big.d), null);\n\
         hm_reserve(m_small, 70);\n\
         assert.equal(m_small.m, null);\n\
         assert.equal(Object.getPrototypeOf(m_small.d), null);\n\
         // 4. Adaptive Set + FromIter (array < 64, array >= 64, over-capacity NativeVec).\n\
         const s4 = hs_from_arr4(['a', 'b', 'a', '__proto__']);\n\
         assert.equal(s4.m, null);\n\
         assert.equal(Object.getPrototypeOf(s4.d), null);\n\
         assert.equal(hs_len(s4), 3);\n\
         assert.equal(hs_has(s4, slot('__proto__')), true);\n\
         assert.equal(hs_has(s4, slot('__mires_polluted')), false);\n\
         const a70 = [];\n\
         for (let i = 0; i < 70; i++) a70.push('s' + i);\n\
         const s70 = hs_from_arr70(a70);\n\
         assert.equal(s70.m, null);\n\
         assert.equal(hs_len(s70), 70);\n\
         assert.equal(hs_has(s70, slot('s69')), true);\n\
         assert.equal(hs_rem(s70, slot('s69')), true);\n\
         assert.equal(hs_rem(s70, slot('s69')), false);\n\
         assert.equal(hs_len(s70), 69);\n\
         const it = hs_iter(s70);\n\
         let count = 0;\n\
         while (true) {{\n\
           const n = hs_iter_next(it);\n\
           if (n.TAG === 'None') break;\n\
           count++;\n\
         }}\n\
         assert.equal(count, 69);\n\
         const s_vec = hs_from_vec({{ buf: ['x', 'y', 'z', 'GARBAGE_OVER_CAP'], len: 3 }});\n\
         assert.equal(hs_len(s_vec), 3);\n\
         assert.equal(hs_has(s_vec, slot('GARBAGE_OVER_CAP')), false);\n\
         const s_clone = hs_clone(s70);\n\
         assert.equal(hs_len(s_clone), 69);\n",
        fns.join("\n")
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "AdaptiveStrMap Node execution failed:\n{}\nJS:\n{}",
        String::from_utf8_lossy(&out.stderr),
        fns.join("\n")
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node.js test for ObjIdRawPtr DirectObj + UnwrapSlotToObj and HostHashMap::clone unwind guard"
)]
fn obj_id_raw_ptr_and_host_map_clone_plans_execute_in_node() {
    let mut interns = Interns::new();
    let s_std_hm = interns.intern_str("HashMap");
    let s_std_hs = interns.intern_str("HashSet");
    let s_host_hm = interns.intern_str("HashMap");
    let s_rs = interns.intern_str("RandomState");
    let s_item = interns.intern_str("LayoutItem");
    let s_fx = interns.intern_str("x");
    let s_rc = interns.intern_str("Rc");
    let s_ptr = interns.intern_str("ptr");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let std_crate = 10u64;

    let u32_ty = TypeId(1);
    let bool_ty = TypeId(2);
    let item_ty = TypeId(3);
    let ptr_item = TypeId(4);
    let ref_ptr_item = TypeId(5);
    let rs_ty = TypeId(6);
    let hm_ptr = TypeId(7);
    let ref_hm_ptr = TypeId(8);
    let mut_hm_ptr = TypeId(9);
    let hs_ptr = TypeId(10);
    let ref_hs_ptr = TypeId(11);
    let mut_hs_ptr = TypeId(12);
    let opt_u32 = TypeId(13);
    let rc_item = TypeId(14);
    let host_hm_rc = TypeId(15);
    let ref_host_hm_rc = TypeId(16);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: crate::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_item,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_fx),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let mut ptr_item_d = mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: item_ty,
            mutable: false,
        },
        4,
        false,
    );
    ptr_item_d.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
    interns.types.insert(ptr_item_d);
    interns.types.insert(mk_desc(
        5,
        TypeKind::Reference {
            pointee: ptr_item,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 6,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 7,
            },
            args: vec![ptr_item, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_std_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: hm_ptr,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        9,
        TypeKind::Reference {
            pointee: hm_ptr,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: vec![ptr_item, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_std_hs,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashSet,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Reference {
            pointee: hs_ptr,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: hs_ptr,
            mutable: true,
        },
        4,
        false,
    ));
    let mut opt_d = mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 13,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_some,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: crate::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
        true,
    );
    opt_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_d);
    let mut rc_d = mk_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 14,
            },
            args: vec![item_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: ptr_item,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        4,
        true,
    );
    rc_d.layout = rc_d.layout.with_drop(crate::jir::types::DropKind::Own);
    interns.types.insert(rc_d);
    interns.types.insert(mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 20,
                local_hash: 15,
            },
            args: vec![u32_ty, rc_item],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_host_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: host_hm_rc,
            mutable: false,
        },
        4,
        false,
    ));

    let js_map_storage = MapStorage::JsMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    let lower_with = |name: &str,
                      kind: NativeCollectionKind,
                      op: MapOp,
                      args: Vec<TypeId>,
                      result: TypeId,
                      proofs: &MapProofs,
                      elem_glue: Option<&JsName>| {
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        };
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig,
            table: &interns.types,
            interns: &interns,
            element_glue: elem_glue,
            native_string_enabled: true,
            native_vec_enabled: true,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let rw = rewrite_collection_with_proofs(
            &cx,
            kind,
            op,
            js_map_storage,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            proofs,
        )
        .unwrap_or_else(|e| panic!("{name} failed: {e:?}"));
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };

    // 1. DirectObj & UnwrapSlotToObj must emit zero `__rt.addr`!
    let direct_proofs = MapProofs {
        obj_id_raw_ptr: Some(ObjIdRawPtrMode::DirectObj),
        ..MapProofs::default()
    };
    let unwrap_proofs = MapProofs {
        obj_id_raw_ptr: Some(ObjIdRawPtrMode::UnwrapSlotToObj),
        ..MapProofs::default()
    };
    let dp_ins = lower_with(
        "dp_ins",
        NativeCollectionKind::StdHashMap,
        MapOp::Insert,
        vec![mut_hm_ptr, ptr_item, u32_ty],
        opt_u32,
        &direct_proofs,
        None,
    );
    let dp_has = lower_with(
        "dp_has",
        NativeCollectionKind::StdHashMap,
        MapOp::ContainsKey,
        vec![ref_hm_ptr, ref_ptr_item],
        bool_ty,
        &direct_proofs,
        None,
    );
    let uw_ins = lower_with(
        "uw_ins",
        NativeCollectionKind::StdHashSet,
        MapOp::Insert,
        vec![mut_hs_ptr, ptr_item],
        bool_ty,
        &unwrap_proofs,
        None,
    );
    let uw_has = lower_with(
        "uw_has",
        NativeCollectionKind::StdHashSet,
        MapOp::ContainsKey,
        vec![ref_hs_ptr, ref_ptr_item],
        bool_ty,
        &unwrap_proofs,
        None,
    );
    for js in [&dp_ins, &dp_has, &uw_ins, &uw_has] {
        assert!(
            !js.contains("__rt.addr"),
            "ObjIdRawPtr must not call __rt.addr:\n{js}"
        );
    }

    // 2. HostHashMap::clone under CallFn (with unwind drop guard), NativeRc, RcFree, RcCounted!
    let drop_glue = JsName::new("drop_val".to_owned());
    let clone_call = lower_with(
        "clone_call",
        NativeCollectionKind::HostHashMap,
        MapOp::Clone,
        vec![ref_host_hm_rc],
        host_hm_rc,
        &MapProofs {
            value_clone: Some(ValueClonePlan::CallFn {
                fn_name: JsName::new("clone_val".to_owned()),
                val_is_indirect: true,
            }),
            ..MapProofs::default()
        },
        Some(&drop_glue),
    );
    let clone_nrc = lower_with(
        "clone_nrc",
        NativeCollectionKind::HostHashMap,
        MapOp::Clone,
        vec![ref_host_hm_rc],
        host_hm_rc,
        &MapProofs {
            value_clone: Some(ValueClonePlan::NativeRc {
                val_is_indirect: true,
                ptr_field: "ptr".to_owned(),
                is_fat: false,
            }),
            ..MapProofs::default()
        },
        None,
    );
    let clone_rcfree = lower_with(
        "clone_rcfree",
        NativeCollectionKind::HostHashMap,
        MapOp::Clone,
        vec![ref_host_hm_rc],
        host_hm_rc,
        &MapProofs {
            value_clone: Some(ValueClonePlan::RcFree { rc_direct: false }),
            ..MapProofs::default()
        },
        None,
    );
    let clone_rccnt = lower_with(
        "clone_rccnt",
        NativeCollectionKind::HostHashMap,
        MapOp::Clone,
        vec![ref_host_hm_rc],
        host_hm_rc,
        &MapProofs {
            value_clone: Some(ValueClonePlan::RcCounted { rc_direct: false }),
            ..MapProofs::default()
        },
        None,
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         let aborted = false;\n\
         const __rt = {{ js_abort() {{ aborted = true; throw new Error('ABORT'); }}, trap(m) {{ throw new Error(m); }} }};\n\
         Object.prototype.$b = [{{ bogus: true }}];\n\
         Object.prototype.$o = 0;\n\
         {dp_ins}\n{dp_has}\n{uw_ins}\n{uw_has}\n{clone_call}\n{clone_nrc}\n{clone_rcfree}\n{clone_rccnt}\n\
         // ObjIdRawPtr DirectObj & UnwrapSlotToObj with polluted Object.prototype.$b:\n\
         const a = {{ x: 1 }}, b = {{ x: 1 }};\n\
         const dm = new Map();\n\
         assert.equal(dp_ins(dm, a, 10).TAG, 'None');\n\
         assert.equal(dp_has(dm, {{ $b: [a], $o: 0 }}), true);\n\
         assert.equal(dp_has(dm, {{ $b: [b], $o: 0 }}), false);\n\
         const us = new Set();\n\
         assert.equal(uw_ins(us, {{ $b: [a], $o: 0 }}), true);\n\
         assert.equal(uw_has(us, {{ $b: [a], $o: 0 }}), true);\n\
         assert.equal(uw_has(us, {{ $b: [{{ $b: {{ f: a }}, $o: 'f' }}], $o: 0 }}), true);\n\
         assert.equal(uw_has(us, {{ $b: [b], $o: 0 }}), false);\n\
         // HostHashMap::clone NativeRc / RcFree / RcCounted:\n\
         const cell1 = {{ $rc: 1, $wc: 1, $v: a }};\n\
         const m_nrc = new Map([[1, {{ ptr: cell1 }}]]);\n\
         const m_nrc2 = clone_nrc(m_nrc);\n\
         assert.equal(cell1.$rc, 2);\n\
         assert.equal(m_nrc2.get(1).ptr, cell1);\n\
         const m_rf = new Map([[1, {{ ptr: a }}]]);\n\
         const m_rf2 = clone_rcfree(m_rf);\n\
         assert.equal(m_rf2.get(1).ptr, a);\n\
         const ccell = {{ $rc: 1, v: a }};\n\
         const m_rc = new Map([[1, {{ ptr: ccell }}]]);\n\
         const m_rc2 = clone_rccnt(m_rc);\n\
         assert.equal(ccell.$rc, 2);\n\
         assert.equal(m_rc2.get(1).ptr, ccell);\n\
         // HostHashMap::clone CallFn unwind drop guard:\n\
         let cloneCount = 0;\n\
         const dropped = [];\n\
         function clone_val(v) {{\n\
           cloneCount++;\n\
           if (cloneCount === 2) throw new Error('CLONE_BOOM');\n\
           return {{ id: v.id * 10 }};\n\
         }}\n\
         function drop_val(v) {{ dropped.push(v.id); }}\n\
         const m_boom = new Map([[1, {{ id: 7 }}], [2, {{ id: 8 }}]]);\n\
         assert.throws(() => clone_call(m_boom), /CLONE_BOOM/);\n\
         assert.deepEqual(dropped, [70]);\n\
         assert.equal(aborted, false);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "ObjIdRawPtr / HostHashMap::clone Node execution failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node.js test for AdaptiveStrMap on Vec<u16> Map/Set/ZST-Map under Utf16StrPlan and polluted Object.prototype"
)]
fn adaptive_str_vec_u16_map_and_set_execute_under_polluted_object_prototype() {
    use mires_object::jir::types::{
        HeapAllocator, IntWidth, StructBoundaryKind, StructCandidate, StructMeta,
    };

    let mut interns = Interns::new();
    let std_crate = 10u64;
    let alloc_crate = 3u64;
    let s_hm = interns.intern_str("HashMap");
    let s_hs = interns.intern_str("HashSet");
    let s_vec = interns.intern_str("Vec");
    let s_rs = interns.intern_str("RandomState");

    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u16_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let vec_u16 = TypeId(5);
    let slice_u16 = TypeId(6);
    let ref_slice_u16 = TypeId(7);
    let rs_ty = TypeId(8);
    let hm_u32 = TypeId(9);
    let ref_hm_u32 = TypeId(10);
    let mut_hm_u32 = TypeId(11);
    let tag_repr = EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false });
    let opt_u32 = mk_option(&mut interns, 12, u32_ty, tag_repr);
    let ref_u32 = TypeId(13);
    let opt_ref_u32 = mk_option(&mut interns, 14, ref_u32, tag_repr);
    let hs_u16 = TypeId(15);
    let ref_hs_u16 = TypeId(16);
    let mut_hs_u16 = TypeId(17);
    let hm_zst = TypeId(18);
    let ref_hm_zst = TypeId(19);
    let mut_hm_zst = TypeId(20);
    let opt_unit = mk_option(&mut interns, 21, unit, tag_repr);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut vec_u16_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 5,
            },
            args: vec![u16_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    );
    vec_u16_d.layout = vec_u16_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(vec_u16_d);
    let mut slice_u16_d = mk_desc(6, TypeKind::Slice(u16_ty), 0, true);
    slice_u16_d.layout = LayoutFacts::unknown(false);
    interns.types.insert(slice_u16_d);
    interns.types.insert(mk_desc(
        7,
        TypeKind::Reference {
            pointee: slice_u16,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 8,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let mk_map_ty = |id: u128, args: Vec<TypeId>, is_set: bool| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: id as u64,
                },
                args,
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: if is_set { s_hs } else { s_hm },
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: if is_set {
                            StructBoundaryKind::StdHashSet
                        } else {
                            StructBoundaryKind::StdHashMap
                        },
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        )
    };
    interns
        .types
        .insert(mk_map_ty(9, vec![vec_u16, u32_ty, rs_ty], false));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Reference {
            pointee: hm_u32,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Reference {
            pointee: hm_u32,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_map_ty(15, vec![vec_u16, rs_ty], true));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: hs_u16,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        17,
        TypeKind::Reference {
            pointee: hs_u16,
            mutable: true,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_map_ty(18, vec![vec_u16, unit, rs_ty], false));
    interns.types.insert(mk_desc(
        19,
        TypeKind::Reference {
            pointee: hm_zst,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        20,
        TypeKind::Reference {
            pointee: hm_zst,
            mutable: true,
        },
        4,
        false,
    ));

    assert!(key_ty_is_adaptive_str(&interns.types, &interns, vec_u16));
    assert!(key_ty_is_adaptive_str(
        &interns.types,
        &interns,
        ref_slice_u16
    ));

    let adaptive_unboxed = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };
    let adaptive_boxed = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    let lower_fn = |name: &str,
                    kind: NativeCollectionKind,
                    op: MapOp,
                    storage: MapStorage,
                    args: Vec<TypeId>,
                    res: TypeId| {
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result: res,
        };
        let cx = LowerCx {
            semantic: BodySemantic::Ordinary,
            table: &interns.types,
            interns: &interns,
            sig: &sig,
            element_glue: None,
            str_repr: crate::lower::StrWireRepr::HostUtf16,
            native_string_enabled: true,
            native_vec_enabled: true,
            utf16_str_enabled: true,
        };
        let rw = rewrite_collection_with_proofs(
            &cx,
            kind,
            op,
            storage,
            MapLowerConfig {
                str_repr: crate::lower::StrWireRepr::HostUtf16,
                preserve_key: false,
            },
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .unwrap_or_else(|e| panic!("failed to lower {name}: {e:?}"));
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };

    let m_new = lower_fn(
        "m_new",
        NativeCollectionKind::StdHashMap,
        MapOp::New,
        adaptive_unboxed,
        vec![],
        hm_u32,
    );
    let m_ins = lower_fn(
        "m_ins",
        NativeCollectionKind::StdHashMap,
        MapOp::Insert,
        adaptive_unboxed,
        vec![mut_hm_u32, vec_u16, u32_ty],
        opt_u32,
    );
    let m_get = lower_fn(
        "m_get",
        NativeCollectionKind::StdHashMap,
        MapOp::Get,
        adaptive_unboxed,
        vec![ref_hm_u32, ref_slice_u16],
        opt_ref_u32,
    );
    let m_has = lower_fn(
        "m_has",
        NativeCollectionKind::StdHashMap,
        MapOp::ContainsKey,
        adaptive_unboxed,
        vec![ref_hm_u32, ref_slice_u16],
        bool_ty,
    );
    let m_rem = lower_fn(
        "m_rem",
        NativeCollectionKind::StdHashMap,
        MapOp::Remove,
        adaptive_unboxed,
        vec![mut_hm_u32, ref_slice_u16],
        opt_u32,
    );
    let s_new = lower_fn(
        "s_new",
        NativeCollectionKind::StdHashSet,
        MapOp::New,
        adaptive_boxed,
        vec![],
        hs_u16,
    );
    let s_ins = lower_fn(
        "s_ins",
        NativeCollectionKind::StdHashSet,
        MapOp::Insert,
        adaptive_boxed,
        vec![mut_hs_u16, vec_u16],
        bool_ty,
    );
    let s_has = lower_fn(
        "s_has",
        NativeCollectionKind::StdHashSet,
        MapOp::ContainsKey,
        adaptive_boxed,
        vec![ref_hs_u16, ref_slice_u16],
        bool_ty,
    );
    let z_new = lower_fn(
        "z_new",
        NativeCollectionKind::StdHashMap,
        MapOp::New,
        adaptive_boxed,
        vec![],
        hm_zst,
    );
    let z_ins = lower_fn(
        "z_ins",
        NativeCollectionKind::StdHashMap,
        MapOp::Insert,
        adaptive_boxed,
        vec![mut_hm_zst, vec_u16, unit],
        opt_unit,
    );
    let z_has = lower_fn(
        "z_has",
        NativeCollectionKind::StdHashMap,
        MapOp::ContainsKey,
        adaptive_boxed,
        vec![ref_hm_zst, ref_slice_u16],
        bool_ty,
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         Object.prototype.polluted = 999;\n\
         Object.prototype.evil = 123;\n\
         {m_new}\n{m_ins}\n{m_get}\n{m_has}\n{m_rem}\n\
         {s_new}\n{s_ins}\n{s_has}\n\
         {z_new}\n{z_ins}\n{z_has}\n\
         const mk = (s) => ({{ buf: s, len: s.length }});\n\
         const special = ['__proto__', 'constructor', 'toString', 'hasOwnProperty', 'polluted', '', '0', '\\uD800'];\n\
         // 1. Small (<64) HashMap<Vec<u16>, u32> starts directly on null-proto dict.\n\
         const m = m_new();\n\
         assert.equal(m.m, null);\n\
         assert.equal(Object.getPrototypeOf(m.d), null);\n\
         for (const k of special) assert.equal(m_has(m, k), false);\n\
         for (let i = 0; i < special.length; i++) assert.equal(m_ins(m, mk(special[i]), i + 1).TAG, 'None');\n\
         assert.equal(m.m, null);\n\
         assert.equal(Object.getPrototypeOf(m.d), null);\n\
         for (let i = 0; i < special.length; i++) {{\n\
           assert.equal(m_has(m, special[i]), true);\n\
           const g = m_get(m, special[i]);\n\
           assert.equal(g.TAG, 'Some');\n\
           assert.equal(g._0.$b[g._0.$o], i + 1);\n\
         }}\n\
         // 2. Promote at >= 64 to Object.create(null) and verify special keys + lone surrogate.\n\
         for (let i = 0; i < 60; i++) m_ins(m, mk('k' + i), 100 + i);\n\
         assert.equal(m.m, null);\n\
         assert.equal(Object.getPrototypeOf(m.d), null);\n\
         assert.equal(m.size, 60 + special.length);\n\
         assert.equal(m_has(m, 'evil'), false);\n\
         for (let i = 0; i < special.length; i++) {{\n\
           assert.equal(m_has(m, special[i]), true);\n\
           const g = m_get(m, special[i]);\n\
           assert.equal(g._0.$b[g._0.$o], i + 1);\n\
           assert.equal(m_rem(m, special[i])._0, i + 1);\n\
           assert.equal(m_has(m, special[i]), false);\n\
         }}\n\
         assert.equal(m.size, 60);\n\
         // 3. HashSet<Vec<u16>> starts directly on null-proto dict.\n\
         const s = s_new();\n\
         assert.equal(s.m, null);\n\
         assert.equal(Object.getPrototypeOf(s.d), null);\n\
         for (const k of special) assert.equal(s_ins(s, mk(k)), true);\n\
         assert.equal(s.m, null);\n\
         assert.equal(Object.getPrototypeOf(s.d), null);\n\
         for (let i = 0; i < 60; i++) assert.equal(s_ins(s, mk('s' + i)), true);\n\
         assert.equal(s.m, null);\n\
         assert.equal(Object.getPrototypeOf(s.d), null);\n\
         for (const k of special) assert.equal(s_has(s, k), true);\n\
         assert.equal(s_has(s, 'evil'), false);\n\
         // 4. ZST HashMap<Vec<u16>, ()> distinguishes present vs absent before and after promotion.\n\
         const z = z_new();\n\
         for (const k of special) assert.equal(z_ins(z, mk(k), undefined).TAG, 'None');\n\
         for (let i = 0; i < 60; i++) assert.equal(z_ins(z, mk('z' + i), undefined).TAG, 'None');\n\
         assert.equal(z.m, null);\n\
         for (const k of special) assert.equal(z_has(z, k), true);\n\
         assert.equal(z_has(z, 'evil'), false);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "AdaptiveStrMap Vec<u16> Node execution failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "lowers and executes Tier1 IterNext/IterDrop and Snapshot empty guards in Node"
)]
fn tier1_iter_empty_fast_path_and_snapshot_empty_guard_run_in_node() {
    use mires_object::jir::types::{EnumTagLayout, IntWidth, PointerForm, StructBoundaryKind};

    let mut interns = Interns::default();
    let s_map = interns.intern_str("HashMap");
    let s_hmap = interns.intern_str("HostHashMap");
    let s_rs = interns.intern_str("RandomState");
    let s_iter = interns.intern_str("Iter");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let nz4 = std::num::NonZeroU64::new(4).unwrap();

    let u32_ty = TypeId(1);
    let ref_u32 = TypeId(2);
    let rs_ty = TypeId(3);
    let t1_map = TypeId(4);
    let iter_ty = TypeId(5);
    let mut_iter = TypeId(6);
    let opt_ref_u32 = TypeId(7);
    let host_map = TypeId(8);
    let ref_host_map = TypeId(9);
    let str_ty = TypeId(10);
    let ref_str = TypeId(11);

    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(u32_ty),
    });
    let mut ref_u32_js = JsFacts::plain(ref_u32);
    ref_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(TypeDescriptor {
        id: ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: ref_u32_js,
    });
    interns.types.insert(TypeDescriptor {
        id: rs_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(rs_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t1_map,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 4,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_map,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(16, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t1_map)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: iter_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_iter,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(iter_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: mut_iter,
        name: None,
        kind: TypeKind::Reference {
            pointee: iter_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(mut_iter)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: opt_ref_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 7,
            },
            args: vec![ref_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: ref_u32,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(opt_ref_u32)
        },
    });
    interns.types.set_specialized_enum_repr(
        opt_ref_u32,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(str_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(ref_str),
    });
    interns.types.insert(TypeDescriptor {
        id: host_map,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 8,
            },
            args: vec![ref_str, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hmap,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(host_map)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ref_host_map,
        name: None,
        kind: TypeKind::Reference {
            pointee: host_map,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ref_host_map)
        },
    });

    let sig_next = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_iter],
        result: opt_ref_u32,
    };
    let cx_next = LowerCx {
        semantic: BodySemantic::Ordinary,
        table: &interns.types,
        interns: &interns,
        sig: &sig_next,
        element_glue: None,
        str_repr: crate::lower::StrWireRepr::Bytes,
        native_string_enabled: true,
        native_vec_enabled: true,
        utf16_str_enabled: false,
    };
    let t1_storage = MapStorage::Tier1(Tier1Layout {
        key: Tier1KeyKind::U32,
        val: Tier1ValKind::Typed(TypedArrayKind::U32),
        key_is_bool: false,
    });
    let rw_next = rewrite_hash_aux_with_proofs(
        &cx_next,
        NativeCollectionKind::StdHashMap,
        t1_map,
        HashAuxOp::IterNext(HashIterFamily::MapKeys),
        t1_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("Tier-1 Keys::next must lower");
    let js_next = jsast::stmt_to_string(&jsast::function(
        "t1_keys_next",
        rw_next.parameters,
        rw_next.statements,
    ));
    assert!(
        js_next.contains("$native0.n === 0"),
        "Tier-1 Keys::next must early-exit when $native0.n === 0:\n{js_next}"
    );

    let sig_snap = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_host_map],
        result: iter_ty,
    };
    let cx_snap = LowerCx {
        semantic: BodySemantic::Ordinary,
        table: &interns.types,
        interns: &interns,
        sig: &sig_snap,
        element_glue: None,
        str_repr: crate::lower::StrWireRepr::Bytes,
        native_string_enabled: true,
        native_vec_enabled: true,
        utf16_str_enabled: false,
    };
    let snap_storage = MapStorage::JsMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Snapshot,
    };
    let rw_keys = rewrite_collection_with_proofs(
        &cx_snap,
        NativeCollectionKind::HostHashMap,
        MapOp::Keys,
        snap_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("HostHashMap::keys snapshot must lower");
    let js_keys = jsast::stmt_to_string(&jsast::function(
        "host_keys_snap",
        rw_keys.parameters,
        rw_keys.statements,
    ));
    assert!(
        js_keys.contains(".size === 0 ? [] : Array.from("),
        "Snapshot keys() must short-circuit empty map without Array.from:\n{js_keys}"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         let nextSlotCalls = 0;\n\
         const __rt = {{\n\
           t1_next_slot(m, i) {{ nextSlotCalls++; const c = m.c; while (i < c.length && c[i] < 128) i++; return i < c.length ? i : -1; }},\n\
         }};\n\
         {js_next}\n{js_keys}\n\
         // Empty Tier-1 iterator with 100% tombstones must NOT invoke t1_next_slot!\n\
         const emptyIter = {{ m: {{ c: new Uint8Array(64).fill(1), k: new Uint32Array(64) }}, i: 0, n: 0 }};\n\
         assert.strictEqual(t1_keys_next(emptyIter), null);\n\
         assert.strictEqual(nextSlotCalls, 0);\n\
         // Non-empty Tier-1 iterator advances and then short-circuits once exhausted!\n\
         const it = {{ m: {{ c: new Uint8Array([1, 0x80, 1, 1]), k: new Uint32Array([0, 77, 0, 0]) }}, i: 0, n: 1 }};\n\
         const r = t1_keys_next(it);\n\
         assert.strictEqual(r.$b[r.$o], 77);\n\
         assert.strictEqual(it.n, 0);\n\
         assert.strictEqual(nextSlotCalls, 1);\n\
         assert.strictEqual(t1_keys_next(it), null);\n\
         assert.strictEqual(nextSlotCalls, 1);\n\
         // Snapshot HostHashMap::keys on empty map must NOT call Array.from!\n\
         const origFrom = Array.from;\n\
         let fromCalls = 0;\n\
         Array.from = function(...a) {{ fromCalls++; return origFrom.apply(Array, a); }};\n\
         const mEmpty = new Map();\n\
         const snapEmpty = host_keys_snap(mEmpty);\n\
         assert.deepStrictEqual(snapEmpty, {{ a: [], i: 0 }});\n\
         assert.strictEqual(fromCalls, 0);\n\
         const mFull = new Map([['a', 1], ['b', 2]]);\n\
         const snapFull = host_keys_snap(mFull);\n\
         assert.deepStrictEqual(snapFull, {{ a: ['a', 'b'], i: 0 }});\n\
         assert.strictEqual(fromCalls, 1);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "Tier1/Snapshot empty guard Node execution failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Copy-struct ShallowCopy clone (Tier1 + JsMap), peeled Rc<str> map ops/SSA, per-family Live/Snapshot iterators, and AdaptiveStrMap threshold 32 in Node"
)]
fn wave4_copy_struct_clone_peeled_rc_str_per_family_iter_and_threshold32_run_in_node() {
    use mires_object::jir::types::{
        DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator, IntWidth,
        PointerForm, StructBoundaryKind, StructCandidate, TransparentField, VariantDescriptor,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let s_hm = interns.intern_str("HashMap");
    let s_rs = interns.intern_str("RandomState");
    let s_ext = interns.intern_str("ExtendedAttrs");
    let s_bits = interns.intern_str("bits");
    let s_url = interns.intern_str("url_id");
    let s_big = interns.intern_str("BigAttrs");
    let s_hi = interns.intern_str("hi");
    let s_bad_cell = interns.intern_str("WithCell");
    let s_bad_drop = interns.intern_str("WithDrop");
    let s_bad_proto = interns.intern_str("WithProto");
    let s_proto = interns.intern_str("__proto__");
    let s_bad_union = interns.intern_str("RawUnion");
    let s_rc = interns.intern_str("Rc");
    let s_iter = interns.intern_str("Iter");
    let s_keys = interns.intern_str("Keys");
    let s_vals = interns.intern_str("Values");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_occ = interns.intern_str("Occupied");
    let s_vac = interns.intern_str("Vacant");
    let s_occ_st = interns.intern_str("OccupiedEntry");
    let s_vac_st = interns.intern_str("VacantEntry");

    let u32_ty = TypeId(1);
    let u64_ty = TypeId(2);
    let str_ty = TypeId(3);
    let ref_str = TypeId(4);
    let rs_ty = TypeId(5);
    let ext_ty = TypeId(6);
    let big_ty = TypeId(7);
    let arr_u32_4 = TypeId(8);
    let bad_cell_ty = TypeId(9);
    let bad_drop_ty = TypeId(10);
    let bad_proto_ty = TypeId(11);
    let bad_union_ty = TypeId(12);
    let t1_hm = TypeId(13);
    let ref_t1_hm = TypeId(14);
    let js_hm = TypeId(15);
    let ref_js_hm = TypeId(16);
    let ptr_str = TypeId(18);
    let rc_str = TypeId(19);
    let ref_rc_str = TypeId(20);
    let rc_hm = TypeId(21);
    let ref_rc_hm = TypeId(22);
    let mut_rc_hm = TypeId(23);
    let opt_u32 = TypeId(24);
    let ref_u32 = TypeId(25);
    let opt_ref_u32 = TypeId(26);
    let iter_ty = TypeId(27);
    let keys_ty = TypeId(28);
    let vals_ty = TypeId(29);
    let mut_iter_ty = TypeId(30);
    let mut_keys_ty = TypeId(31);
    let mut_vals_ty = TypeId(32);
    let ref_keys_ty = TypeId(33);
    let ref_iter_ty = TypeId(34);
    let pair_ref = TypeId(35);
    let opt_pair_ref = TypeId(36);
    let opt_ref_str = TypeId(37);
    let occ_ty = TypeId(38);
    let vac_ty = TypeId(39);
    let entry_ty = TypeId(40);
    let str_u32_hm = TypeId(41);
    let mut_str_u32_hm = TypeId(42);

    let nz1 = NonZeroU64::new(1).unwrap();
    let nz4 = NonZeroU64::new(4).unwrap();
    let nz8 = NonZeroU64::new(8).unwrap();

    let mk_int = |id: TypeId, width: IntWidth, size: u64| {
        let mut js = JsFacts::plain(id);
        js.is_freeze = true;
        js.shape = JsShape::Int(IntFacts {
            signed: false,
            width,
        });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width,
            },
            layout: LayoutFacts::sized(size, NonZeroU64::new(size).unwrap()),
            js,
        }
    };
    interns.types.insert(mk_int(u32_ty, IntWidth::W32, 4));
    interns.types.insert(mk_int(u64_ty, IntWidth::W64, 8));
    let mut bool_js = JsFacts::plain(TypeId(17));
    bool_js.is_freeze = true;
    interns.types.insert(TypeDescriptor {
        id: TypeId(17),
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, nz1),
        js: bool_js,
    });
    let mut str_d = TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, nz1),
        js: JsFacts::plain(str_ty),
    };
    str_d.js.is_freeze = true;
    interns.types.insert(str_d);
    let mut ref_str_js = JsFacts::plain(ref_str);
    ref_str_js.is_freeze = true;
    ref_str_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: ref_str_js,
    });
    interns.types.insert(TypeDescriptor {
        id: rs_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz8),
        js: JsFacts {
            is_indirect: true,
            is_freeze: true,
            ..JsFacts::plain(rs_ty)
        },
    });
    let mk_struct =
        |id: TypeId, name, fields: Vec<FieldDescriptor>, freeze: bool, drop: DropKind| {
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: id.0 as u64,
                    },
                    args: vec![],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(fields),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, nz4).with_drop(drop),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    is_freeze: freeze,
                    ..JsFacts::plain(id)
                },
            }
        };
    interns.types.insert(mk_struct(
        ext_ty,
        s_ext,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_bits),
                ty: u32_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_url),
                ty: u32_ty,
                offset: 4,
            },
        ],
        true,
        DropKind::None,
    ));
    interns.types.insert(mk_struct(
        big_ty,
        s_big,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_hi),
                ty: u64_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_bits),
                ty: u32_ty,
                offset: 8,
            },
        ],
        true,
        DropKind::None,
    ));
    interns.types.insert(TypeDescriptor {
        id: arr_u32_4,
        name: None,
        kind: TypeKind::Array {
            element: u32_ty,
            length: 4,
        },
        layout: LayoutFacts::sized(16, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            is_freeze: true,
            ..JsFacts::plain(arr_u32_4)
        },
    });
    interns.types.insert(mk_struct(
        bad_cell_ty,
        s_bad_cell,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_bits),
            ty: u32_ty,
            offset: 0,
        }],
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_struct(
        bad_drop_ty,
        s_bad_drop,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_bits),
            ty: u32_ty,
            offset: 0,
        }],
        true,
        DropKind::Own,
    ));
    interns.types.insert(mk_struct(
        bad_proto_ty,
        s_bad_proto,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_proto),
            ty: u32_ty,
            offset: 0,
        }],
        true,
        DropKind::None,
    ));
    interns.types.insert(TypeDescriptor {
        id: bad_union_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_bad_union,
                opaque: false,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_bits),
                    ty: u32_ty,
                    offset: 0,
                }]),
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            is_indirect: true,
            is_freeze: true,
            ..JsFacts::plain(bad_union_ty)
        },
    });

    // 1. Positive + fail-closed checks for `classify_shallow_copy_plan`.
    let ext_plan = classify_shallow_copy_plan(&interns.types, &interns, ext_ty, false)
        .expect("Freeze drop-free 2-u32 Copy struct must classify as ShallowCopyPlan::Struct");
    assert_eq!(
        ext_plan,
        ShallowCopyPlan::Struct(vec![
            (
                ShallowFieldKey::Name("bits".to_owned()),
                ShallowCopyPlan::Leaf
            ),
            (
                ShallowFieldKey::Name("url_id".to_owned()),
                ShallowCopyPlan::Leaf
            ),
        ])
    );
    assert_eq!(
        classify_shallow_copy_plan(&interns.types, &interns, big_ty, false),
        Some(ShallowCopyPlan::FlatObjectAssign),
        "flat struct with u64 must use FlatObjectAssign (invariant to smi_fields)"
    );
    assert_eq!(
        classify_shallow_copy_plan(&interns.types, &interns, arr_u32_4, false),
        Some(ShallowCopyPlan::ArraySlice),
        "[u32; 4] must use ArraySlice (.slice())"
    );
    assert!(classify_shallow_copy_plan(&interns.types, &interns, bad_cell_ty, false).is_none());
    assert!(classify_shallow_copy_plan(&interns.types, &interns, bad_drop_ty, false).is_none());
    assert!(classify_shallow_copy_plan(&interns.types, &interns, bad_proto_ty, false).is_none());
    assert!(classify_shallow_copy_plan(&interns.types, &interns, bad_union_ty, false).is_none());

    let mk_std_hm = |id: TypeId, k: TypeId, v: TypeId| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: id.0 as u64,
            },
            args: vec![k, v, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(24, nz8),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(id)
        },
    };
    let mk_ref_d = |id: TypeId, pointee: TypeId, mutable: bool| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, nz4),
            js,
        }
    };
    interns.types.insert(mk_std_hm(t1_hm, u32_ty, ext_ty));
    interns.types.insert(mk_ref_d(ref_t1_hm, t1_hm, false));
    interns.types.insert(mk_std_hm(js_hm, ref_str, ext_ty));
    interns.types.insert(mk_ref_d(ref_js_hm, js_hm, false));

    // Transparent-peeled `Rc<str>` where `table.peeled(rc_str) == ptr_str != rc_str`!
    interns.types.insert(TypeDescriptor {
        id: ptr_str,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ptr_str)
        },
    });
    let mut rc_js = JsFacts::plain(ptr_str);
    rc_js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: ptr_str,
    });
    interns.types.insert(TypeDescriptor {
        id: rc_str,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 19,
            },
            args: vec![str_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, nz4).with_drop(DropKind::Own),
        js: rc_js,
    });
    interns.types.insert(mk_ref_d(ref_rc_str, rc_str, false));
    interns.types.insert(mk_std_hm(rc_hm, rc_str, u32_ty));
    interns.types.insert(mk_ref_d(ref_rc_hm, rc_hm, false));
    interns.types.insert(mk_ref_d(mut_rc_hm, rc_hm, true));
    interns.types.insert(mk_ref_d(ref_u32, u32_ty, false));

    let mk_opt = |id: TypeId, payload: TypeId| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        js.shape = JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id.0 as u64,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js,
        }
    };
    let ref_ref_str = TypeId(52);
    interns.types.insert(mk_ref_d(ref_ref_str, ref_str, false));
    interns.types.insert(mk_opt(opt_u32, u32_ty));
    interns.types.insert(mk_opt(opt_ref_u32, ref_u32));
    interns.types.insert(mk_opt(opt_ref_str, ref_ref_str));
    interns.types.insert(mk_ref_d(TypeId(50), ext_ty, false));
    interns.types.insert(TypeDescriptor {
        id: pair_ref,
        name: None,
        kind: TypeKind::Tuple(vec![ref_ref_str, TypeId(50)]),
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(pair_ref)
        },
    });
    interns.types.insert(mk_opt(opt_pair_ref, pair_ref));
    interns.types.insert(mk_opt(TypeId(51), TypeId(50)));

    for (id, name) in [(iter_ty, s_iter), (keys_ty, s_keys), (vals_ty, s_vals)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: vec![ref_str, ext_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns.types.insert(mk_ref_d(mut_iter_ty, iter_ty, true));
    interns.types.insert(mk_ref_d(mut_keys_ty, keys_ty, true));
    interns.types.insert(mk_ref_d(mut_vals_ty, vals_ty, true));
    interns.types.insert(mk_ref_d(ref_keys_ty, keys_ty, false));
    interns.types.insert(mk_ref_d(ref_iter_ty, iter_ty, false));
    for (id, name) in [(occ_ty, s_occ_st), (vac_ty, s_vac_st)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: vec![rc_str, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        });
    }
    let mut entry_js = JsFacts::plain(entry_ty);
    entry_js.is_indirect = true;
    entry_js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: entry_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 40,
            },
            args: vec![rc_str, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_occ,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: occ_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_vac,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: vac_ty,
                            offset: 0,
                        }]),
                    },
                ]),
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, nz8),
        js: entry_js,
    });
    interns.types.insert(mk_std_hm(str_u32_hm, ref_str, u32_ty));
    interns
        .types
        .insert(mk_ref_d(mut_str_u32_hm, str_u32_hm, true));

    fn mk_cx<'a>(interns: &'a Interns, sig: &'a Signature) -> LowerCx<'a> {
        LowerCx {
            semantic: BodySemantic::Ordinary,
            table: &interns.types,
            interns,
            sig,
            element_glue: None,
            str_repr: crate::lower::StrWireRepr::Bytes,
            native_string_enabled: true,
            native_vec_enabled: true,
            utf16_str_enabled: false,
        }
    }

    // 2. Gate 2: Tier-1 + JsMap clone with `ValueClonePlan::ShallowCopy(ext_plan)`.
    let proofs_shallow = MapProofs {
        value_clone: Some(ValueClonePlan::ShallowCopy(ext_plan)),
        ..MapProofs::default()
    };
    let sig_t1_clone = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_t1_hm],
        result: t1_hm,
    };
    let t1_storage = MapStorage::Tier1(Tier1Layout {
        key: Tier1KeyKind::U32,
        val: Tier1ValKind::JsArray,
        key_is_bool: false,
    });
    let rw_t1_clone = rewrite_collection_with_proofs(
        &mk_cx(&interns, &sig_t1_clone),
        NativeCollectionKind::StdHashMap,
        MapOp::Clone,
        t1_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &proofs_shallow,
    )
    .expect("Tier1 Copy-struct clone must lower");
    let js_t1_clone = jsast::stmt_to_string(&jsast::function(
        "t1_clone",
        rw_t1_clone.parameters,
        rw_t1_clone.statements,
    ));
    assert!(
        js_t1_clone.contains("bits:") && js_t1_clone.contains("url_id:"),
        "Tier1 Copy-struct clone must emit direct field copy:\n{js_t1_clone}"
    );

    let sig_js_clone = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_js_hm],
        result: js_hm,
    };
    let js_storage = MapStorage::JsMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::PerFamily(HashIterFamily::MapKeys.bit()),
    };
    let rw_js_clone = rewrite_collection_with_proofs(
        &mk_cx(&interns, &sig_js_clone),
        NativeCollectionKind::StdHashMap,
        MapOp::Clone,
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &proofs_shallow,
    )
    .expect("JsMap Copy-struct clone must lower");
    let js_map_clone = jsast::stmt_to_string(&jsast::function(
        "js_clone",
        rw_js_clone.parameters,
        rw_js_clone.statements,
    ));

    // 3. Gate 5: Transparent-peeled `Rc<str>` (`table.peeled(rc_str) != rc_str`) lowers insert/get/entry + SSA!
    let rcfree_set = BTreeSet::from([rc_str]);
    let rc_storage = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };
    let sig_rc_ins = Signature {
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
        arguments: vec![mut_rc_hm, rc_str, u32_ty],
        result: opt_u32,
    };
    let sig_rc_get = Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![ref_rc_hm, ref_rc_str],
        result: opt_ref_u32,
    };
    let sig_rc_entry = Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![mut_rc_hm, rc_str],
        result: entry_ty,
    };
    let cx_rc_ins = mk_cx(&interns, &sig_rc_ins);
    let cx_rc_get = mk_cx(&interns, &sig_rc_get);
    let cx_rc_entry = mk_cx(&interns, &sig_rc_entry);
    let _ = rewrite_collection_with_proofs(
        &cx_rc_ins,
        NativeCollectionKind::StdHashMap,
        MapOp::Insert,
        rc_storage,
        MapLowerConfig::default(),
        &rcfree_set,
        &MapProofs::default(),
    )
    .expect("peeled Rc<str> insert must lower");
    let _ = rewrite_collection_with_proofs(
        &cx_rc_get,
        NativeCollectionKind::StdHashMap,
        MapOp::Get,
        rc_storage,
        MapLowerConfig::default(),
        &rcfree_set,
        &MapProofs::default(),
    )
    .expect("peeled Rc<str> get(&Rc<str>) must lower");
    let rc_entry_storage = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    assert!(
        classify_entry_meta_with_proofs(
            &cx_rc_entry,
            NativeCollectionKind::StdHashMap,
            rc_hm,
            rc_entry_storage,
            MapLowerConfig::default(),
            &rcfree_set,
            &MapProofs::default(),
        )
        .is_some(),
        "peeled Rc<str> entry must classify when committed_rcfree is threaded"
    );
    let item_id = crate::jir::semantic::ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 900,
        },
        instantiation: 0,
    };
    assert!(
        try_build_ssa_op_with_proofs(
            item_id,
            &cx_rc_ins,
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            rc_storage,
            MapLowerConfig::default(),
            &rcfree_set,
            &MapProofs::default(),
        )
        .is_some(),
        "peeled Rc<str> insert must lift to SSA NativeMap"
    );
    assert!(
        try_build_ssa_op_with_proofs(
            item_id,
            &cx_rc_get,
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            rc_storage,
            MapLowerConfig::default(),
            &rcfree_set,
            &MapProofs::default(),
        )
        .is_some(),
        "peeled Rc<str> get(&Rc<str>) must lift to SSA NativeMap"
    );

    // 4. Gate 6B: Per-family iter mode: `MapKeys` snapshots while `MapIter` & `MapValues` stay Live!
    let sig_iter = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_js_hm],
        result: iter_ty,
    };
    let sig_vals = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_js_hm],
        result: vals_ty,
    };
    let sig_keys = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_js_hm],
        result: keys_ty,
    };
    let sig_iter_next = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_iter_ty],
        result: opt_pair_ref,
    };
    let sig_vals_next = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_vals_ty],
        result: TypeId(51),
    };
    let sig_keys_next = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![mut_keys_ty],
        result: opt_ref_str,
    };
    let sig_keys_clone = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_keys_ty],
        result: keys_ty,
    };
    let sig_iter_clone = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_iter_ty],
        result: iter_ty,
    };
    let rw_iter = rewrite_collection_with_proofs(
        &mk_cx(&interns, &sig_iter),
        NativeCollectionKind::StdHashMap,
        MapOp::Iter,
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("PerFamily iter() must lower");
    let rw_vals = rewrite_collection_with_proofs(
        &mk_cx(&interns, &sig_vals),
        NativeCollectionKind::StdHashMap,
        MapOp::Values,
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("PerFamily values() must lower");
    let rw_keys = rewrite_collection_with_proofs(
        &mk_cx(&interns, &sig_keys),
        NativeCollectionKind::StdHashMap,
        MapOp::Keys,
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("PerFamily keys() must lower");
    let rw_iter_next = rewrite_hash_aux_with_proofs(
        &mk_cx(&interns, &sig_iter_next),
        NativeCollectionKind::StdHashMap,
        js_hm,
        HashAuxOp::IterNext(HashIterFamily::MapIter),
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("PerFamily Iter::next must lower");
    let rw_vals_next = rewrite_hash_aux_with_proofs(
        &mk_cx(&interns, &sig_vals_next),
        NativeCollectionKind::StdHashMap,
        js_hm,
        HashAuxOp::IterNext(HashIterFamily::MapValues),
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("PerFamily Values::next must lower");
    let rw_keys_next = rewrite_hash_aux_with_proofs(
        &mk_cx(&interns, &sig_keys_next),
        NativeCollectionKind::StdHashMap,
        js_hm,
        HashAuxOp::IterNext(HashIterFamily::MapKeys),
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("PerFamily Keys::next must lower");
    let rw_keys_clone = rewrite_hash_aux_with_proofs(
        &mk_cx(&interns, &sig_keys_clone),
        NativeCollectionKind::StdHashMap,
        js_hm,
        HashAuxOp::IterClone(HashIterFamily::MapKeys),
        js_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("PerFamily Keys::clone (snapshot family) must lower");
    // Fail-closed: `Iter::clone` on a Live family MUST be rejected!
    assert!(
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &sig_iter_clone),
            NativeCollectionKind::StdHashMap,
            js_hm,
            HashAuxOp::IterClone(HashIterFamily::MapIter),
            js_storage,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .is_err(),
        "Iter::clone on a Live family must fail closed"
    );

    let js_iter = jsast::stmt_to_string(&jsast::function(
        "m_iter",
        rw_iter.parameters,
        rw_iter.statements,
    ));
    let js_vals = jsast::stmt_to_string(&jsast::function(
        "m_vals",
        rw_vals.parameters,
        rw_vals.statements,
    ));
    let js_keys = jsast::stmt_to_string(&jsast::function(
        "m_keys",
        rw_keys.parameters,
        rw_keys.statements,
    ));
    let js_iter_next = jsast::stmt_to_string(&jsast::function(
        "m_iter_next",
        rw_iter_next.parameters,
        rw_iter_next.statements,
    ));
    let js_vals_next = jsast::stmt_to_string(&jsast::function(
        "m_vals_next",
        rw_vals_next.parameters,
        rw_vals_next.statements,
    ));
    let js_keys_next = jsast::stmt_to_string(&jsast::function(
        "m_keys_next",
        rw_keys_next.parameters,
        rw_keys_next.statements,
    ));
    let js_keys_clone = jsast::stmt_to_string(&jsast::function(
        "m_keys_clone",
        rw_keys_clone.parameters,
        rw_keys_clone.statements,
    ));
    assert!(
        !js_iter.contains("Array.from"),
        "Live iter() must not use Array.from:\n{js_iter}"
    );
    assert!(
        !js_vals.contains("Array.from"),
        "Live values() must not use Array.from:\n{js_vals}"
    );
    assert!(
        js_keys.contains("Array.from"),
        "Snapshot keys() must use Array.from:\n{js_keys}"
    );

    // 5. Gate 7B: AdaptiveStrMap promotes at 32 (stays Map at 31).
    let sig_a_new = Signature {
        abi: AbiSignature::default(),
        arguments: vec![],
        result: str_u32_hm,
    };
    let sig_a_ins = Signature {
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
        arguments: vec![mut_str_u32_hm, ref_str, u32_ty],
        result: opt_u32,
    };
    let a_storage = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };
    let rw_a_new = rewrite_collection_with_proofs(
        &mk_cx(&interns, &sig_a_new),
        NativeCollectionKind::StdHashMap,
        MapOp::New,
        a_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("AdaptiveStrMap::new must lower");
    let rw_a_ins = rewrite_collection_with_proofs(
        &mk_cx(&interns, &sig_a_ins),
        NativeCollectionKind::StdHashMap,
        MapOp::Insert,
        a_storage,
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &MapProofs::default(),
    )
    .expect("AdaptiveStrMap::insert must lower");
    let js_a_new = jsast::stmt_to_string(&jsast::function(
        "a_new",
        rw_a_new.parameters,
        rw_a_new.statements,
    ));
    let js_a_ins = jsast::stmt_to_string(&jsast::function(
        "a_ins",
        rw_a_ins.parameters,
        rw_a_ins.statements,
    ));

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         const __rt = {{\n\
           t1_clone(m, kc, vc, fn) {{\n\
             const nv = m.v.map((x, i) => m.c[i] >= 128 ? fn(x) : undefined);\n\
             return {{ c: m.c.slice(), k: m.k.slice(), v: nv, m: m.m, size: m.size, tomb: m.tomb, s: m.s }};\n\
           }},\n\
         }};\n\
         {js_t1_clone}\n{js_map_clone}\n{js_iter}\n{js_vals}\n{js_keys}\n\
         {js_iter_next}\n{js_vals_next}\n{js_keys_next}\n{js_keys_clone}\n{js_a_new}\n{js_a_ins}\n\
         // 1. Tier1 ShallowCopy clone isolates struct values.\n\
         const orig = {{ c: new Uint8Array([0x80, 0]), k: new Uint32Array([7, 0]), v: [{{ bits: 11, url_id: 22 }}, undefined], m: 1, size: 1, tomb: 0, s: 0 }};\n\
         const cloned = t1_clone(orig);\n\
         assert.deepStrictEqual(cloned.v[0], {{ bits: 11, url_id: 22 }});\n\
         cloned.v[0].bits = 999;\n\
         assert.strictEqual(orig.v[0].bits, 11);\n\
         // 2. JsMap ShallowCopy clone isolates struct values.\n\
         const jm = new Map([['a', {{ bits: 1, url_id: 2 }}], ['b', {{ bits: 3, url_id: 4 }}]]);\n\
         const jmc = js_clone(jm);\n\
         jmc.get('a').url_id = 88;\n\
         assert.strictEqual(jm.get('a').url_id, 2);\n\
         // 3. Per-family iterators: iter & values never call Array.from; keys supports clone!\n\
         const origFrom = Array.from;\n\
         let fromCalls = 0;\n\
         Array.from = function(...a) {{ fromCalls++; return origFrom.apply(Array, a); }};\n\
         const it = m_iter(jm);\n\
         const vit = m_vals(jm);\n\
         assert.strictEqual(fromCalls, 0);\n\
         const e1 = m_iter_next(it); assert.strictEqual(e1._0[0].$b[0], 'a'); assert.strictEqual(e1._0[1].bits, 1);\n\
         const e2 = m_iter_next(it); assert.strictEqual(e2._0[0].$b[0], 'b'); assert.strictEqual(e2._0[1].bits, 3);\n\
         assert.strictEqual(m_iter_next(it).TAG, 'None');\n\
         assert.strictEqual(m_vals_next(vit)._0.url_id, 2);\n\
         assert.strictEqual(m_vals_next(vit)._0.url_id, 4);\n\
         assert.strictEqual(m_vals_next(vit).TAG, 'None');\n\
         const kit1 = m_keys(jm);\n\
         assert.strictEqual(fromCalls, 1);\n\
         const kit2 = m_keys_clone(kit1);\n\
         assert.strictEqual(m_keys_next(kit1)._0.$b[0], 'a');\n\
         assert.strictEqual(m_keys_next(kit2)._0.$b[0], 'a');\n\
         // 4. AdaptiveStrMap starts directly in null-prototype dictionary mode from 0 entries!\n\
         const am = a_new();\n\
         assert.strictEqual(am.m, null);\n\
         assert.strictEqual(Object.getPrototypeOf(am.d), null);\n\
         for (let i = 0; i < 31; i++) a_ins(am, 'k' + i, i);\n\
         assert.strictEqual(am.m, null);\n\
         assert.strictEqual(Object.getPrototypeOf(am.d), null);\n\
         assert.strictEqual(am.size, 31);\n\
         a_ins(am, 'k31', 31);\n\
         assert.strictEqual(am.m, null);\n\
         assert.strictEqual(Object.getPrototypeOf(am.d), null);\n\
         assert.strictEqual(am.size, 32);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "Wave 4 Batch 2 map Node execution failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node verification of UnboxedDirect Entry ops on JsMap and AdaptiveStrMap plus fail-closed checks"
)]
fn unboxed_direct_entry_ops_work_on_js_map_and_adaptive_str_map_and_fail_closed() {
    let mut interns = Interns::new();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();

    let s_str = interns.intern_str("String");
    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_btm = interns.intern_str("BTreeMap");
    let s_occ_st = interns.intern_str("OccupiedEntry");
    let s_vac_st = interns.intern_str("VacantEntry");
    let s_occ = interns.intern_str("Occupied");
    let s_vac = interns.intern_str("Vacant");
    let s_f0 = interns.intern_str("_0");

    let u32_ty = TypeId(1);
    let mut_u32 = TypeId(2);
    let ref_u32 = TypeId(3);
    let str_ty = TypeId(4);
    let hm_ty = TypeId(5);
    let mut_hm = TypeId(6);
    let btm_ty = TypeId(7);
    let mut_btm = TypeId(8);
    let occ_ty = TypeId(9);
    let ref_occ = TypeId(10);
    let mut_occ = TypeId(11);
    let vac_ty = TypeId(12);
    let entry_ty = TypeId(13);
    let pair_str_ty = TypeId(14);
    let nested_hm_ty = TypeId(15);
    let rs_ty = TypeId(16);

    interns.types.insert(TypeDescriptor {
        id: rs_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 16,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz8),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(rs_ty)
        },
    });

    interns.types.insert(mk_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let mk_ref_d = |id: TypeId, pointee: TypeId, mutable: bool, thin: bool| -> TypeDescriptor {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(if thin {
            mires_object::jir::types::PointerForm::Thin
        } else {
            mires_object::jir::types::PointerForm::Slot
        });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(8, nz4),
            js,
        }
    };
    interns.types.insert(mk_ref_d(mut_u32, u32_ty, true, false));
    interns
        .types
        .insert(mk_ref_d(ref_u32, u32_ty, false, false));
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_str,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(str_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: pair_str_ty,
        name: None,
        kind: TypeKind::Tuple(vec![str_ty, str_ty]),
        layout: LayoutFacts::sized(24, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(pair_str_ty)
        },
    });
    for (id, name, args, bk) in [
        (
            hm_ty,
            s_hm,
            vec![str_ty, u32_ty, rs_ty],
            StructBoundaryKind::StdHashMap,
        ),
        (
            btm_ty,
            s_btm,
            vec![str_ty, u32_ty],
            StructBoundaryKind::BTreeMap(HeapAllocator::Global),
        ),
        (
            nested_hm_ty,
            s_hm,
            vec![pair_str_ty, u32_ty, rs_ty],
            StructBoundaryKind::StdHashMap,
        ),
    ] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args,
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: bk,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, nz8),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns.types.insert(mk_ref_d(mut_hm, hm_ty, true, true));
    interns.types.insert(mk_ref_d(mut_btm, btm_ty, true, true));
    for (id, name) in [(occ_ty, s_occ_st), (vac_ty, s_vac_st)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: vec![str_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns.types.insert(mk_ref_d(ref_occ, occ_ty, false, true));
    interns.types.insert(mk_ref_d(mut_occ, occ_ty, true, true));
    let mut entry_js = JsFacts::plain(entry_ty);
    entry_js.is_indirect = true;
    entry_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: entry_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 13,
            },
            args: vec![str_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_occ,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: occ_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_vac,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: vac_ty,
                            offset: 0,
                        }]),
                    },
                ]),
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, nz8),
        js: entry_js,
    });

    fn mk_cx<'a>(interns: &'a Interns, sig: &'a Signature) -> LowerCx<'a> {
        LowerCx {
            semantic: BodySemantic::Ordinary,
            table: &interns.types,
            interns,
            sig,
            element_glue: None,
            str_repr: crate::lower::StrWireRepr::Bytes,
            native_string_enabled: true,
            native_vec_enabled: true,
            utf16_str_enabled: false,
        }
    }
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: u16::try_from(args.len()).unwrap(),
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    let sig_new = mk_sig(vec![], hm_ty);
    let sig_entry = mk_sig(vec![mut_hm, str_ty], entry_ty);
    let sig_occ_get = mk_sig(vec![ref_occ], ref_u32);
    let sig_occ_get_mut = mk_sig(vec![mut_occ], mut_u32);
    let sig_occ_into_mut = mk_sig(vec![occ_ty], mut_u32);
    let sig_occ_ins = mk_sig(vec![mut_occ, u32_ty], u32_ty);
    let sig_occ_rem = mk_sig(vec![occ_ty], u32_ty);
    let sig_vac_ins = mk_sig(vec![vac_ty, u32_ty], mut_u32);
    let sig_vac_ins_entry = mk_sig(vec![vac_ty, u32_ty], occ_ty);

    let emit_bundle = |prefix: &str, storage: MapStorage| -> String {
        let lower_op = |name: &str, sig: &Signature, op: MapOp| {
            let rw = rewrite_collection_with_proofs(
                &mk_cx(&interns, sig),
                NativeCollectionKind::StdHashMap,
                op,
                storage,
                MapLowerConfig::default(),
                &BTreeSet::new(),
                &MapProofs::default(),
            )
            .expect("UnboxedDirect map op must lower");
            jsast::stmt_to_string(&jsast::function(
                format!("{prefix}_{name}"),
                rw.parameters,
                rw.statements,
            ))
        };
        let lower_aux = |name: &str, sig: &Signature, aux: HashAuxOp| {
            let rw = rewrite_hash_aux_with_proofs(
                &mk_cx(&interns, sig),
                NativeCollectionKind::StdHashMap,
                hm_ty,
                aux,
                storage,
                MapLowerConfig::default(),
                &BTreeSet::new(),
                &MapProofs::default(),
            )
            .expect("UnboxedDirect Entry aux op must lower");
            jsast::stmt_to_string(&jsast::function(
                format!("{prefix}_{name}"),
                rw.parameters,
                rw.statements,
            ))
        };
        [
            lower_op("new", &sig_new, MapOp::New),
            lower_op("entry", &sig_entry, MapOp::Entry),
            lower_aux("occ_get", &sig_occ_get, HashAuxOp::OccupiedGet),
            lower_aux("occ_get_mut", &sig_occ_get_mut, HashAuxOp::OccupiedGetMut),
            lower_aux(
                "occ_into_mut",
                &sig_occ_into_mut,
                HashAuxOp::OccupiedIntoMut,
            ),
            lower_aux("occ_ins", &sig_occ_ins, HashAuxOp::OccupiedInsert),
            lower_aux("occ_rem", &sig_occ_rem, HashAuxOp::OccupiedRemove),
            lower_aux("vac_ins", &sig_vac_ins, HashAuxOp::VacantInsert),
            lower_aux(
                "vac_ins_entry",
                &sig_vac_ins_entry,
                HashAuxOp::VacantInsertEntry,
            ),
        ]
        .join("\n")
    };

    let js_map_code = emit_bundle(
        "jm",
        MapStorage::JsMap {
            values: JsMapValueMode::UnboxedDirect,
            iter: JsMapIterMode::Live,
        },
    );
    let adaptive_code = emit_bundle(
        "am",
        MapStorage::AdaptiveStrMap {
            values: JsMapValueMode::UnboxedDirect,
            iter: JsMapIterMode::Live,
        },
    );

    // Fail-closed negatives: BTreeMap Entry and NestedStrMap OccupiedGetMut must reject UnboxedDirect.
    let sig_btm_entry = mk_sig(vec![mut_btm, str_ty], entry_ty);
    assert!(
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &sig_btm_entry),
            NativeCollectionKind::BTreeMap,
            MapOp::Entry,
            MapStorage::JsMap {
                values: JsMapValueMode::UnboxedDirect,
                iter: JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .is_err(),
        "BTreeMap Entry with UnboxedDirect must fail closed"
    );
    assert!(
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &sig_occ_get_mut),
            NativeCollectionKind::StdHashMap,
            nested_hm_ty,
            HashAuxOp::OccupiedGetMut,
            MapStorage::NestedStrMap {
                values: JsMapValueMode::UnboxedDirect,
                iter: JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .is_err(),
        "NestedStrMap OccupiedGetMut with UnboxedDirect must fail closed"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         Object.prototype.polluted = 999;\n\
         {js_map_code}\n{adaptive_code}\n\
         function runSuite(api, count) {{\n\
           const m = api.new();\n\
           const keys = ['__proto__', 'constructor', 'toString'];\n\
           for (let i = 0; i < count; i++) keys.push('k' + i);\n\
           for (let i = 0; i < keys.length; i++) {{\n\
             const e = api.entry(m, {{ s: keys[i] }});\n\
             assert.strictEqual(e.TAG, 'Vacant');\n\
             const r = api.vac_ins(e._0, i + 10);\n\
             r.$b[r.$o] += 5;\n\
           }}\n\
           // OccupiedGetMut must sync BOTH map AND e.v so subsequent OccupiedGet/Remove see mutation!\n\
           const e0 = api.entry(m, {{ s: '__proto__' }});\n\
           assert.strictEqual(e0.TAG, 'Occupied');\n\
           assert.strictEqual(api.occ_get(e0._0).$b[0], 15);\n\
           const rm = api.occ_get_mut(e0._0);\n\
           rm.$b[rm.$o] = 777;\n\
           assert.strictEqual(api.occ_get(e0._0).$b[0], 777);\n\
           assert.strictEqual(api.occ_ins(e0._0, 888), 777);\n\
           assert.strictEqual(api.occ_get(e0._0).$b[0], 888);\n\
           assert.strictEqual(api.occ_rem(e0._0), 888);\n\
           assert.strictEqual(api.entry(m, {{ s: '__proto__' }}).TAG, 'Vacant');\n\
           // VacantInsertEntry -> OccupiedIntoMut mutates map directly.\n\
           const ev = api.entry(m, {{ s: 'fresh' }});\n\
           const occ = api.vac_ins_entry(ev._0, 40);\n\
           const rim = api.occ_into_mut(occ);\n\
           rim.$b[rim.$o] += 2;\n\
           const echeck = api.entry(m, {{ s: 'fresh' }});\n\
           assert.strictEqual(echeck.TAG, 'Occupied');\n\
           assert.strictEqual(api.occ_get(echeck._0).$b[0], 42);\n\
           return m;\n\
         }}\n\
         const jm = runSuite({{ new: jm_new, entry: jm_entry, occ_get: jm_occ_get, occ_get_mut: jm_occ_get_mut, occ_into_mut: jm_occ_into_mut, occ_ins: jm_occ_ins, occ_rem: jm_occ_rem, vac_ins: jm_vac_ins, vac_ins_entry: jm_vac_ins_entry }}, 10);\n\
         assert.strictEqual(jm.get('k3'), 21);\n\
         assert.strictEqual(Array.isArray(jm.get('k3')), false, 'UnboxedDirect must not allocate [v] boxes');\n\
         const am = runSuite({{ new: am_new, entry: am_entry, occ_get: am_occ_get, occ_get_mut: am_occ_get_mut, occ_into_mut: am_occ_into_mut, occ_ins: am_occ_ins, occ_rem: am_occ_rem, vac_ins: am_vac_ins, vac_ins_entry: am_vac_ins_entry }}, 40);\n\
         assert.strictEqual(am.m, null, 'AdaptiveStrMap must have promoted to null-proto dict');\n\
         assert.strictEqual(am.d['k35'], 53);\n\
         assert.strictEqual(am.d['fresh'], 42);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "UnboxedDirect Entry Node execution failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Copy enum / NullNiche ShallowCopyPlan lowering in Node plus fail-closed negatives"
)]
fn shallow_copy_plan_handles_copy_enums_null_niche_and_fails_closed() {
    let mut interns = Interns::new();
    let nz1 = std::num::NonZeroU64::new(1).unwrap();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();

    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_default = interns.intern_str("Default");
    let s_rgb = interns.intern_str("Rgb");
    let s_f0 = interns.intern_str("_0");
    let s_r = interns.intern_str("r");
    let s_g = interns.intern_str("g");
    let s_b = interns.intern_str("b");
    let s_fg = interns.intern_str("fg");
    let s_bg = interns.intern_str("bg");
    let s_color = interns.intern_str("color");
    let s_ext = interns.intern_str("ExtendedAttrs");
    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_proto = interns.intern_str("__proto__");

    let u8_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let opt_u32 = TypeId(3);
    let rgb_struct = TypeId(4);
    let opt_rgb = TypeId(5);
    let color_enum = TypeId(6);
    let ext_ty = TypeId(7);
    let hm_ty = TypeId(8);
    let ref_hm = TypeId(9);
    let bad_nested_enum = TypeId(10);
    let bad_proto_enum = TypeId(11);
    let bad_drop_enum = TypeId(12);
    let rs_ty = TypeId(13);

    let mut u8_desc = mk_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    );
    u8_desc.js.is_freeze = true;
    interns.types.insert(u8_desc);
    let mut u32_desc = mk_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    );
    u32_desc.js.is_freeze = true;
    interns.types.insert(u32_desc);
    interns.types.insert(TypeDescriptor {
        id: rs_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 13,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz8),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(rs_ty)
        },
    });
    // Direct Copy enum (`!is_indirect && !needs_clone`), e.g. `Option<u32>` specialized as Number.
    let mut opt_u32_js = JsFacts::plain(opt_u32);
    opt_u32_js.is_freeze = true;
    opt_u32_js.shape = JsShape::Enum(WireEnumRepr::Number {
        width: mires_object::jir::types::IntWidth::W32,
        signed: false,
    });
    interns.types.insert(TypeDescriptor {
        id: opt_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 3,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::new(),
                    },
                ]),
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: opt_u32_js,
    });
    // Flat Copy struct `Rgb { r: u8, g: u8, b: u8 }`.
    interns.types.insert(TypeDescriptor {
        id: rgb_struct,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rgb,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_r),
                        ty: u8_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_g),
                        ty: u8_ty,
                        offset: 1,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_b),
                        ty: u8_ty,
                        offset: 2,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(3, nz1),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            is_freeze: true,
            ..JsFacts::plain(rgb_struct)
        },
    });
    // `NullNiche` `Option<Rgb>`.
    let mut opt_rgb_js = JsFacts::plain(opt_rgb);
    opt_rgb_js.is_indirect = true;
    opt_rgb_js.needs_clone = true;
    opt_rgb_js.is_freeze = true;
    opt_rgb_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: opt_rgb,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 5,
            },
            args: vec![rgb_struct],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: rgb_struct,
                            offset: 0,
                        }]),
                    },
                ]),
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: opt_rgb_js,
    });
    interns.types.set_specialized_enum_repr(
        opt_rgb,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    // Flat indirect Copy enum `Color { Default, Rgb { r: u8, g: u8, b: u8 } }`.
    let mk_tag_enum = |id: TypeId, field_key: FieldKey, field_ty: TypeId, has_drop: bool| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.is_freeze = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let mut layout = LayoutFacts::sized(4, nz4);
        if has_drop {
            layout.drop = mires_object::jir::types::DropKind::Structural;
        }
        TypeDescriptor {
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
                kind: AdtKind::Enum {
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_default,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_rgb,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: field_key,
                                ty: field_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta {
                        structural_eq: !has_drop,
                        ..EnumMeta::default()
                    },
                },
            },
            layout,
            js,
        }
    };
    interns
        .types
        .insert(mk_tag_enum(color_enum, FieldKey::Name(s_r), u8_ty, false));
    interns.types.insert(mk_tag_enum(
        bad_nested_enum,
        FieldKey::Name(s_f0),
        rgb_struct,
        false,
    ));
    interns.types.insert(mk_tag_enum(
        bad_proto_enum,
        FieldKey::Name(s_proto),
        u8_ty,
        false,
    ));
    interns
        .types
        .insert(mk_tag_enum(bad_drop_enum, FieldKey::Name(s_r), u8_ty, true));

    // Composite Copy struct `ExtendedAttrs { fg: opt_u32, bg: opt_rgb, color: color_enum }`.
    interns.types.insert(TypeDescriptor {
        id: ext_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 7,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ext,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_fg),
                        ty: opt_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_bg),
                        ty: opt_rgb,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_color),
                        ty: color_enum,
                        offset: 8,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            is_freeze: true,
            ..JsFacts::plain(ext_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: hm_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 8,
            },
            args: vec![u32_ty, ext_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(24, nz8),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(hm_ty)
        },
    });
    let mut ref_hm_js = JsFacts::plain(ref_hm);
    ref_hm_js.shape = JsShape::Pointer(mires_object::jir::types::PointerForm::Thin);
    interns.types.insert(TypeDescriptor {
        id: ref_hm,
        name: None,
        kind: TypeKind::Reference {
            pointee: hm_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: ref_hm_js,
    });

    let plan = classify_shallow_copy_plan(&interns.types, &interns, ext_ty, false)
        .expect("Copy struct with direct enum, NullNiche Option, and flat Copy enum must classify");
    assert_eq!(
        plan,
        ShallowCopyPlan::Struct(vec![
            (
                ShallowFieldKey::Name("fg".to_owned()),
                ShallowCopyPlan::Leaf
            ),
            (
                ShallowFieldKey::Name("bg".to_owned()),
                ShallowCopyPlan::NullNiche(Box::new(ShallowCopyPlan::Struct(vec![
                    (ShallowFieldKey::Name("r".to_owned()), ShallowCopyPlan::Leaf),
                    (ShallowFieldKey::Name("g".to_owned()), ShallowCopyPlan::Leaf),
                    (ShallowFieldKey::Name("b".to_owned()), ShallowCopyPlan::Leaf),
                ]))),
            ),
            (
                ShallowFieldKey::Name("color".to_owned()),
                ShallowCopyPlan::FlatObjectAssign,
            ),
        ])
    );
    // Fail-closed negatives.
    assert!(
        classify_shallow_copy_plan(&interns.types, &interns, bad_nested_enum, false).is_none(),
        "indirect enum with nested indirect payload must fail closed"
    );
    assert!(
        classify_shallow_copy_plan(&interns.types, &interns, bad_proto_enum, false).is_none(),
        "indirect enum with __proto__ field must fail closed"
    );
    assert!(
        classify_shallow_copy_plan(&interns.types, &interns, bad_drop_enum, false).is_none(),
        "enum with drop glue must fail closed"
    );

    // Execute Tier-1 clone in Node and verify deep isolation + null preservation.
    let sig_clone = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_hm],
        result: hm_ty,
    };
    let cx = LowerCx {
        semantic: BodySemantic::Ordinary,
        table: &interns.types,
        interns: &interns,
        sig: &sig_clone,
        element_glue: None,
        str_repr: crate::lower::StrWireRepr::Bytes,
        native_string_enabled: true,
        native_vec_enabled: true,
        utf16_str_enabled: false,
    };
    let proofs = MapProofs {
        value_clone: Some(ValueClonePlan::ShallowCopy(plan)),
        ..MapProofs::default()
    };
    let rw = rewrite_collection_with_proofs(
        &cx,
        NativeCollectionKind::StdHashMap,
        MapOp::Clone,
        MapStorage::Tier1(Tier1Layout {
            key: Tier1KeyKind::U32,
            val: Tier1ValKind::JsArray,
            key_is_bool: false,
        }),
        MapLowerConfig::default(),
        &BTreeSet::new(),
        &proofs,
    )
    .expect("Tier1 clone with enum ShallowCopyPlan must lower");
    let js_clone =
        jsast::stmt_to_string(&jsast::function("t1_clone", rw.parameters, rw.statements));
    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         const __rt = {{\n\
           t1_new(kc, vc, cap) {{ return {{ c: new Uint8Array(0), k: new Uint32Array(0), v: [], m: -1, size: 0, tomb: 0, s: 0 }}; }},\n\
           t1_clone(m, kc, vc, fn) {{\n\
             const nv = m.v.map((x, i) => m.c[i] >= 128 ? fn(x) : undefined);\n\
             return {{ c: m.c.slice(), k: m.k.slice(), v: nv, m: m.m, size: m.size, tomb: m.tomb, s: m.s }};\n\
           }},\n\
         }};\n\
         {js_clone}\n\
         const orig = {{\n\
           c: new Uint8Array([0x80, 0x80]), k: new Uint32Array([1, 2]),\n\
           v: [\n\
             {{ fg: 1, bg: {{ r: 10, g: 20, b: 30 }}, color: {{ TAG: 'Rgb', r: 9 }} }},\n\
             {{ fg: 0, bg: null, color: {{ TAG: 'Default' }} }},\n\
           ],\n\
           m: 1, size: 2, tomb: 0, s: 0,\n\
         }};\n\
         const cloned = t1_clone(orig);\n\
         assert.deepStrictEqual(cloned.v, orig.v);\n\
         assert.strictEqual(cloned.v[1].bg, null);\n\
         cloned.v[0].bg.r = 99;\n\
         cloned.v[0].color.r = 88;\n\
         assert.strictEqual(orig.v[0].bg.r, 10);\n\
         assert.strictEqual(orig.v[0].color.r, 9);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "ShallowCopyPlan enum Node execution failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node execution test verifying empty-map fast exits for Tier1, JsMap, and AdaptiveStrMap"
)]
fn empty_map_fast_exits_skip_alloc_and_guard_empty_iter() {
    let mut interns = Interns::new();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_iter = interns.intern_str("Iter");
    let s_keys = interns.intern_str("Keys");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let unit = TypeId(0);
    let u32_ty = TypeId(1);
    let bare_str_ty = TypeId(2);
    let str_ty = TypeId(3);
    let ref_str = TypeId(17);
    let ref_u32 = TypeId(4);
    let t1_hm = TypeId(5);
    let ref_t1_hm = TypeId(6);
    let str_hm = TypeId(7);
    let ref_str_hm = TypeId(8);
    let iter_ty = TypeId(9);
    let mut_iter = TypeId(10);
    let keys_ty = TypeId(11);
    let mut_keys = TypeId(12);
    let pair_ref = TypeId(13);
    let opt_pair = TypeId(14);
    let opt_key = TypeId(15);
    let rs_ty = TypeId(16);

    interns.types.insert(TypeDescriptor {
        id: rs_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 16,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz8),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(rs_ty)
        },
    });

    interns
        .types
        .insert(mk_desc(unit.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(TypeDescriptor {
        id: bare_str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(bare_str_ty),
    });
    let mut str_ref_js = JsFacts::plain(str_ty);
    str_ref_js.shape = JsShape::Pointer(mires_object::jir::types::PointerForm::Thin);
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: bare_str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: str_ref_js,
    });
    let mk_ref_d = |id: TypeId, pointee: TypeId, mutable: bool, thin: bool| -> TypeDescriptor {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(if thin {
            mires_object::jir::types::PointerForm::Thin
        } else {
            mires_object::jir::types::PointerForm::Slot
        });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(8, nz4),
            js,
        }
    };
    interns
        .types
        .insert(mk_ref_d(ref_str, str_ty, false, false));
    interns
        .types
        .insert(mk_ref_d(ref_u32, u32_ty, false, false));
    for (id, k_ty) in [(t1_hm, u32_ty), (str_hm, str_ty)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: vec![k_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, nz8),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns
        .types
        .insert(mk_ref_d(ref_t1_hm, t1_hm, false, true));
    interns
        .types
        .insert(mk_ref_d(ref_str_hm, str_hm, false, true));
    for (id, name) in [(iter_ty, s_iter), (keys_ty, s_keys)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: vec![str_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns
        .types
        .insert(mk_ref_d(mut_iter, iter_ty, true, true));
    interns
        .types
        .insert(mk_ref_d(mut_keys, keys_ty, true, true));
    interns.types.insert(TypeDescriptor {
        id: pair_ref,
        name: None,
        kind: TypeKind::Tuple(vec![ref_str, ref_u32]),
        layout: LayoutFacts::sized(16, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(pair_ref)
        },
    });
    let mk_opt = |id: TypeId, payload: TypeId| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id.0 as u64,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4),
            js,
        }
    };
    interns.types.insert(mk_opt(opt_pair, pair_ref));
    interns.types.insert(mk_opt(opt_key, ref_str));

    fn mk_cx<'a>(interns: &'a Interns, sig: &'a Signature) -> LowerCx<'a> {
        LowerCx {
            semantic: BodySemantic::Ordinary,
            table: &interns.types,
            interns,
            sig,
            element_glue: None,
            str_repr: crate::lower::StrWireRepr::Bytes,
            native_string_enabled: true,
            native_vec_enabled: true,
            utf16_str_enabled: false,
        }
    }
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: u16::try_from(args.len()).unwrap(),
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let fn_js = |name: &str, rw: CollectionRewrite| {
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };

    let t1_clone_js = fn_js(
        "t1_clone",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![ref_t1_hm], t1_hm)),
            NativeCollectionKind::StdHashMap,
            MapOp::Clone,
            MapStorage::Tier1(Tier1Layout {
                key: Tier1KeyKind::U32,
                val: Tier1ValKind::Typed(TypedArrayKind::U32),
                key_is_bool: false,
            }),
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("Tier1 clone must lower"),
    );
    let live_js = MapStorage::JsMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };
    let live_adaptive = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };
    let jm_iter = fn_js(
        "jm_iter",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![ref_str_hm], iter_ty)),
            NativeCollectionKind::StdHashMap,
            MapOp::Iter,
            live_js,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("JsMap iter"),
    );
    let jm_def = fn_js(
        "jm_def",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![], iter_ty)),
            NativeCollectionKind::StdHashMap,
            str_hm,
            HashAuxOp::IterDefault(HashIterFamily::MapIter),
            live_js,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("JsMap IterDefault"),
    );
    let jm_next = fn_js(
        "jm_next",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![mut_iter], opt_pair)),
            NativeCollectionKind::StdHashMap,
            str_hm,
            HashAuxOp::IterNext(HashIterFamily::MapIter),
            live_js,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("JsMap IterNext"),
    );
    let jm_drop = fn_js(
        "jm_drop",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![mut_iter], unit)),
            NativeCollectionKind::StdHashMap,
            str_hm,
            HashAuxOp::IterDrop(HashIterFamily::MapIter),
            live_js,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("JsMap IterDrop"),
    );
    let am_keys = fn_js(
        "am_keys",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![ref_str_hm], keys_ty)),
            NativeCollectionKind::StdHashMap,
            MapOp::Keys,
            live_adaptive,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("AdaptiveStrMap keys"),
    );
    let am_next = fn_js(
        "am_next",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![mut_keys], opt_key)),
            NativeCollectionKind::StdHashMap,
            str_hm,
            HashAuxOp::IterNext(HashIterFamily::MapKeys),
            live_adaptive,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("AdaptiveStrMap IterNext"),
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         let newCalls = 0, cloneCalls = 0;\n\
         const __rt = {{\n\
           t1_new(kc, vc, cap) {{ newCalls++; return {{ c: new Uint8Array(0), k: new Uint32Array(0), v: new Uint32Array(0), m: -1, size: 0, tomb: 0, s: 0 }}; }},\n\
           t1_clone(m) {{ cloneCalls++; return {{ ...m, c: m.c.slice(), k: m.k.slice(), v: m.v.slice() }}; }},\n\
         }};\n\
         {t1_clone_js}\n{jm_iter}\n{jm_def}\n{jm_next}\n{jm_drop}\n{am_keys}\n{am_next}\n\
         // 1. Empty Tier1 map with pre-allocated capacity fast-exits via t1_new(..., 0).\n\
         const emptyT1 = {{ c: new Uint8Array(8), k: new Uint32Array(8), v: new Uint32Array(8), m: 7, size: 0, tomb: 0, s: 0 }};\n\
         const clonedEmpty = t1_clone(emptyT1);\n\
         assert.strictEqual(newCalls, 1);\n\
         assert.strictEqual(cloneCalls, 0);\n\
         assert.strictEqual(clonedEmpty.size, 0);\n\
         const nonEmptyT1 = {{ c: new Uint8Array([0x80, 0]), k: new Uint32Array([5, 0]), v: new Uint32Array([9, 0]), m: 1, size: 1, tomb: 0, s: 0 }};\n\
         t1_clone(nonEmptyT1);\n\
         assert.strictEqual(cloneCalls, 1);\n\
         // 2. Empty live JsMap iter avoids calling .entries() and guards next/drop.\n\
         const fakeEmptyJsMap = {{ size: 0, entries() {{ throw new Error('entries() must not be called on empty map'); }} }};\n\
         const itEmpty = jm_iter(fakeEmptyJsMap);\n\
         assert.deepStrictEqual(itEmpty, {{ it: null, n: 0 }});\n\
         assert.strictEqual(jm_next(itEmpty).TAG, 'None');\n\
         jm_drop(itEmpty);\n\
         const itDef = jm_def();\n\
         assert.deepStrictEqual(itDef, {{ it: null, n: 0 }});\n\
         assert.strictEqual(jm_next(itDef).TAG, 'None');\n\
         jm_drop(itDef);\n\
         // 3. Empty live AdaptiveStrMap keys avoids Object.keys / .keys() and guards next.\n\
         const fakeEmptyAdaptive = {{ m: {{ keys() {{ throw new Error('keys() must not be called'); }} }}, d: Object.create(null), size: 0 }};\n\
         const origKeys = Object.keys;\n\
         Object.keys = () => {{ throw new Error('Object.keys must not be called on empty map'); }};\n\
         try {{\n\
           const kit = am_keys(fakeEmptyAdaptive);\n\
           assert.deepStrictEqual(kit, {{ it: null, n: 0 }});\n\
           assert.strictEqual(am_next(kit).TAG, 'None');\n\
         }} finally {{ Object.keys = origKeys; }}\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "Empty map fast-exit Node execution failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node execution and fail-closed verification for StdHashSet<String> preserve_key"
)]
fn std_hashset_string_preserve_key_node_and_fail_closed() {
    use crate::jir::semantic::ItemId;
    use crate::jir::types::{IntWidth, PointerForm};
    use mires_object::jir::types::EnumTagLayout;

    let mut interns = Interns::new();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();

    let s_str = interns.intern_str("String");
    let s_rs = interns.intern_str("RandomState");
    let s_hs = interns.intern_str("HashSet");
    let s_vec = interns.intern_str("Vec");
    let s_it = interns.intern_str("Iter");
    let s_into = interns.intern_str("IntoIter");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let str_slice = TypeId(4);
    let ref_str = TypeId(5);
    let owned_str = TypeId(6);
    let ref_owned_str = TypeId(7);
    let rs_ty = TypeId(8);
    let hs_ty = TypeId(9);
    let ref_hs = TypeId(10);
    let mut_hs = TypeId(11);
    let iter_ty = TypeId(12);
    let mut_iter = TypeId(13);
    let into_ty = TypeId(14);
    let mut_into = TypeId(15);
    let opt_ref_str = TypeId(16);
    let opt_owned_str = TypeId(17);
    let vec_str = TypeId(18);
    let arr_str = TypeId(19);

    interns.types.insert(TypeDescriptor {
        id: unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(unit),
    });
    interns.types.insert(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(bool_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: usize_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(usize_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: str_slice,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(str_slice),
    });
    interns.types.insert(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_slice,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ref_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: owned_str,
        name: Some(s_str),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 6,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_str,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(owned_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ref_owned_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: owned_str,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ref_owned_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: rs_ty,
        name: Some(s_rs),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 8,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz8),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(rs_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: hs_ty,
        name: Some(s_hs),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 9,
            },
            args: vec![owned_str, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hs,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashSet,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(24, nz8),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(hs_ty)
        },
    });
    for (id, pointee, mutable) in [
        (ref_hs, hs_ty, false),
        (mut_hs, hs_ty, true),
        (mut_iter, iter_ty, true),
        (mut_into, into_ty, true),
    ] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(id)
            },
        });
    }
    for (id, name, h) in [(iter_ty, s_it, 12u64), (into_ty, s_into, 14u64)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: h,
                },
                args: vec![owned_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        });
    }
    for (id, payload, h) in [
        (opt_ref_str, ref_owned_str, 16u64),
        (opt_owned_str, owned_str, 17u64),
    ] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: h,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(16, nz8),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns.types.insert(TypeDescriptor {
        id: vec_str,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 18,
            },
            args: vec![owned_str],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(vec_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: arr_str,
        name: None,
        kind: TypeKind::Array {
            element: owned_str,
            length: 3,
        },
        layout: LayoutFacts::sized(36, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(arr_str)
        },
    });

    fn mk_cx_ns<'a>(interns: &'a Interns, sig: &'a Signature) -> LowerCx<'a> {
        LowerCx {
            table: &interns.types,
            interns,
            sig,
            semantic: BodySemantic::Ordinary,
            str_repr: crate::lower::StrWireRepr::Bytes,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            utf16_str_enabled: false,
        }
    }

    let storage = MapStorage::JsMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    let preserve_cfg = MapLowerConfig {
        str_repr: crate::lower::StrWireRepr::Bytes,
        preserve_key: true,
    };
    let plain_cfg = MapLowerConfig {
        str_repr: crate::lower::StrWireRepr::Bytes,
        preserve_key: false,
    };

    let fn_js = |name: &str, rw: CollectionRewrite| {
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };

    let js_new = fn_js(
        "hs_new",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![], hs_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::New,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::new"),
    );
    let js_ins = fn_js(
        "hs_ins",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![mut_hs, owned_str], bool_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::Insert,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::insert"),
    );
    let js_has = fn_js(
        "hs_has",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![ref_hs, ref_str], bool_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::ContainsKey,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::contains"),
    );
    let js_rem = fn_js(
        "hs_rem",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![mut_hs, ref_str], bool_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::Remove,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::remove"),
    );
    let js_len = fn_js(
        "hs_len",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![ref_hs], usize_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::Len,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::len"),
    );
    let js_clone = fn_js(
        "hs_clone",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![ref_hs], hs_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::Clone,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::clone"),
    );
    let js_from_vec = fn_js(
        "hs_from_vec",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![vec_str], hs_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::FromIter,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::from_iter(Vec)"),
    );
    let js_from_arr = fn_js(
        "hs_from_arr",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![arr_str], hs_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::FromIter,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::from_iter([String; 3])"),
    );
    let js_iter = fn_js(
        "hs_iter",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![ref_hs], iter_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::Iter,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::iter"),
    );
    let js_iter_next = fn_js(
        "hs_iter_next",
        rewrite_hash_aux_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![mut_iter], opt_ref_str)),
            NativeCollectionKind::StdHashSet,
            hs_ty,
            HashAuxOp::IterNext(HashIterFamily::SetIter),
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key SetIter::next"),
    );
    let js_into = fn_js(
        "hs_into",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![hs_ty], into_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::IntoIter,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key StdHashSet::into_iter"),
    );
    let js_into_next = fn_js(
        "hs_into_next",
        rewrite_hash_aux_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![mut_into], opt_owned_str)),
            NativeCollectionKind::StdHashSet,
            hs_ty,
            HashAuxOp::IterNext(HashIterFamily::SetIntoIter),
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("preserve_key SetIntoIter::next"),
    );

    assert!(
        js_new.contains("new Map()"),
        "preserve_key StdHashSet::new must allocate JS Map:\n{js_new}"
    );
    // Non-preserve_key stays on pure JS Set.
    let js_plain_new = fn_js(
        "hs_plain_new",
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![], hs_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::New,
            storage,
            plain_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("plain StdHashSet::new"),
    );
    assert!(
        js_plain_new.contains("new Set()"),
        "non-preserve_key StdHashSet::new must stay pure JS Set:\n{js_plain_new}"
    );
    // Fail-closed: AdaptiveStrMap rejects preserve_key StdHashSet.
    let adaptive_storage = MapStorage::AdaptiveStrMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };
    assert!(
        rewrite_collection_with_proofs(
            &mk_cx_ns(&interns, &mk_sig(vec![], hs_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::New,
            adaptive_storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .is_err(),
        "AdaptiveStrMap MUST fail closed on preserve_key StdHashSet"
    );
    // Fail-closed: SSA builder returns None for preserve_key StdHashSet (never emits JsSet).
    assert!(
        try_build_ssa_op_with_proofs(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 99,
                },
                instantiation: 99,
            },
            &mk_cx_ns(&interns, &mk_sig(vec![mut_hs, owned_str], bool_ty)),
            NativeCollectionKind::StdHashSet,
            MapOp::Insert,
            storage,
            preserve_cfg,
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .is_none(),
        "SSA builder must return None for preserve_key StdHashSet (cannot use NativeMapStorage::JsSet)"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         Object.prototype.toString_polluted = 999;\n\
         {js_new}\n{js_ins}\n{js_has}\n{js_rem}\n{js_len}\n{js_clone}\n\
         {js_from_vec}\n{js_from_arr}\n{js_iter}\n{js_iter_next}\n{js_into}\n{js_into_next}\n\
         const s = hs_new();\n\
         assert(s instanceof Map);\n\
         const a1 = {{ s: 'alpha', cap: 64 }};\n\
         const a2 = {{ s: 'alpha', cap: 5 }};\n\
         const protoKey = {{ s: '__proto__', cap: 32 }};\n\
         const ctorKey = {{ s: 'constructor', cap: 40 }};\n\
         assert.strictEqual(hs_ins(s, a1), true);\n\
         // Duplicate insert returns false and preserves original String object identity & cap.\n\
         assert.strictEqual(hs_ins(s, a2), false);\n\
         assert.strictEqual(hs_ins(s, protoKey), true);\n\
         assert.strictEqual(hs_ins(s, ctorKey), true);\n\
         assert.strictEqual(hs_len(s), 3);\n\
         assert.strictEqual(hs_has(s, 'alpha'), true);\n\
         assert.strictEqual(hs_has(s, '__proto__'), true);\n\
         assert.strictEqual(hs_has(s, 'missing'), false);\n\
         // SetIter yields EXACT stored String box references (=== identity + original cap).\n\
         const seen = [];\n\
         const it = hs_iter(s);\n\
         for (;;) {{\n\
           const n = hs_iter_next(it);\n\
           if (n.TAG === 'None') break;\n\
           seen.push(n._0);\n\
         }}\n\
         assert.strictEqual(seen.length, 3);\n\
         assert.strictEqual(seen[0], a1);\n\
         assert.strictEqual(seen[0].cap, 64);\n\
         assert.strictEqual(seen[1], protoKey);\n\
         assert.strictEqual(seen[2], ctorKey);\n\
         // Clone produces non-aliasing fresh String boxes with cap === s.length.\n\
         const sc = hs_clone(s);\n\
         const cit = hs_iter(sc);\n\
         const firstClone = hs_iter_next(cit)._0;\n\
         assert.notStrictEqual(firstClone, a1);\n\
         assert.strictEqual(firstClone.s, 'alpha');\n\
         assert.strictEqual(firstClone.cap, 5);\n\
         firstClone.s = 'mutated';\n\
         assert.strictEqual(a1.s, 'alpha');\n\
         // Remove & SetIntoIter preserve exact stored objects.\n\
         assert.strictEqual(hs_rem(s, 'constructor'), true);\n\
         assert.strictEqual(hs_rem(s, 'constructor'), false);\n\
         assert.strictEqual(hs_len(s), 2);\n\
         const moved = [];\n\
         const iit = hs_into(s);\n\
         for (;;) {{\n\
           const n = hs_into_next(iit);\n\
           if (n.TAG === 'None') break;\n\
           moved.push(n._0);\n\
         }}\n\
         assert.deepStrictEqual(moved, [a1, protoKey]);\n\
         // FromIter (Vec & Array) preserve first duplicate's exact String identity & cap.\n\
         const v1 = {{ s: 'dup', cap: 77 }};\n\
         const v2 = {{ s: 'dup', cap: 3 }};\n\
         const v3 = {{ s: 'uniq', cap: 19 }};\n\
         const sv = hs_from_vec({{ buf: [v1, v2, v3], len: 3 }});\n\
         assert.strictEqual(hs_len(sv), 2);\n\
         assert.strictEqual(sv.get('dup'), v1);\n\
         assert.strictEqual(sv.get('uniq'), v3);\n\
         const sa = hs_from_arr([v1, v2, v3]);\n\
         assert.strictEqual(hs_len(sa), 2);\n\
         assert.strictEqual(sa.get('dup'), v1);\n\
         delete Object.prototype.toString_polluted;\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "StdHashSet<String> preserve_key Node test failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers UnboxedDirect/BoxedSlot reusable $s slot emission, empty-map null init, IterClone isolation, and GC clearing in Node"
)]
fn tier2_values_reuse_slot_unboxed_and_boxed_execute_in_node() {
    let mut interns = Interns::new();
    let s_hm = interns.intern_str("HostHashMap");
    let s_vals = interns.intern_str("Values");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let str_ty = TypeId(1);
    let ref_str = TypeId(2);
    let u32_ty = TypeId(3);
    let ref_u32 = TypeId(4);
    let hm_ty = TypeId(5);
    let ref_hm = TypeId(6);
    let vals_ty = TypeId(7);
    let ref_vals = TypeId(8);
    let mut_vals = TypeId(9);
    let opt_ref_u32 = TypeId(10);

    let mut str_d = mk_desc(1, TypeKind::Str, 0, false);
    str_d.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
    interns.types.insert(str_d);
    interns.types.insert(mk_desc(
        2,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: vec![ref_str, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Reference {
            pointee: hm_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 7,
            },
            args: vec![ref_str, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vals,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: vals_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        9,
        TypeKind::Reference {
            pointee: vals_ty,
            mutable: true,
        },
        4,
        false,
    ));
    let mut opt_js = JsFacts::plain(opt_ref_u32);
    opt_js.is_indirect = true;
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: opt_ref_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: vec![ref_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: ref_u32,
                            offset: 0,
                        }]),
                    },
                ]),
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: opt_js,
    });

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: u16::try_from(args.len()).unwrap(),
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let fn_js = |name: &str, rw: CollectionRewrite| {
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };

    fn mk_cx<'a>(interns: &'a Interns, sig: &'a Signature) -> LowerCx<'a> {
        LowerCx {
            semantic: BodySemantic::Ordinary,
            table: &interns.types,
            interns,
            sig,
            element_glue: None,
            str_repr: crate::lower::StrWireRepr::Bytes,
            native_string_enabled: true,
            native_vec_enabled: true,
            utf16_str_enabled: false,
        }
    }
    let reuse_proofs = MapProofs {
        tier2_values_reuse_slot: true,
        ..MapProofs::default()
    };
    let unboxed_live = MapStorage::JsMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };
    let unboxed_snap = MapStorage::JsMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Snapshot,
    };
    let boxed_live = MapStorage::JsMap {
        values: JsMapValueMode::BoxedSlot,
        iter: JsMapIterMode::Live,
    };

    let sig_vals = mk_sig(vec![ref_hm], vals_ty);
    let sig_next = mk_sig(vec![mut_vals], opt_ref_u32);
    let sig_clone = mk_sig(vec![ref_vals], vals_ty);
    let sig_def = mk_sig(vec![], vals_ty);

    let u_vals = fn_js(
        "u_vals",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &sig_vals),
            NativeCollectionKind::HostHashMap,
            MapOp::Values,
            unboxed_live,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("unboxed values"),
    );
    let u_next = fn_js(
        "u_next",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &sig_next),
            NativeCollectionKind::HostHashMap,
            hm_ty,
            HashAuxOp::IterNext(HashIterFamily::MapValues),
            unboxed_live,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("unboxed values next"),
    );
    let u_def = fn_js(
        "u_def",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &sig_def),
            NativeCollectionKind::HostHashMap,
            hm_ty,
            HashAuxOp::IterDefault(HashIterFamily::MapValues),
            unboxed_live,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("unboxed values default"),
    );
    let us_vals = fn_js(
        "us_vals",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &sig_vals),
            NativeCollectionKind::HostHashMap,
            MapOp::Values,
            unboxed_snap,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("snapshot values"),
    );
    let us_clone = fn_js(
        "us_clone",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &sig_clone),
            NativeCollectionKind::HostHashMap,
            hm_ty,
            HashAuxOp::IterClone(HashIterFamily::MapValues),
            unboxed_snap,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("snapshot values clone"),
    );
    let us_next = fn_js(
        "us_next",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &sig_next),
            NativeCollectionKind::HostHashMap,
            hm_ty,
            HashAuxOp::IterNext(HashIterFamily::MapValues),
            unboxed_snap,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("snapshot values next"),
    );
    let b_vals = fn_js(
        "b_vals",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &sig_vals),
            NativeCollectionKind::HostHashMap,
            MapOp::Values,
            boxed_live,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("boxed values"),
    );
    let b_next = fn_js(
        "b_next",
        rewrite_hash_aux_with_proofs(
            &mk_cx(&interns, &sig_next),
            NativeCollectionKind::HostHashMap,
            hm_ty,
            HashAuxOp::IterNext(HashIterFamily::MapValues),
            boxed_live,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &reuse_proofs,
        )
        .expect("boxed values next"),
    );

    assert!(
        u_next.contains(".$s") && !u_next.contains("[$ne]"),
        "UnboxedDirect reusable Values::next must reuse $s without [$ne] allocation:\n{u_next}"
    );
    assert!(
        b_next.contains(".$s") && !b_next.contains("{ $b:"),
        "BoxedSlot reusable Values::next must reuse $s without per-step slot object:\n{b_next}"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         {u_vals}\n{u_next}\n{u_def}\n{us_vals}\n{us_clone}\n{us_next}\n{b_vals}\n{b_next}\n\
         // 1. Empty map & Default emit $s === null (zero slot allocation) and return None safely.\n\
         const emptyIt = u_vals(new Map());\n\
         assert.strictEqual(emptyIt.$s, null);\n\
         assert.strictEqual(u_next(emptyIt).TAG, 'None');\n\
         const defIt = u_def();\n\
         assert.strictEqual(defIt.$s, null);\n\
         assert.strictEqual(u_next(defIt).TAG, 'None');\n\
         // 2. UnboxedDirect reuses exact same $s slot across steps and clears $s.$b[0] on None.\n\
         const um = new Map([['a', 10], ['b', 20]]);\n\
         const uit = u_vals(um);\n\
         const r1 = u_next(uit);\n\
         assert.strictEqual(r1.TAG, 'Some');\n\
         assert.strictEqual(r1._0.$b[r1._0.$o], 10);\n\
         const r2 = u_next(uit);\n\
         assert.strictEqual(r2.TAG, 'Some');\n\
         assert.strictEqual(r2._0, r1._0);\n\
         assert.strictEqual(r2._0.$b[r2._0.$o], 20);\n\
         assert.strictEqual(u_next(uit).TAG, 'None');\n\
         assert.strictEqual(uit.$s.$b[0], undefined);\n\
         // 3. Snapshot IterClone creates a distinct non-aliasing $s slot.\n\
         const sit1 = us_vals(um);\n\
         const sit2 = us_clone(sit1);\n\
         assert.notStrictEqual(sit1.$s, sit2.$s);\n\
         const s1 = us_next(sit1);\n\
         const s2 = us_next(sit2);\n\
         assert.notStrictEqual(s1._0, s2._0);\n\
         assert.strictEqual(s1._0.$b[0], 10);\n\
         assert.strictEqual(s2._0.$b[0], 10);\n\
         assert.strictEqual(us_next(sit1)._0.$b[0], 20);\n\
         assert.strictEqual(s2._0.$b[0], 10);\n\
         // 4. BoxedSlot reuses exact same $s slot and clears $s.$b = null on None.\n\
         const bm = new Map([['x', [101]], ['y', [202]]]);\n\
         const bit = b_vals(bm);\n\
         const br1 = b_next(bit);\n\
         assert.strictEqual(br1._0.$b[br1._0.$o], 101);\n\
         const br2 = b_next(bit);\n\
         assert.strictEqual(br2._0, br1._0);\n\
         assert.strictEqual(br2._0.$b[br2._0.$o], 202);\n\
         assert.strictEqual(b_next(bit).TAG, 'None');\n\
         assert.strictEqual(bit.$s.$b, null);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "tier2_values_reuse_slot Node test failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers FieldlessEnum Tier-1 + SimpleTaggedEnum type-disjoint & prefixed-string Node execution + fail-closed Clone"
)]
fn structural_eq_fieldless_and_simple_tagged_enum_keys_execute_in_node() {
    let mut interns = Interns::new();
    let std_crate = 7u64;
    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_undef = interns.intern_str("Undefined");
    let s_null = interns.intern_str("Null");
    let s_bool_v = interns.intern_str("Boolean");
    let s_num_v = interns.intern_str("Number");
    let s_text_v = interns.intern_str("Text");
    let s_ident_v = interns.intern_str("Ident");
    let s_lit_v = interns.intern_str("Lit");
    let s_empty_v = interns.intern_str("Empty");
    let s_red = interns.intern_str("Red");
    let s_green = interns.intern_str("Green");
    let s_blue = interns.intern_str("Blue");

    let nz1 = std::num::NonZeroU64::new(1).unwrap();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();

    let bool_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let u64_ty = TypeId(3);
    let str_ty = TypeId(4);
    let ref_str = TypeId(5);
    let rs_ty = TypeId(6);
    let color_ty = TypeId(7);
    let ref_color = TypeId(8);
    let lit_ty = TypeId(9);
    let ref_lit = TypeId(10);
    let tok_ty = TypeId(11);
    let ref_tok = TypeId(12);
    let hm_color = TypeId(13);
    let hm_lit = TypeId(14);
    let ref_hm_lit = TypeId(15);
    let mut_hm_lit = TypeId(16);
    let hm_tok = TypeId(17);
    let ref_hm_tok = TypeId(18);
    let mut_hm_tok = TypeId(19);
    let opt_u32 = TypeId(20);
    let ref_u32 = TypeId(21);
    let opt_ref_u32 = TypeId(22);

    interns.types.insert(mk_desc(1, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        false,
    ));
    let mut str_d = mk_desc(4, TypeKind::Str, 0, false);
    str_d.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
    interns.types.insert(str_d);
    interns.types.insert(mk_desc(
        5,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 6,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    // Fieldless `StructuralEqEnum` (`Color`) with `IntTag { fieldless: true }` -> Tier-1 `U32`.
    let mut color_js = JsFacts::plain(color_ty);
    color_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
    interns.types.insert(TypeDescriptor {
        id: color_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 7,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_red,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_green,
                        logical_discr: 1,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_blue,
                        logical_discr: 2,
                        fields: IndexVec::new(),
                    },
                ]),
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::None,
                    structural_eq: true,
                },
            },
        },
        layout: LayoutFacts::sized(1, nz1),
        js: color_js,
    });
    interns
        .types
        .set_specialized_enum_repr(color_ty, SpecializedEnumRepr::IntTag { fieldless: true });
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: color_ty,
            mutable: false,
        },
        4,
        false,
    ));

    // Type-disjoint `SimpleTaggedEnum` (`Literal { Undefined, Null, Boolean(bool), Number(u64), Text(&str) }`).
    let mut lit_js = JsFacts::plain(lit_ty);
    lit_js.is_indirect = true;
    lit_js.needs_clone = true;
    lit_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: lit_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 9,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_undef,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_null,
                        logical_discr: 1,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_bool_v,
                        logical_discr: 2,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: bool_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_num_v,
                        logical_discr: 3,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: u64_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_text_v,
                        logical_discr: 4,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: ref_str,
                            offset: 0,
                        }]),
                    },
                ]),
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::None,
                    structural_eq: true,
                },
            },
        },
        layout: LayoutFacts::sized(16, nz8),
        js: lit_js,
    });
    interns
        .types
        .set_specialized_enum_repr(lit_ty, SpecializedEnumRepr::IntTag { fieldless: false });
    interns.types.insert(mk_desc(
        10,
        TypeKind::Reference {
            pointee: lit_ty,
            mutable: false,
        },
        4,
        false,
    ));

    // Non-type-disjoint `SimpleTaggedEnum` (`Tok { Ident(&str), Lit(&str), Empty }`) -> prefixed strings.
    let mut tok_js = JsFacts::plain(tok_ty);
    tok_js.is_indirect = true;
    tok_js.needs_clone = true;
    tok_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: tok_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ident_v,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: ref_str,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_lit_v,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: ref_str,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_empty_v,
                        logical_discr: 2,
                        fields: IndexVec::new(),
                    },
                ]),
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::None,
                    structural_eq: true,
                },
            },
        },
        layout: LayoutFacts::sized(16, nz4),
        js: tok_js,
    });
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: tok_ty,
            mutable: false,
        },
        4,
        false,
    ));

    let mk_hm = |id: u128, k: TypeId, v: TypeId| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: id as u64,
                },
                args: vec![k, v, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        )
    };
    interns.types.insert(mk_hm(13, color_ty, u32_ty));
    interns.types.insert(mk_hm(14, lit_ty, u32_ty));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Reference {
            pointee: hm_lit,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: hm_lit,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_hm(17, tok_ty, u32_ty));
    interns.types.insert(mk_desc(
        18,
        TypeKind::Reference {
            pointee: hm_tok,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        19,
        TypeKind::Reference {
            pointee: hm_tok,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        21,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
    ));
    let mk_opt = |id: TypeId, payload: TypeId| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id.0 as u64,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js,
        }
    };
    interns.types.insert(mk_opt(opt_u32, u32_ty));
    interns.types.insert(mk_opt(opt_ref_u32, ref_u32));

    // 1. Fieldless `StructuralEqEnum` classifies into Tier-1 `U32` int-map.
    let color_t1 = classify_tier1_layout_with_proofs(
        &interns.types,
        &interns,
        NativeCollectionKind::StdHashMap,
        hm_color,
        false,
        &MapProofs::default(),
    )
    .expect("fieldless StructuralEqEnum must classify as Tier-1 U32 map");
    assert_eq!(color_t1.key, Tier1KeyKind::U32);
    assert!(!color_t1.key_is_bool);
    assert_eq!(color_t1.val, Tier1ValKind::Typed(TypedArrayKind::U32));
    assert!(
        ty_is_simple_tagged_enum_key(&interns.types, &interns, lit_ty),
        "Literal-shaped StructuralEqEnum must classify as SimpleTaggedEnum"
    );
    assert!(
        ty_is_simple_tagged_enum_key(&interns.types, &interns, tok_ty),
        "Tok-shaped StructuralEqEnum must classify as SimpleTaggedEnum"
    );
    let _ = ref_color;

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: u16::try_from(args.len()).unwrap(),
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let fn_js = |name: &str, rw: CollectionRewrite| {
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    };
    fn mk_cx<'a>(interns: &'a Interns, sig: &'a Signature) -> LowerCx<'a> {
        LowerCx {
            semantic: BodySemantic::Ordinary,
            table: &interns.types,
            interns,
            sig,
            element_glue: None,
            str_repr: crate::lower::StrWireRepr::Bytes,
            native_string_enabled: true,
            native_vec_enabled: true,
            utf16_str_enabled: false,
        }
    }
    let js_unboxed = MapStorage::JsMap {
        values: JsMapValueMode::UnboxedDirect,
        iter: JsMapIterMode::Live,
    };

    // Clone must fail closed for user StructuralEqEnum keys (guards against custom `impl Clone`).
    assert!(
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![ref_hm_lit], hm_lit)),
            NativeCollectionKind::StdHashMap,
            MapOp::Clone,
            js_unboxed,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .is_err(),
        "MapOp::Clone on SimpleTaggedEnum key must fail closed"
    );

    let lit_ins = fn_js(
        "lit_ins",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![mut_hm_lit, lit_ty, u32_ty], opt_u32)),
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            js_unboxed,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("Literal insert"),
    );
    let lit_get = fn_js(
        "lit_get",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![ref_hm_lit, ref_lit], opt_ref_u32)),
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            js_unboxed,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("Literal get"),
    );
    assert!(
        lit_get.contains("$nmc.TAG === 0 ? 0 : $nmc.TAG === 1 ? 1 : $nmc._0"),
        "type-disjoint Literal key must collapse all 3 payload arms into `$nmc._0`:\n{lit_get}"
    );

    let tok_ins = fn_js(
        "tok_ins",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![mut_hm_tok, tok_ty, u32_ty], opt_u32)),
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            js_unboxed,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("Tok insert"),
    );
    let tok_get = fn_js(
        "tok_get",
        rewrite_collection_with_proofs(
            &mk_cx(&interns, &mk_sig(vec![ref_hm_tok, ref_tok], opt_ref_u32)),
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            js_unboxed,
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs::default(),
        )
        .expect("Tok get"),
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         {lit_ins}\n{lit_get}\n{tok_ins}\n{tok_get}\n\
         const lm = new Map();\n\
         const kUndef = {{ TAG: 0 }};\n\
         const kNull = {{ TAG: 1 }};\n\
         const kFalse = {{ TAG: 2, _0: false }};\n\
         const kTrue = {{ TAG: 2, _0: true }};\n\
         const kNum0 = {{ TAG: 3, _0: BigInt(0) }};\n\
         const kNum1 = {{ TAG: 3, _0: BigInt(1) }};\n\
         const kTxt0 = {{ TAG: 4, _0: '0' }};\n\
         const kTxtProto = {{ TAG: 4, _0: '__proto__' }};\n\
         const all = [kUndef, kNull, kFalse, kTrue, kNum0, kNum1, kTxt0, kTxtProto];\n\
         all.forEach((k, i) => assert.strictEqual(lit_ins(lm, k, i + 10).TAG, 'None'));\n\
         assert.strictEqual(lm.size, all.length);\n\
         all.forEach((k, i) => {{\n\
           const got = lit_get(lm, k);\n\
           assert.strictEqual(got.TAG, 'Some');\n\
           assert.strictEqual(got._0.$b[got._0.$o], i + 10);\n\
         }});\n\
         // Non-type-disjoint Tok (two &str variants) keeps Ident('x') !== Lit('x') !== Empty.\n\
         const tm = new Map();\n\
         const tIdent = {{ TAG: 'Ident', _0: 'foo' }};\n\
         const tLit = {{ TAG: 'Lit', _0: 'foo' }};\n\
         const tEmpty = {{ TAG: 'Empty' }};\n\
         assert.strictEqual(tok_ins(tm, tIdent, 1).TAG, 'None');\n\
         assert.strictEqual(tok_ins(tm, tLit, 2).TAG, 'None');\n\
         assert.strictEqual(tok_ins(tm, tEmpty, 3).TAG, 'None');\n\
         assert.strictEqual(tm.size, 3);\n\
         assert.strictEqual(tok_get(tm, tIdent)._0.$b[0], 1);\n\
         assert.strictEqual(tok_get(tm, tLit)._0.$b[0], 2);\n\
         assert.strictEqual(tok_get(tm, tEmpty)._0.$b[0], 3);\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "structural_eq_fieldless_and_simple_tagged_enum_keys Node test failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
