use super::*;
use crate::jir::interns::Interns;
use crate::jir::repr::Carrier;
use crate::jir::semantic::{AbiSignature, DefinitionId, Signature};
use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::{
    EnumBoundaryKind, EnumMeta, EnumRepr, FieldDescriptor, FieldKey, HeapAllocator, IntFacts,
    JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, RepresentationCandidate,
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
